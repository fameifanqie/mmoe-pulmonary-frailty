#!/usr/bin/env python
# aggregate_results.py
# Produce CSV comparison tables between MMoE variants, baselines, and hetero experts.

from __future__ import annotations
from pathlib import Path
import pandas as pd
import re
import numpy as np


# NOTE: BASELINE TABLES
# The baseline characteristics are exported by 0_baseline_table.py to ../results/tables/:
# - baseline_table.xlsx (multi-sheet): binary_like, categorical_labeled, continuous, targets
# - baseline_binary_like.csv / baseline_categorical_labeled.csv / baseline_continuous.csv / targets_distribution.csv
# This script does not regenerate baseline tables, but will print a hint if they exist.
ROOT = Path('..') / 'results'

MMOE_NAME_MAP = {
    'lightgbm_mmoe': 'mmoe_lgbm',
    'mmoe_cnn': 'mmoe_cnn',
    'mmoe_knn': 'mmoe_knn',
    'mmoe_tabtransformer': 'mmoe_tabtransformer',
    'mmoe_svm': 'mmoe_svm',
    'mmoe_adaboost': 'mmoe_adaboost',
    'mmoe_gb': 'mmoe_gb',
    'xhb_mmoe': 'mmoe_xgb',
    'xgb_mmoe': 'mmoe_xgb',
    'lightgbm解释版本': 'mmoe_lightgbm_exp',
}

BASELINE_MAP = {
    'mmoe_lgbm': 'lgbm',
    'mmoe_svm': 'svm',
    'mmoe_knn': 'knn',
    'mmoe_cnn': 'cnn',
    'mmoe_gb': 'gb',
    'mmoe_adaboost': 'adb',
    'mmoe_xgb': 'xgb',
    'mmoe_tabtransformer': 'mlp',  # placeholder baseline for TabTransformer
}


def collect_mmoe():
    rows = []
    for d in (ROOT).glob('*'):
        if d.is_dir() and (d / 'metrics_test_agg.csv').exists():
            name = d.name
            name_norm = re.sub(r'^\d+[_-]+', '', name)
            mname = MMOE_NAME_MAP.get(name_norm, name_norm)
            df = pd.read_csv(d / 'metrics_test_agg.csv')
            df.insert(0, 'model', mname)
            rows.append(df)
    if rows:
        return pd.concat(rows, ignore_index=True)
    return pd.DataFrame()


def collect_baselines():
    p = ROOT / 'baselines' / 'metrics_test_summary.csv'
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    # Aggregate over tasks
    agg = df.groupby('model').mean(numeric_only=True).reset_index()
    return agg


def collect_hetero():
    p = ROOT / 'hetero_moe' / 'metrics_test_summary.csv'
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    agg = df.mean(numeric_only=True).to_frame().T
    agg.insert(0, 'model', 'hetero_experts')
    return agg


def align_and_write():
    out_dir = ROOT / 'tables'
    out_dir.mkdir(parents=True, exist_ok=True)

    mmoe = collect_mmoe()
    base = collect_baselines()
    hetero = collect_hetero()

    # pick a set of key metrics
    keep = ['model', 'accuracy', 'f1_macro', 'auc_macro', 'precision_macro', 'recall_macro']
    if not mmoe.empty:
        mmoe_k = mmoe.loc[:, mmoe.columns.intersection(keep)]
        mmoe_k.to_csv(out_dir / 'mmoe_agg.csv', index=False)
    if not base.empty:
        base_k = base.loc[:, base.columns.intersection(keep)]
        base_k.to_csv(out_dir / 'baselines_agg.csv', index=False)
    if not hetero.empty:
        hetero_k = hetero.loc[:, hetero.columns.intersection(keep)]
        hetero_k.to_csv(out_dir / 'hetero_agg.csv', index=False)

    # Build side-by-side comparison for matched pairs
    if not mmoe.empty and not base.empty:
        comp_rows = []
        for mmoe_name, bl in BASELINE_MAP.items():
            m1 = mmoe_k[mmoe_k['model'] == mmoe_name]
            m2 = base_k[base_k['model'] == bl]
            if not m1.empty and not m2.empty:
                row = {'pair': f'{mmoe_name} vs {bl}'}
                for metric in ['accuracy', 'f1_macro', 'auc_macro']:
                    row[f'{metric}_mmoe'] = float(m1.iloc[0].get(metric, np.nan))
                    row[f'{metric}_base'] = float(m2.iloc[0].get(metric, np.nan))
                    row[f'{metric}_diff'] = row[f'{metric}_mmoe'] - row[f'{metric}_base']
                comp_rows.append(row)
        pd.DataFrame(comp_rows).to_csv(out_dir / 'mmoe_vs_baseline_agg.csv', index=False)

    print('Tables written to', out_dir)

# Optional: collect sensitivity (exclude FI2011)
from pathlib import Path as _P

def collect_sensitivity():
    root = _P('..') / 'results' / 'sensitivity' / 'exclude_fi2011'
    rows = []
    if not root.exists():
        return None
    for model_dir in root.glob('*'):
        for f in model_dir.glob('metrics_task*.csv'):
            try:
                rows.append(__import__('pandas').read_csv(f))
            except Exception:
                pass
    if rows:
        df = __import__('pandas').concat(rows, ignore_index=True)
        out_dir = _P('..') / 'results' / 'tables'
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / 'fi2011_sensitivity.csv', index=False)
        return df
    return None



def echo_baseline_tables():
    tdir = ROOT / 'tables'
    xlsx = tdir / 'baseline_table.xlsx'
    if xlsx.exists():
        print('[info] baseline tables found at', xlsx)
    else:
        print('[warn] baseline tables not found; run: python3 0_baseline_table.py')


if __name__ == '__main__':
    align_and_write()
    # Print a friendly hint for baseline tables if available/missing
    echo_baseline_tables()
