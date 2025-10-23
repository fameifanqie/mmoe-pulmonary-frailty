#!/usr/bin/env python3
# 18_feature_selection_stability.py
# Stability analysis for LASSO feature selection via repeated CV over seeds/splits.
# Emits per-task selection frequency tables and simple plots (optional).

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from utils_data import load_raw_dataframe


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _prep(df: pd.DataFrame):
    cat_cols = df.columns[1:20].tolist()
    cont_cols = df.columns[20:28].tolist()
    y_cols = df.columns[-3:].tolist()
    X_cat = df[cat_cols].values.copy() if cat_cols else np.empty((len(df), 0))
    X_cont = df[cont_cols].values.copy() if cont_cols else np.empty((len(df), 0))
    y_all = df[y_cols].values.copy()
    if X_cat.size:
        for i, c in enumerate(cat_cols):
            if df[c].dtype == 'object' or str(df[c].dtype).startswith('category'):
                X_cat[:, i] = LabelEncoder().fit_transform(X_cat[:, i])
        X_cat = X_cat.astype(np.int32)
    if X_cont.size:
        X_cont = StandardScaler().fit_transform(X_cont)
    names = []
    parts = []
    if X_cat.size:
        names.extend(cat_cols); parts.append(X_cat)
    if X_cont.size:
        names.extend(cont_cols); parts.append(X_cont)
    X = np.hstack(parts) if parts else np.empty((len(df), 0))
    return X, y_all, names, y_cols


def _select_once(X, y, C_grid: List[float], cv_splits: int, seed: int, feature_names: List[str]) -> List[str]:
    # Pick C by CV accuracy, then fit once and return selected features
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    best_C, best_score = None, -np.inf
    for C in C_grid:
        scores = []
        for tr, va in skf.split(X, y):
            # Omit deprecated multi_class kwarg (>=1.5 defaults to multinomial)
            clf = LogisticRegression(penalty='l1', solver='saga', C=C, max_iter=2000, random_state=seed)
            clf.fit(X[tr], y[tr])
            scores.append(clf.score(X[va], y[va]))
        m = float(np.mean(scores))
        if m > best_score:
            best_score, best_C = m, C
    # Fit on full with best_C
    clf = LogisticRegression(penalty='l1', solver='saga', C=best_C, max_iter=4000, random_state=seed)
    clf.fit(X, y)
    mask = (np.abs(clf.coef_) > 1e-8).any(axis=0)
    return [f for f, m in zip(feature_names, mask) if m]


def main():
    ap = argparse.ArgumentParser(description='Stability analysis for LASSO feature selection')
    ap.add_argument('--tasks', type=str, default='all')
    ap.add_argument('--seeds', type=str, default='42,43,44,45,46')
    ap.add_argument('--cv-splits', type=int, default=5)
    ap.add_argument('--C-grid', type=str, default='0.01,0.03,0.1,0.3,1.0,3.0')
    ap.add_argument('--threshold', type=float, default=0.6, help='Frequency threshold for stable features')
    ap.add_argument('--outdir', type=str, default='../results/tables/feature_screening/stability')
    args = ap.parse_args()

    outdir = Path(args.outdir)
    ensure_dir(outdir)

    df = load_raw_dataframe()
    X, Y, feat_names, y_cols = _prep(df)

    if args.tasks.strip().lower() == 'all':
        task_ids = list(range(Y.shape[1]))
    else:
        task_ids = [int(x.strip()) - 1 for x in args.tasks.split(',') if x.strip()]
        task_ids = [t for t in task_ids if 0 <= t < Y.shape[1]]
    seeds = [int(x) for x in args.seeds.split(',') if x.strip()]
    C_grid = [float(x) for x in args.C_grid.split(',') if x.strip()]

    for t in task_ids:
        y = Y[:, t]
        counts = {f: 0 for f in feat_names}
        for sd in seeds:
            sel = _select_once(X, y, C_grid, args.cv_splits, sd, feat_names)
            for f in sel:
                counts[f] += 1
        n_trials = len(seeds)
        freq_rows = []
        for f in feat_names:
            c = counts[f]
            freq_rows.append({'feature': f, 'count': c, 'n_trials': n_trials, 'frequency': c / n_trials})
        task_dir = outdir / f'task_{t+1}'
        ensure_dir(task_dir)
        df_freq = pd.DataFrame(freq_rows).sort_values('frequency', ascending=False)
        df_freq.to_csv(task_dir / 'selection_frequency.csv', index=False)
        # Stable set
        stable = df_freq[df_freq['frequency'] >= args.threshold]
        stable[['feature']].to_csv(task_dir / 'stable_features.csv', index=False)

    # Optional: global summary could be added if needed
    print('Wrote stability results to', outdir)


if __name__ == '__main__':
    main()
