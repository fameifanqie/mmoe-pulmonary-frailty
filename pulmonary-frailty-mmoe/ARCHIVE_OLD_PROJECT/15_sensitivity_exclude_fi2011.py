#!/usr/bin/env python
# 15_sensitivity_exclude_fi2011.py
# Train key models after excluding the 2011 frailty index feature.
# Outputs go to ../results/sensitivity/exclude_fi2011/{model}/task_i/

from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

from utils_data import load_dataset_excluding
from utils_metrics import ensure_dir, evaluate_task

from lightgbm import LGBMClassifier
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

MODELS = {
    'lgbm': lambda n_classes: LGBMClassifier(n_estimators=500, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42),
}
if HAS_XGB:
    MODELS['xgb'] = lambda n_classes: XGBClassifier(n_estimators=600, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, objective='multi:softprob', eval_metric='mlogloss', random_state=42, num_class=n_classes)

DROP_COLS = ['2011-frailty_index', '2011-frailty-index']



# Optional simple MMoE sensitivity (end-to-end on X), enable by flag
ENABLE_MMOE = True
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

class MMoE(nn.Module):
    def __init__(self, input_dim, num_tasks, num_classes_per_task, num_experts=6, expert_hidden_units=128):
        super().__init__()
        self.num_tasks = num_tasks
        self.num_experts = num_experts
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, expert_hidden_units), nn.ReLU(), nn.Dropout(0.5),
                nn.Linear(expert_hidden_units, input_dim)
            ) for _ in range(num_experts)
        ])
        self.gates = nn.ModuleList([
            nn.Sequential(nn.Linear(input_dim, num_experts), nn.Softmax(dim=1))
            for _ in range(num_tasks)
        ])
        self.task_layers = nn.ModuleList([nn.Linear(input_dim, expert_hidden_units) for _ in range(num_tasks)])
        self.out_layers = nn.ModuleList([nn.Linear(expert_hidden_units, c) for c in num_classes_per_task])
    def forward(self, x):
        expert_outs = torch.stack([e(x) for e in self.experts], dim=1)  # (B,E,D)
        outs = []
        for t in range(self.num_tasks):
            g = self.gates[t](x)  # (B,E)
            m = torch.einsum('be,bed->bd', g, expert_outs)
            h = torch.relu(self.task_layers[t](m))
            outs.append(self.out_layers[t](h))
        return torch.stack(outs, dim=1)  # (B,T,C)

def run_mmoe_sensitivity(X_train, y_train, X_test, n_tasks, n_classes_per_task, device='cpu', epochs=120, lr=1e-3):
    Xtr = torch.tensor(X_train, dtype=torch.float32).to(device)
    Xte = torch.tensor(X_test, dtype=torch.float32).to(device)
    ytrs = [torch.tensor(y_train[:, t], dtype=torch.long).to(device) for t in range(n_tasks)]
    model = MMoE(X_train.shape[1], n_tasks, n_classes_per_task).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        logits = model(Xtr)
        loss = 0
        for t in range(n_tasks):
            loss = loss + crit(logits[:, t, :], ytrs[t])
        loss.backward(); opt.step()
        if (ep+1) % 20 == 0:
            print(f'[MMoE] epoch {ep+1}/{epochs} loss={loss.item():.4f}')
    model.eval()
    with torch.no_grad():
        log_te = model(Xte).cpu().numpy()
    y_pred = log_te.argmax(axis=2)
    import numpy as np
    ex = np.exp(log_te - log_te.max(axis=2, keepdims=True))
    proba = ex / ex.sum(axis=2, keepdims=True)
    return y_pred, proba
def _train_eval_models(X_train, X_test, y_train, y_test, tasks, out_root: Path, label: str):
    """Common trainer for tabular baselines and optional MMoE.
    label is used in plot titles, e.g. 'include FI2011' / 'exclude FI2011'.
    """
    ensure_dir(out_root)

    for name, fac in MODELS.items():
        print('Model:', name, f'({label})')
        model_dir = out_root / name
        ensure_dir(model_dir)
        for t in range(y_train.shape[1]):
            n_classes = len(np.unique(y_train[:, t]))
            m = fac(n_classes)
            m.fit(X_train, y_train[:, t])
            pp = m.predict_proba(X_test)
            yp = pp.argmax(axis=1)
            task_dir = model_dir / f'task_{t+1}'
            metrics = evaluate_task(
                y_test[:, t], yp, pp, task_dir, f"{tasks[t]} ({label}, {name})"
            )
            pd.DataFrame([
                {'model': name, 'task': tasks[t], **metrics}
            ]).to_csv(model_dir / f'metrics_task{t+1}.csv', index=False)

    # Optional MMOE
    if ENABLE_MMOE and HAS_TORCH:
        print('Running MMoE...', f'({label})')
        model_dir = out_root / 'mmoe'
        ensure_dir(model_dir)
        n_tasks = y_train.shape[1]
        n_classes_per_task = [len(np.unique(y_train[:, t])) for t in range(n_tasks)]
        device = 'cuda' if (HAS_TORCH and torch.cuda.is_available()) else 'cpu'
        yp, pp = run_mmoe_sensitivity(
            X_train, y_train, X_test, n_tasks, n_classes_per_task, device=device
        )
        for t in range(n_tasks):
            task_dir = model_dir / f'task_{t+1}'
            metrics = evaluate_task(
                y_test[:, t], yp[:, t], pp[:, t, :], task_dir, f"{tasks[t]} ({label}, mmoe)"
            )
            pd.DataFrame([
                {'model': 'mmoe', 'task': tasks[t], **metrics}
            ]).to_csv(model_dir / f'metrics_task{t+1}.csv', index=False)


def _collect_metrics_rows(root: Path):
    rows = []
    for model_dir in root.glob('*'):
        if not model_dir.is_dir():
            continue
        for f in model_dir.glob('metrics_task*.csv'):
            try:
                df = pd.read_csv(f)
                df.insert(0, 'task_id', f.stem.replace('metrics_task', ''))
                df.insert(0, 'model_dir', model_dir.name)
                rows.append(df)
            except Exception:
                pass
    if rows:
        return pd.concat(rows, ignore_index=True)
    return pd.DataFrame()


def _write_compare_tables(include_root: Path, exclude_root: Path, *, out_suffix: str | None = None,
                          tasks_to_keep: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame] | tuple[None, None]:
    """Build per-model per-task comparison between include vs exclude.
    Optionally filter to a subset of tasks via `tasks_to_keep` (by task_id string or task name).
    If out_suffix is provided, write CSVs to ../results/tables/ with the suffix appended.
    Returns (merged_per_task_df, agg_df) or (None, None) if inputs missing.
    Diff is defined as exclude - include (positive => dropping FI2011 improved).
    """
    inc = _collect_metrics_rows(include_root)
    exc = _collect_metrics_rows(exclude_root)
    if inc.empty or exc.empty:
        print('[warn] include/exclude metrics missing; skip compare tables')
        return None, None

    # Normalize column for model name: prefer explicit 'model' in files
    def pick_model(df: pd.DataFrame) -> pd.Series:
        return df['model'] if 'model' in df.columns else df['model_dir']

    keep_metrics = [
        'accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'auc_macro'
    ]

    # Prepare pairs by (model, task)
    left = inc.copy()
    left['model_norm'] = pick_model(left)
    left = left[['model_norm', 'task', 'task_id'] + keep_metrics]
    left = left.rename(columns={m: f'{m}_include' for m in keep_metrics})

    right = exc.copy()
    right['model_norm'] = pick_model(right)
    right = right[['model_norm', 'task', 'task_id'] + keep_metrics]
    right = right.rename(columns={m: f'{m}_exclude' for m in keep_metrics})

    merged = pd.merge(left, right, on=['model_norm', 'task', 'task_id'], how='inner')

    # Optional task filter
    if tasks_to_keep:
        # tasks_to_keep may contain task_ids (as strings) or task names; keep if either matches
        tset = set(map(str, tasks_to_keep))
        merged = merged[merged['task_id'].astype(str).isin(tset) | merged['task'].astype(str).isin(tset)]

    for m in keep_metrics:
        merged[f'{m}_diff_excl_minus_incl'] = merged[f'{m}_exclude'] - merged[f'{m}_include']

    tables_dir = Path('..') / 'results' / 'tables'
    ensure_dir(tables_dir)

    if out_suffix is not None:
        merged.to_csv(tables_dir / f'fi2011_compare_per_task{out_suffix}.csv', index=False)

    # Aggregate over tasks per model
    agg = merged.groupby('model_norm').mean(numeric_only=True).reset_index()
    if out_suffix is not None:
        agg.to_csv(tables_dir / f'fi2011_compare_agg{out_suffix}.csv', index=False)
        print('Compare tables written to', tables_dir, 'suffix=', out_suffix)
    return merged, agg


def main():
    parser = argparse.ArgumentParser(description='Sensitivity to FI2011: include vs exclude')
    parser.add_argument('--mode', choices=['exclude', 'include', 'compare', 'compare-multi'], default='exclude',
                        help='exclude: drop FI2011 only; include: keep FI2011 only; compare: run both and write diff tables; compare-multi: repeat compare across seeds (no training change).')
    parser.add_argument('--seeds', type=str, default='',
                        help='Comma-separated seeds for compare-multi (e.g., 42,43,44). If empty, defaults to 42,43,44.')
    parser.add_argument('--drop-task1', action='store_true',
                        help='When summarizing diffs, drop Task1 from comparison tables (conservative, avoids potential leakage influence).')
    args = parser.parse_args()

    # Roots
    base = Path('..') / 'results' / 'sensitivity'
    root_excl = base / 'exclude_fi2011'
    root_incl = base / 'include_fi2011'

    if args.mode in ('exclude', 'compare'):
        X_train, X_test, y_train, y_test, tasks = load_dataset_excluding(DROP_COLS)
        _train_eval_models(X_train, X_test, y_train, y_test, tasks, root_excl, 'exclude FI2011')
        print('Sensitivity outputs (exclude) in', root_excl)

    if args.mode in ('include', 'compare'):
        # Same pipeline, without dropping columns
        from utils_data import load_dataset
        X_train, X_test, y_train, y_test, tasks = load_dataset()
        _train_eval_models(X_train, X_test, y_train, y_test, tasks, root_incl, 'include FI2011')
        print('Sensitivity outputs (include) in', root_incl)

    if args.mode == 'compare':
        # Always emit both: full (all tasks) and main analysis (2015/2018)
        _write_compare_tables(root_incl, root_excl, out_suffix='', tasks_to_keep=None)
        _write_compare_tables(root_incl, root_excl, out_suffix='_main_analysis', tasks_to_keep=['2', '3'])

    if args.mode == 'compare-multi':
        # Seeds
        if args.seeds.strip():
            seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
        else:
            seeds = [42, 43, 44]

        merged_full_list = []
        agg_full_list = []
        merged_main_list = []
        agg_main_list = []

        for sd in seeds:
            print('[compare-multi] seed =', sd)
            # Seeded roots to avoid overwrite
            root_excl_s = base / f'exclude_fi2011_seed{sd}'
            root_incl_s = base / f'include_fi2011_seed{sd}'

            X_train, X_test, y_train, y_test, tasks = load_dataset_excluding(DROP_COLS, random_state=sd)
            _train_eval_models(X_train, X_test, y_train, y_test, tasks, root_excl_s, f'exclude FI2011 (seed={sd})')
            X_train, X_test, y_train, y_test, tasks = __import__('utils_data').load_dataset(random_state=sd)
            _train_eval_models(X_train, X_test, y_train, y_test, tasks, root_incl_s, f'include FI2011 (seed={sd})')

            # Summarize: full
            merged_full, agg_full = _write_compare_tables(root_incl_s, root_excl_s, out_suffix=None, tasks_to_keep=None)
            if merged_full is not None:
                merged_full['seed'] = sd
                agg_full['seed'] = sd
                merged_full_list.append(merged_full)
                agg_full_list.append(agg_full)
            # Summarize: main analysis (keep tasks 2 and 3)
            merged_main, agg_main = _write_compare_tables(root_incl_s, root_excl_s, out_suffix=None, tasks_to_keep=['2', '3'])
            if merged_main is not None:
                merged_main['seed'] = sd
                agg_main['seed'] = sd
                merged_main_list.append(merged_main)
                agg_main_list.append(agg_main)

        if merged_full_list:
            tables_dir = Path('..') / 'results' / 'tables'
            ensure_dir(tables_dir)
            # Write FULL set (all tasks)
            merged_all_full = pd.concat(merged_full_list, ignore_index=True)
            agg_all_full = pd.concat(agg_full_list, ignore_index=True)

            by_model_full = agg_all_full.groupby('model_norm')
            mean_full = by_model_full.mean(numeric_only=True).reset_index()
            std_full = by_model_full.std(numeric_only=True).reset_index()
            median_full = by_model_full.median(numeric_only=True).reset_index()
            # suffix columns for std and median
            std_full = std_full.add_suffix('_std')
            median_full = median_full.add_suffix('_median')
            summary_full = mean_full.merge(std_full, left_on='model_norm', right_on='model_norm_std', how='left')
            if 'model_norm_std' in summary_full.columns:
                summary_full = summary_full.drop(columns=['model_norm_std'])
            summary_full = summary_full.merge(median_full, left_on='model_norm', right_on='model_norm_median', how='left')
            if 'model_norm_median' in summary_full.columns:
                summary_full = summary_full.drop(columns=['model_norm_median'])
            # wins count
            for m in ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'auc_macro']:
                col = f'{m}_diff_excl_minus_incl'
                wins = agg_all_full.groupby('model_norm')[col].apply(lambda s: int((s > 0).sum())).rename(f'{col}_wins')
                summary_full = summary_full.merge(wins, on='model_norm', how='left')
            summary_full['n_seeds'] = len(seeds)

            merged_all_full.to_csv(tables_dir / 'fi2011_compare_per_task_multi_seed.csv', index=False)
            agg_all_full.to_csv(tables_dir / 'fi2011_compare_agg_multi_seed_raw.csv', index=False)
            summary_full.to_csv(tables_dir / 'fi2011_compare_agg_multi_seed_summary.csv', index=False)

            # Write MAIN analysis set (tasks 2 & 3)
            if merged_main_list:
                merged_all_main = pd.concat(merged_main_list, ignore_index=True)
                agg_all_main = pd.concat(agg_main_list, ignore_index=True)

                by_model_main = agg_all_main.groupby('model_norm')
                mean_main = by_model_main.mean(numeric_only=True).reset_index()
                std_main = by_model_main.std(numeric_only=True).reset_index()
                median_main = by_model_main.median(numeric_only=True).reset_index()
                std_main = std_main.add_suffix('_std')
                median_main = median_main.add_suffix('_median')
                summary_main = mean_main.merge(std_main, left_on='model_norm', right_on='model_norm_std', how='left')
                if 'model_norm_std' in summary_main.columns:
                    summary_main = summary_main.drop(columns=['model_norm_std'])
                summary_main = summary_main.merge(median_main, left_on='model_norm', right_on='model_norm_median', how='left')
                if 'model_norm_median' in summary_main.columns:
                    summary_main = summary_main.drop(columns=['model_norm_median'])
                for m in ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'auc_macro']:
                    col = f'{m}_diff_excl_minus_incl'
                    wins = agg_all_main.groupby('model_norm')[col].apply(lambda s: int((s > 0).sum())).rename(f'{col}_wins')
                    summary_main = summary_main.merge(wins, on='model_norm', how='left')
                summary_main['n_seeds'] = len(seeds)

                merged_all_main.to_csv(tables_dir / 'fi2011_compare_per_task_multi_seed_main_analysis.csv', index=False)
                agg_all_main.to_csv(tables_dir / 'fi2011_compare_agg_multi_seed_raw_main.csv', index=False)
                summary_main.to_csv(tables_dir / 'fi2011_compare_agg_multi_seed_summary_main.csv', index=False)
            print('Multi-seed comparison tables written to', tables_dir)

if __name__ == '__main__':
    main()
