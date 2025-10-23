#!/usr/bin/env python3
# 16_smote_diagnostics.py
# Diagnostics for SMOTE: compare distributions between original and synthetic samples
# per task and per (minority) class, without changing the training pipeline.
#
# Outputs (for each task_i) under ../results/tables/smote_diagnostics/task_i/:
# - ks_stats.csv: KS statistics (D, p) + means/stds for original vs synthetic on continuous features
# - class_counts.csv: counts of original/resampled/synthetic per class
# - hist_*.svg: per-feature hist/KDE overlay plots (minority class)
# - tsne_by_origin.svg: t-SNE colored by origin (original vs synthetic)
# - tsne_minor_by_origin.svg: t-SNE within the minority class only
# Additionally, a project-level summary ../results/tables/smote_diagnostics/summary_all_tasks.csv

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# Ensure headless matplotlib
import mpl_nogui  # noqa: F401
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import NearestNeighbors
from sklearn.manifold import TSNE
from imblearn.over_sampling import SMOTE

from utils_data import load_raw_dataframe


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def preprocess_for_diagnostics(df: pd.DataFrame, *, verbose: bool = True):
    """Mimic utils_data.preprocess_multitask to obtain X, y and feature name splits.
    Returns X (scaled cont + encoded cat), y (last 3 columns),
    categorical feature names, continuous feature names, and categorical dimension.
    """
    # Assumptions consistent with utils_data.py
    categorical_features = df.columns[1:20].tolist()
    continuous_features = df.columns[20:28].tolist()
    target_columns = df.columns[-3:].tolist()

    X_cat = df[categorical_features].values.copy() if categorical_features else np.empty((len(df), 0))
    X_cont = df[continuous_features].values.copy() if continuous_features else np.empty((len(df), 0))
    y = df[target_columns].values.copy()

    # Scale continuous
    if X_cont.size:
        scaler = StandardScaler()
        X_cont = scaler.fit_transform(X_cont)

    # Encode categoricals
    if X_cat.size:
        for i, col in enumerate(categorical_features):
            if df[col].dtype == 'object' or str(df[col].dtype).startswith('category'):
                le = LabelEncoder()
                X_cat[:, i] = le.fit_transform(X_cat[:, i])
        X_cat = X_cat.astype(np.int32)

    parts = []
    if X_cat.size:
        parts.append(X_cat)
    if X_cont.size:
        parts.append(X_cont)
    X = np.hstack(parts) if parts else np.empty((len(df), 0))
    cat_dim = X_cat.shape[1] if X_cat.size else 0
    if verbose:
        print('[diag] X shape:', X.shape, 'cat_dim:', cat_dim, '#cont:', len(continuous_features))
    return X, y, categorical_features, continuous_features, cat_dim, target_columns


def smote_once(X: np.ndarray, y_task: np.ndarray, *, random_state: int = 42):
    sm = SMOTE(random_state=random_state)
    X_res, y_res = sm.fit_resample(X, y_task)
    return X_res, y_res


def mark_origin_rows(X_orig: np.ndarray, X_res: np.ndarray, *, tol: float = 1e-12) -> np.ndarray:
    """Return boolean mask of shape (X_res.shape[0],) that is True for rows that
    exactly match an original row (within tol). Others are considered synthetic.
    """
    if X_orig.shape[0] == 0:
        return np.zeros((X_res.shape[0],), dtype=bool)
    nn = NearestNeighbors(n_neighbors=1, algorithm='auto')
    nn.fit(X_orig)
    dist, _ = nn.kneighbors(X_res, return_distance=True)
    return (dist.reshape(-1) <= tol)


def ks_test(a: np.ndarray, b: np.ndarray):
    try:
        from scipy.stats import ks_2samp
        stat, p = ks_2samp(a, b)
        return float(stat), float(p)
    except Exception:
        # Fallback: simple D statistic approximation without p-value
        def _ecdf(x):
            xs = np.sort(x)
            return xs, np.arange(1, len(xs) + 1) / len(xs)
        xa, ya = _ecdf(a)
        xb, yb = _ecdf(b)
        # Merge grids
        grid = np.sort(np.unique(np.concatenate([xa, xb])))
        Fa = np.searchsorted(xa, grid, side='right') / len(xa)
        Fb = np.searchsorted(xb, grid, side='right') / len(xb)
        D = float(np.max(np.abs(Fa - Fb)))
        return D, float('nan')


def plot_hist_kde(ax, data, label, color):
    ax.hist(data, bins=30, density=True, alpha=0.35, color=color, label=label)
    try:
        import seaborn as sns  # optional
        sns.kdeplot(data, ax=ax, color=color)
    except Exception:
        pass


def run_task_diag(task_idx: int, X: np.ndarray, y: np.ndarray, cont_names: list[str], cat_dim: int,
                  out_dir: Path, random_state: int = 42, tsne: bool = True):
    ensure_dir(out_dir)
    yt = y[:, task_idx]
    X_res, y_res = smote_once(X, yt, random_state=random_state)

    # Identify original vs synthetic in resampled data
    is_orig = mark_origin_rows(X, X_res)
    is_syn = ~is_orig

    # Class counts summary
    uniq, cnts = np.unique(yt, return_counts=True)
    uniq_res, cnts_res = np.unique(y_res, return_counts=True)
    counts_rows = []
    for c in uniq_res:
        orig_n = int(cnts[uniq.tolist().index(c)]) if c in uniq.tolist() else 0
        res_n = int(cnts_res[uniq_res.tolist().index(c)])
        syn_n = int(np.sum((y_res == c) & is_syn))
        counts_rows.append({'class': int(c), 'n_original': orig_n, 'n_resampled': res_n, 'n_synthetic': syn_n})
    pd.DataFrame(counts_rows).to_csv(out_dir / 'class_counts.csv', index=False)

    # Minority class label in ORIGINAL
    minority_label = int(uniq[np.argmin(cnts)])

    # KS stats for continuous features on minority class
    cont_slice = slice(cat_dim, cat_dim + len(cont_names))
    rows = []
    for j, fname in enumerate(cont_names):
        # values in ORIGINAL minority
        v_orig = X[yt == minority_label, cont_slice.start + j]
        # values in SYNTHETIC minority (after SMOTE)
        v_syn = X_res[(y_res == minority_label) & is_syn, cont_slice.start + j]
        if v_syn.size == 0 or v_orig.size == 0:
            D, p = np.nan, np.nan
        else:
            D, p = ks_test(v_orig.astype(float), v_syn.astype(float))
        rows.append({
            'feature': fname,
            'class': minority_label,
            'orig_mean': float(np.mean(v_orig)) if v_orig.size else np.nan,
            'orig_std': float(np.std(v_orig, ddof=1)) if v_orig.size > 1 else np.nan,
            'syn_mean': float(np.mean(v_syn)) if v_syn.size else np.nan,
            'syn_std': float(np.std(v_syn, ddof=1)) if v_syn.size > 1 else np.nan,
            'n_orig': int(v_orig.size),
            'n_syn': int(v_syn.size),
            'ks_D': D,
            'ks_p': p,
        })
        # Plot per-feature histogram/KDE overlay
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        if v_orig.size:
            plot_hist_kde(ax, v_orig, label='original', color='#1f77b4')
        if v_syn.size:
            plot_hist_kde(ax, v_syn, label='synthetic', color='#ff7f0e')
        ax.set_title(f'Task {task_idx+1} minority={minority_label} - {fname}')
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f'hist_{fname}.svg')
        plt.close(fig)

    ks_df = pd.DataFrame(rows)
    ks_df.to_csv(out_dir / 'ks_stats.csv', index=False)

    # t-SNE visualization (all samples, by origin)
    if tsne:
        try:
            n = X_res.shape[0]
            # heuristic perplexity
            perp = int(max(5, min(30, n // 20)))
            tsne = TSNE(n_components=2, perplexity=perp, learning_rate='auto', init='random', random_state=random_state)
            Z = tsne.fit_transform(X_res)
            # by origin
            fig, ax = plt.subplots(figsize=(6.4, 4.8))
            ax.scatter(Z[is_orig, 0], Z[is_orig, 1], s=6, c='#1f77b4', alpha=0.5, label='original')
            ax.scatter(Z[is_syn, 0], Z[is_syn, 1], s=6, c='#ff7f0e', alpha=0.5, label='synthetic')
            ax.set_title(f'Task {task_idx+1} t-SNE by origin')
            ax.legend(markerscale=2)
            fig.tight_layout()
            fig.savefig(out_dir / 'tsne_by_origin.svg')
            plt.close(fig)
            # minority only
            mask_min = (y_res == minority_label)
            fig, ax = plt.subplots(figsize=(6.4, 4.8))
            ax.scatter(Z[mask_min & is_orig, 0], Z[mask_min & is_orig, 1], s=8, c='#1f77b4', alpha=0.6, label='orig(min)')
            ax.scatter(Z[mask_min & is_syn, 0], Z[mask_min & is_syn, 1], s=8, c='#ff7f0e', alpha=0.6, label='syn(min)')
            ax.set_title(f'Task {task_idx+1} t-SNE minority={minority_label} by origin')
            ax.legend(markerscale=2)
            fig.tight_layout()
            fig.savefig(out_dir / 'tsne_minor_by_origin.svg')
            plt.close(fig)
        except Exception as e:
            print('[diag] t-SNE failed:', e)

    return ks_df


def main():
    ap = argparse.ArgumentParser(description='SMOTE diagnostics: original vs synthetic distributions')
    ap.add_argument('--random-state', type=int, default=42)
    ap.add_argument('--tasks', type=str, default='all', help='Comma-separated task indices (1-based) or "all"')
    ap.add_argument('--no-tsne', action='store_true', help='Disable t-SNE to speed up')
    args = ap.parse_args()

    out_root = Path('..') / 'results' / 'tables' / 'smote_diagnostics'
    ensure_dir(out_root)

    df = load_raw_dataframe()
    X, y, cat_names, cont_names, cat_dim, targets = preprocess_for_diagnostics(df)

    if args.tasks.strip().lower() == 'all':
        task_ids = list(range(y.shape[1]))
    else:
        task_ids = [int(t.strip()) - 1 for t in args.tasks.split(',') if t.strip()]
        task_ids = [t for t in task_ids if 0 <= t < y.shape[1]]

    all_rows = []
    for t in task_ids:
        print(f'[diag] Task {t+1}/{y.shape[1]} ({targets[t]})')
        task_dir = out_root / f'task_{t+1}'
        ks_df = run_task_diag(t, X, y, cont_names, cat_dim, task_dir, random_state=args.random_state, tsne=(not args.no_tsne))
        ks_df.insert(0, 'task', targets[t])
        ks_df.insert(0, 'task_id', t+1)
        all_rows.append(ks_df)

    if all_rows:
        big = pd.concat(all_rows, ignore_index=True)
        big.to_csv(out_root / 'summary_all_tasks.csv', index=False)
        print('Wrote diagnostics to', out_root)
    else:
        print('[diag] No tasks to process')


if __name__ == '__main__':
    main()

