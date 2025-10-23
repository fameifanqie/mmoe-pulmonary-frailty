#!/usr/bin/env python3
# 17_feature_selection_lasso.py
# L1-regularized multinomial logistic regression (saga) to select features.
# - Mirrors utils_data column conventions (cat: cols[1:20], cont: cols[20:28], targets: last 3)
# - Per-task selection; emits per-task selected lists, coefficient tables, and a union file
# - Writes final_selected_features.csv for utils_data to consume (union across tasks)

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from utils_data import load_raw_dataframe


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _prep(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str], List[str], List[str]]:
    # Column layout consistent with utils_data.py
    cat_cols = df.columns[1:20].tolist()
    cont_cols = df.columns[20:28].tolist()
    y_cols = df.columns[-3:].tolist()

    X_cat = df[cat_cols].values.copy() if cat_cols else np.empty((len(df), 0))
    X_cont = df[cont_cols].values.copy() if cont_cols else np.empty((len(df), 0))
    y_all = df[y_cols].values.copy()

    # Label-encode categoricals
    if X_cat.size:
        for i, c in enumerate(cat_cols):
            if df[c].dtype == 'object' or str(df[c].dtype).startswith('category'):
                le = LabelEncoder() 
                X_cat[:, i] = le.fit_transform(X_cat[:, i])
        X_cat = X_cat.astype(np.int32)

    # Standardize continuous
    if X_cont.size:
        X_cont = StandardScaler().fit_transform(X_cont)

    parts = []
    names = []
    if X_cat.size:
        parts.append(X_cat)
        names.extend(cat_cols)
    if X_cont.size:
        parts.append(X_cont)
        names.extend(cont_cols)
    X = np.hstack(parts) if parts else np.empty((len(df), 0))
    return X, y_all, cat_cols, cont_cols, names


def _cv_best_C(X: np.ndarray, y: np.ndarray, Cs: List[float], cv_splits: int, seed: int) -> float:
    # Select C by 5-fold stratified CV maximizing accuracy (stable across sklearn versions)
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    best_C = Cs[0]
    best_score = -np.inf
    for C in Cs:
        clf = LogisticRegression(
            penalty='l1', solver='saga', C=C, max_iter=2000, n_jobs=None, random_state=seed
        )
        try:
            scores = cross_val_score(clf, X, y, cv=skf, scoring='accuracy')
        except Exception:
            scores = cross_val_score(clf, X, y, cv=skf)  # fallback default scoring
        m = float(np.mean(scores))
        if m > best_score:
            best_score, best_C = m, C
    return best_C


def _fit_and_select(X: np.ndarray, y: np.ndarray, feature_names: List[str], C: float, seed: int):
    # NOTE: multi_class is deprecated since sklearn 1.5 (defaults to 'multinomial'); omit it to avoid warnings.
    clf = LogisticRegression(
        penalty='l1', solver='saga', C=C, max_iter=4000, n_jobs=None, random_state=seed
    )
    clf.fit(X, y)
    # Coefs shape: (n_classes, n_features)
    coefs = clf.coef_
    # Select features with any non-zero coefficient across classes
    mask = (np.abs(coefs) > 1e-8).any(axis=0)
    selected = [f for f, m in zip(feature_names, mask) if m]
    coef_df = pd.DataFrame(coefs, columns=feature_names)
    coef_df.insert(0, 'class_idx', np.arange(coefs.shape[0]))
    return selected, coef_df


def main():
    ap = argparse.ArgumentParser(description='LASSO feature selection (multinomial LR L1) and export final list')
    ap.add_argument('--tasks', type=str, default='all', help='Tasks to run: all or comma list (1-based), e.g., 2,3')
    ap.add_argument('--cv-splits', type=int, default=5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--C-grid', type=str, default='0.01,0.03,0.1,0.3,1.0,3.0')
    ap.add_argument('--outdir', type=str, default='../results/tables/feature_screening/lasso')
    args = ap.parse_args()

    outdir = Path(args.outdir)
    ensure_dir(outdir)

    df = load_raw_dataframe()
    X, Y, cat_cols, cont_cols, feat_names = _prep(df)
    targets = df.columns[-3:].tolist()

    if args.tasks.strip().lower() == 'all':
        task_ids = list(range(Y.shape[1]))
    else:
        task_ids = [int(x.strip()) - 1 for x in args.tasks.split(',') if x.strip()]
        task_ids = [t for t in task_ids if 0 <= t < Y.shape[1]]

    C_grid = [float(x) for x in args.C_grid.split(',') if x.strip()]

    union_selected: set[str] = set()
    rows = []
    for t in task_ids:
        y = Y[:, t]
        best_C = _cv_best_C(X, y, C_grid, args.cv_splits, args.seed)
        selected, coef_df = _fit_and_select(X, y, feat_names, best_C, args.seed)

        # Save per-task
        pd.DataFrame({'feature': selected}).to_csv(outdir / f'selected_features_task{t+1}.csv', index=False)
        coef_df.to_csv(outdir / f'coef_task{t+1}.csv', index=False)
        union_selected.update(selected)
        rows.append({'task_id': t+1, 'task': targets[t], 'n_selected': len(selected), 'best_C': best_C})

    # Union across tasks = final selection list used by utils_data
    final_df = pd.DataFrame({'feature': sorted(union_selected)})
    ensure_dir(outdir)
    final_df.to_csv(outdir / 'final_selected_features.csv', index=False)

    # Small summary
    pd.DataFrame(rows).to_csv(outdir / 'selection_summary.csv', index=False)
    print('Wrote LASSO selection to', outdir)


if __name__ == '__main__':
    main()
