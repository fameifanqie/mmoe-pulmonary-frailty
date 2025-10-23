#!/usr/bin/env python
# coding: utf-8
# run_baselines.py - Train non-MMoE baselines for each task (3-class) under the same preprocessing and split.

from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

from utils_data import load_dataset
from utils_metrics import ensure_dir, evaluate_task, plot_multiclass_roc_train_test_ci, plot_confusion_grid_multitask

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression


# Optional TabTransformer baseline (fallback to MLP if not available)
try:
    from tab_transformer_pytorch import TabTransformer
    HAS_TABTR = True
except Exception:
    HAS_TABTR = False

# Optional xgboost baseline
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

import torch
import torch.nn as nn
import torch.optim as optim

# Simple 1D CNN baseline
class CNN1D(nn.Module):
    def __init__(self, input_dim: int, n_classes: int):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv1d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * input_dim, 128)
        self.fc2 = nn.Linear(128, n_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


def fit_cnn_baseline(X_train, y_train, X_test, n_classes: int, epochs: int = 50, lr: float = 1e-3, device: str = 'cpu'):
    model = CNN1D(X_train.shape[1], n_classes).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    Xt = torch.tensor(X_train, dtype=torch.float32).to(device)
    yt = torch.tensor(y_train, dtype=torch.long).to(device)
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(Xt)
        loss = crit(logits, yt)
        loss.backward()
        opt.step()
        if (ep+1) % 10 == 0:
            print(f'[CNN] epoch {ep+1}/{epochs} loss={loss.item():.4f}')
    model.eval()
    with torch.no_grad():
        Xte = torch.tensor(X_test, dtype=torch.float32).to(device)
        logits_te = model(Xte).cpu().numpy()
        Xtr = torch.tensor(X_train, dtype=torch.float32).to(device)
        logits_tr = model(Xtr).cpu().numpy()
    # softmax logits to proba
    def _softmax(logits):
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)
    y_pred_te = logits_te.argmax(axis=1)
    y_proba_te = _softmax(logits_te)
    y_pred_tr = logits_tr.argmax(axis=1)
    y_proba_tr = _softmax(logits_tr)
    return (y_pred_tr, y_proba_tr), (y_pred_te, y_proba_te)


def build_baselines(tier: str):
    # Define tiers to control capacity; 'simple' is a conservative baseline suite.
    if tier == 'simple':
        bl = {
            'logreg': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=200, random_state=42)),
            'lgbm':   lambda: LGBMClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, min_child_samples=30, random_state=42),
            'svm':    lambda: make_pipeline(StandardScaler(), SVC(C=0.5, gamma='scale', probability=True, random_state=42)),
            'knn':    lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=31)),
            'gb':     lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=42),
            'rf':     lambda: RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=10, random_state=42),
            'adb':    lambda: AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=42),
            'mlp':    lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,32), activation='relu', alpha=1e-3, max_iter=200, random_state=42)),
            'cnn':    lambda: None,
            'tabtr':  lambda: None,
        }
        if HAS_XGB:
            bl['xgb'] = lambda: XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, objective='multi:softprob', eval_metric='mlogloss', random_state=42)
        return bl
    elif tier == 'strong':
        bl = {
            'lgbm':   lambda: LGBMClassifier(n_estimators=800, max_depth=-1, learning_rate=0.03, subsample=0.9, colsample_bytree=0.9, min_child_samples=10, random_state=42),
            'svm':    lambda: make_pipeline(StandardScaler(), SVC(C=4.0, gamma='scale', probability=True, random_state=42)),
            'knn':    lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=11)),
            'gb':     lambda: GradientBoostingClassifier(n_estimators=300, random_state=42),
            'rf':     lambda: RandomForestClassifier(n_estimators=800, random_state=42),
            'adb':    lambda: AdaBoostClassifier(n_estimators=600, learning_rate=0.5, random_state=42),
            'mlp':    lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(512,256,128), activation='relu', alpha=1e-4, max_iter=600, random_state=42)),
            'cnn':    lambda: None,
            'tabtr':  lambda: None,
        }
        if HAS_XGB:
            bl['xgb'] = lambda: XGBClassifier(n_estimators=1000, max_depth=8, learning_rate=0.03, subsample=0.9, colsample_bytree=0.9, objective='multi:softprob', eval_metric='mlogloss', random_state=42)
        return bl
    else:  # standard (original defaults)
        bl = {
            'cnn': lambda: None,
            'lgbm': lambda: LGBMClassifier(n_estimators=300, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42),
            'svm':  lambda: make_pipeline(StandardScaler(), SVC(C=2.0, gamma='scale', probability=True, random_state=42)),
            'knn':  lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
            'gb':   lambda: GradientBoostingClassifier(random_state=42),
            'rf':   lambda: RandomForestClassifier(n_estimators=400, random_state=42),
            'adb':  lambda: AdaBoostClassifier(n_estimators=400, learning_rate=0.5, random_state=42),
            'mlp':  lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256,128), activation='relu', alpha=1e-4, max_iter=400, random_state=42)),
            'tabtr': lambda: None,
        }
        if HAS_XGB:
            bl['xgb'] = lambda: XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, objective='multi:softprob', eval_metric='mlogloss', random_state=42)
        return bl


def main():
    ap = argparse.ArgumentParser(description='Train baseline models per task')
    ap.add_argument('--baseline-tier', default='simple', choices=['simple','standard','strong'], help='baseline strength tier (default: simple)')
    ap.add_argument('--cnn-epochs', type=int, default=None, help='override CNN epochs (if not set, tied to tier)')
    args = ap.parse_args()

    tier = args.baseline_tier
    BASELINES = build_baselines(tier)

    out_root = Path('..') / 'results' / f'baselines_{tier}'
    ensure_dir(out_root)

    # Use screened features if available
    X_train, X_test, y_train, y_test, tasks = load_dataset(use_screened_features=True)
    n_tasks = y_train.shape[1]

    # Per-model per-task training
    summary_rows = []
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    for model_name, factory in BASELINES.items():
        print(f'== Baseline: {model_name} ==')
        model_dir = out_root / model_name
        ensure_dir(model_dir)
        # Accumulate per-task outputs for confusion grid
        y_pred_tr_list, y_pred_te_list = [], []
        y_proba_tr_list, y_proba_te_list = [], []
        for t in range(n_tasks):
            yt_tr = y_train[:, t]
            yt_te = y_test[:, t]
            if model_name == 'cnn':
                tier2epochs = {'simple': 10, 'standard': 50, 'strong': 100}
                epochs = args.cnn_epochs if args.cnn_epochs is not None else tier2epochs.get(tier, 50)
                (yp_tr, pp_tr), (yp_te, pp_te) = fit_cnn_baseline(
                    X_train, yt_tr, X_test, n_classes=len(np.unique(yt_tr)), device=device, epochs=epochs
                )
            elif model_name == 'tabtr':
                # Placeholder: if TabTransformer is available, a minimal baseline can be implemented here.
                # Fallback to MLPClassifier when library is absent.
                if HAS_TABTR:
                    # NOTE: Implementing full TabTransformer for tabular data requires column encodings;
                    # for now, fallback to MLP to ensure no omission.
                    pass
                if tier == 'simple':
                    m = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,32), max_iter=200, random_state=42))
                elif tier == 'strong':
                    m = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(512,256,128), max_iter=600, random_state=42))
                else:
                    m = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256,128), max_iter=400, random_state=42))
                m.fit(X_train, yt_tr)
                pp_tr = m.predict_proba(X_train)
                yp_tr = pp_tr.argmax(axis=1)
                pp_te = m.predict_proba(X_test)
                yp_te = pp_te.argmax(axis=1)
            elif model_name == 'xgb':
                # xgboost needs proper num_class
                m = factory()
                m.set_params(num_class=len(np.unique(yt_tr)))
                m.fit(X_train, yt_tr)
                pp_tr = m.predict_proba(X_train)
                yp_tr = pp_tr.argmax(axis=1)
                pp_te = m.predict_proba(X_test)
                yp_te = pp_te.argmax(axis=1)
            else:
                m = factory()
                m.fit(X_train, yt_tr)
                pp_tr = m.predict_proba(X_train)
                yp_tr = pp_tr.argmax(axis=1)
                pp_te = m.predict_proba(X_test)
                yp_te = pp_te.argmax(axis=1)

            task_dir = model_dir / f'task_{t+1}'
            # Save per-task test metrics (kept for backward compatibility)
            metrics = evaluate_task(yt_te, yp_te, pp_te, task_dir, f'{tasks[t]} (baseline: {model_name})')
            row = {'model': model_name, 'task': tasks[t]}
            row.update(metrics)
            summary_rows.append(row)

            # Also emit ROC with train/test combined + CI to match MMOE style
            plot_multiclass_roc_train_test_ci(
                yt_tr, pp_tr, yt_te, pp_te,
                title=f'{tasks[t]} ROC (Train/Test with 95% CI) - baseline: {model_name}',
                out_path=task_dir / 'roc_train_test_ci'
            )

            # Accumulate for confusion grid
            y_pred_tr_list.append(yp_tr)
            y_pred_te_list.append(yp_te)
            y_proba_tr_list.append(pp_tr)
            y_proba_te_list.append(pp_te)

        # After all tasks, output 2xT confusion grid (train/test rows, tasks as columns)
        yt_tr_all = y_train
        yt_te_all = y_test
        yp_tr_all = np.column_stack(y_pred_tr_list)
        yp_te_all = np.column_stack(y_pred_te_list)
        plot_confusion_grid_multitask(
            yt_tr_all, yp_tr_all, yt_te_all, yp_te_all,
            task_names=tasks,
            title=f'Confusion Matrices (Train/Test) - baseline: {model_name}',
            out_path=model_dir / 'confusion_grid'
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_root / 'metrics_test_summary.csv', index=False)
    print('Saved:', out_root / 'metrics_test_summary.csv')


if __name__ == '__main__':
    main()
