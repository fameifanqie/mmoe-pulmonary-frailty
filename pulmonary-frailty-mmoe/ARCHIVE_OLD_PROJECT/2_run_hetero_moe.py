#!/usr/bin/env python
# coding: utf-8
# Heterogeneous Experts + Stacking meta-learner for each task.
# Enhanced version with all project models integrated, ROC plots with 95% CI, and comprehensive evaluation.

from __future__ import annotations
import mpl_nogui  # noqa: F401
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# Try to import PyTorch with fallback
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

from utils_data import load_dataset
from utils_metrics import (
    ensure_dir, evaluate_multitask, emit_baseline_style_multitask,
    plot_multiclass_roc_train_test_ci, plot_confusion_grid_multitask,
    plot_confusion  # Import standard confusion matrix plotter
)

from lightgbm import LGBMClassifier

# Optional imports with fallbacks
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from tab_transformer_pytorch import TabTransformer
    HAS_TABTR = True
except Exception:
    HAS_TABTR = False

try:
    from cascade_forest import CascadeForestClassifier
    HAS_DEEPFOREST = True
except Exception:
    HAS_DEEPFOREST = False

# Simple 1D CNN for heterogeneous expert ensemble (if PyTorch available)
if HAS_TORCH:
    class CNN1D(nn.Module):
        def __init__(self, input_dim: int, n_classes: int):
            super().__init__()
            self.conv1 = nn.Conv1d(1, 16, 3, padding=1)
            self.conv2 = nn.Conv1d(16, 32, 3, padding=1)
            self.fc1 = nn.Linear(32 * input_dim, 128)
            self.fc2 = nn.Linear(128, n_classes)

        def forward(self, x):
            x = x.unsqueeze(1)  # (batch, 1, features)
            x = torch.relu(self.conv1(x))
            x = torch.relu(self.conv2(x))
            x = x.view(x.size(0), -1)  # flatten
            x = torch.relu(self.fc1(x))
            return self.fc2(x)
else:
    CNN1D = None

def fit_cnn_expert(X_train, y_train, X_test, n_classes: int, epochs: int = 50, lr: float = 1e-3):
    """Train CNN expert and return probabilities for both train and test sets."""
    if not HAS_TORCH:
        raise ImportError("PyTorch not available for CNN expert")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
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

    model.eval()
    with torch.no_grad():
        # Test predictions
        Xte = torch.tensor(X_test, dtype=torch.float32).to(device)
        logits_te = model(Xte).cpu().numpy()
        # Train predictions
        logits_tr = model(Xt).cpu().numpy()

    # Convert logits to probabilities
    def _softmax(logits):
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    y_proba_te = _softmax(logits_te)
    y_proba_tr = _softmax(logits_tr)

    return y_proba_tr, y_proba_te

def fit_deepforest_expert(X_train, y_train, X_test):
    """Train DeepForest expert."""
    if HAS_DEEPFOREST:
        model = CascadeForestClassifier(
            n_estimators=100,
            max_layers=6,
            random_state=42,
            verbose=0
        )
    else:
        # Fallback to RandomForest
        model = RandomForestClassifier(n_estimators=100, random_state=42)

    model.fit(X_train, y_train)
    proba_tr = model.predict_proba(X_train)
    proba_te = model.predict_proba(X_test)
    return proba_tr, proba_te

# Comprehensive expert ensemble including all project models
EXPERTS = {
    'lgbm': lambda: LGBMClassifier(
        n_estimators=300, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, random_state=42
    ),
    'svm': lambda: make_pipeline(
        StandardScaler(),
        SVC(C=2.0, gamma='scale', probability=True, random_state=42)
    ),
    'mlp': lambda: make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(256,128), activation='relu',
            alpha=1e-4, max_iter=400, random_state=42
        )
    ),
    'knn': lambda: make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=15)
    ),
    'rf': lambda: RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_leaf=5, random_state=42
    ),
    'gb': lambda: GradientBoostingClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42
    ),
    'adaboost': lambda: AdaBoostClassifier(
        n_estimators=200, learning_rate=0.8, random_state=42
    ),
    'logreg': lambda: make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=300, random_state=42)
    ),
}

# Add optional experts
if HAS_XGB:
    EXPERTS['xgb'] = lambda: XGBClassifier(
        n_estimators=400, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        objective='multi:softprob', eval_metric='mlogloss', random_state=42
    )

# Special experts that need custom handling (only include if dependencies are available)
SPECIAL_EXPERTS = []
if HAS_TORCH:
    SPECIAL_EXPERTS.append('cnn')
if HAS_DEEPFOREST:
    SPECIAL_EXPERTS.append('deepforest')

META = lambda n_classes: LogisticRegression(max_iter=200, multi_class='auto')

def oof_stack_proba(model_factory, X, y, X_test, n_splits=5, random_state=42):
    """Out-of-fold stacking with probability outputs."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    n_classes = len(np.unique(y))
    oof = np.zeros((X.shape[0], n_classes))
    test_blend = np.zeros((X_test.shape[0], n_classes))

    for tr_idx, va_idx in kf.split(X):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        m = model_factory()
        if hasattr(m, 'set_params') and m.__class__.__name__ == 'XGBClassifier':
            m.set_params(num_class=n_classes)

        m.fit(X_tr, y_tr)
        oof[va_idx] = m.predict_proba(X_va)
        test_blend += m.predict_proba(X_test) / n_splits

    return oof, test_blend

def oof_stack_special_expert(expert_name, X, y, X_test, n_splits=5, random_state=42):
    """Handle special experts (CNN, DeepForest) with custom training."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    n_classes = len(np.unique(y))
    oof = np.zeros((X.shape[0], n_classes))
    test_blend = np.zeros((X_test.shape[0], n_classes))

    for tr_idx, va_idx in kf.split(X):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        if expert_name == 'cnn':
            proba_tr, proba_va = fit_cnn_expert(X_tr, y_tr, X_va, n_classes)
            oof[va_idx] = proba_va
            # For test blend, train on full fold data
            _, proba_te = fit_cnn_expert(X_tr, y_tr, X_test, n_classes)
            test_blend += proba_te / n_splits

        elif expert_name == 'deepforest':
            proba_tr, proba_va = fit_deepforest_expert(X_tr, y_tr, X_va)
            oof[va_idx] = proba_va
            # For test blend
            _, proba_te = fit_deepforest_expert(X_tr, y_tr, X_test)
            test_blend += proba_te / n_splits

    return oof, test_blend

def main():
    # Create output directory matching mmoe_deepforest style
    out_root = Path('..') / 'results' / 'hetero_moe'
    ensure_dir(out_root)

    # Use screened features if available
    X_train, X_test, y_train, y_test, tasks = load_dataset(use_screened_features=True)
    n_tasks = y_train.shape[1]

    print(f"Dataset shape: X_train={X_train.shape}, y_train={y_train.shape}")
    print(f"Number of tasks: {n_tasks}")
    print(f"Tasks: {tasks}")

    # Store results for each task
    all_train_probas = []
    all_test_probas = []
    summary_rows = []

    for t in range(n_tasks):
        print(f"\n=== Task {t+1}: {tasks[t]} ===")
        yt_tr = y_train[:, t]
        yt_te = y_test[:, t]

        expert_oof_list = []
        expert_test_list = []
        expert_names = []

        # Train regular experts
        for name, factory in EXPERTS.items():
            print(f'Training expert: {name}')
            oof, te = oof_stack_proba(factory, X_train, yt_tr, X_test)
            expert_oof_list.append(oof)
            expert_test_list.append(te)
            expert_names.append(name)

        # Train special experts
        for expert_name in SPECIAL_EXPERTS:
            print(f'Training expert: {expert_name}')
            try:
                oof, te = oof_stack_special_expert(expert_name, X_train, yt_tr, X_test)
                expert_oof_list.append(oof)
                expert_test_list.append(te)
                expert_names.append(expert_name)
            except Exception as e:
                print(f'Failed to train {expert_name}: {e}')

        print(f'Trained {len(expert_names)} experts: {expert_names}')

        # Stack expert probabilities as meta features
        X_meta_tr = np.hstack(expert_oof_list)
        X_meta_te = np.hstack(expert_test_list)

        # Train meta-learner
        meta = META(n_classes=len(np.unique(yt_tr)))
        meta.fit(X_meta_tr, yt_tr)

        # Generate final predictions
        train_proba = meta.predict_proba(X_meta_tr)
        test_proba = meta.predict_proba(X_meta_te)
        train_pred = train_proba.argmax(axis=1)
        test_pred = test_proba.argmax(axis=1)

        # Store for multi-task evaluation
        all_train_probas.append(train_proba)
        all_test_probas.append(test_proba)

        # Create task-specific directory and evaluate
        task_dir = out_root / f'task_{t+1}'
        ensure_dir(task_dir)

        # Generate individual task plots with 95% CI
        plot_multiclass_roc_train_test_ci(
            yt_tr, train_proba, yt_te, test_proba,
            title=f'{tasks[t]} ROC (Train/Test with 95% CI)',
            out_path=task_dir / 'roc_train_test_ci'
        )

        # Compute metrics for summary
        from utils_metrics import compute_multiclass_metrics
        train_metrics = compute_multiclass_metrics(yt_tr, train_pred, train_proba)
        test_metrics = compute_multiclass_metrics(yt_te, test_pred, test_proba)

        # Add to summary
        train_row = {'model': 'hetero_experts', 'task': tasks[t], 'split': 'train'}
        train_row.update(train_metrics)
        test_row = {'model': 'hetero_experts', 'task': tasks[t], 'split': 'test'}
        test_row.update(test_metrics)
        summary_rows.extend([train_row, test_row])

    # Multi-task evaluation using standard format
    try:
        # Prepare arrays for multi-task evaluation
        y_train_logits = np.stack(all_train_probas, axis=1)  # (N, T, C)
        y_test_logits = np.stack(all_test_probas, axis=1)    # (N, T, C)
        y_train_pred = y_train_logits.argmax(axis=-1)       # (N, T)
        y_test_pred = y_test_logits.argmax(axis=-1)         # (N, T)

        # Generate standard evaluation outputs
        evaluate_multitask(y_train, y_train_pred, y_train_logits, tasks, out_root, 'train')
        evaluate_multitask(y_test, y_test_pred, y_test_logits, tasks, out_root, 'test')

        # Generate baseline-style outputs (ROC + confusion grid)
        emit_baseline_style_multitask(
            y_train, y_train_logits,
            y_test, y_test_logits,
            tasks, out_root
        )

        print(f'Multi-task evaluation saved to: {out_root}')

    except Exception as e:
        print(f'Multi-task evaluation failed: {e}')

    # Save summary results
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_root / 'metrics_summary.csv', index=False)

    # Legacy format for compatibility
    test_only_rows = [row for row in summary_rows if row['split'] == 'test']
    legacy_df = pd.DataFrame(test_only_rows)
    legacy_df = legacy_df.drop('split', axis=1)
    legacy_df.to_csv(out_root / 'metrics_test_summary.csv', index=False)

    print(f'\nResults saved to: {out_root}')
    print(f'Summary metrics: {out_root / "metrics_summary.csv"}')
    print(f'Legacy test metrics: {out_root / "metrics_test_summary.csv"}')

    # Print summary statistics
    print('\n=== HETERO EXPERTS SUMMARY ===')
    for split in ['train', 'test']:
        split_rows = [row for row in summary_rows if row['split'] == split]
        if split_rows:
            split_df = pd.DataFrame(split_rows)
            avg_acc = split_df['accuracy'].mean()
            avg_f1 = split_df['f1_macro'].mean()
            avg_auc = split_df['auc_macro'].mean()
            print(f'{split.upper()}: Avg Accuracy={avg_acc:.3f}, Avg F1={avg_f1:.3f}, Avg AUC={avg_auc:.3f}')

if __name__ == '__main__':
    main()