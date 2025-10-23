#!/usr/bin/env python
# coding: utf-8
# Standalone Heterogeneous Experts + Stacking meta-learner
# This version includes fallback data loading and doesn't require imblearn, torch etc.

from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for server environments
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Optional imports
try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    # Try original utils first
    from utils_data import load_dataset
    from utils_metrics import ensure_dir, evaluate_multitask, emit_baseline_style_multitask
    HAS_UTILS = True
except ImportError:
    HAS_UTILS = False


def ensure_dir(path: Path):
    """Create directory if not exists."""
    path.mkdir(parents=True, exist_ok=True)


def bootstrap_auc_ci(y_true, y_score, n_bootstraps=1000, alpha=0.95, seed=42):
    """Compute 95% confidence interval for AUC using bootstrap."""
    rng = np.random.RandomState(seed)
    scores = []
    n = len(y_true)

    for _ in range(n_bootstraps):
        indices = rng.randint(0, n, n)
        if len(np.unique(y_true[indices])) < 2:
            continue
        try:
            score = roc_auc_score(y_true[indices], y_score[indices])
            scores.append(score)
        except:
            continue

    if not scores:
        return np.nan, np.nan

    scores = np.array(scores)
    lower = np.percentile(scores, (1 - alpha) / 2 * 100)
    upper = np.percentile(scores, (1 + alpha) / 2 * 100)
    return lower, upper


def plot_multiclass_roc_with_ci(y_true_train, y_proba_train, y_true_test, y_proba_test,
                                title, out_path, task_name):
    """Plot ROC curves with 95% CI for multiclass problems."""
    # Get classes
    classes = np.unique(np.concatenate([y_true_train, y_true_test]))
    n_classes = len(classes)

    # Binarize labels
    y_train_bin = label_binarize(y_true_train, classes=classes)
    y_test_bin = label_binarize(y_true_test, classes=classes)

    # Handle binary case
    if n_classes == 2:
        y_train_bin = np.hstack([1 - y_train_bin, y_train_bin])
        y_test_bin = np.hstack([1 - y_test_bin, y_test_bin])

    fig, ax = plt.subplots(figsize=(10, 8))

    # Colors for different classes
    colors = ['#B0C4DE', '#F0E68C', '#E6A8D7', '#B0E0E6', '#D8BFD8', '#FFDAB9']

    # Plot ROC for each class
    for i in range(n_classes):
        color = colors[i % len(colors)]

        # Train ROC
        fpr_train, tpr_train, _ = roc_curve(y_train_bin[:, i], y_proba_train[:, i])
        auc_train = auc(fpr_train, tpr_train)
        ci_low_train, ci_high_train = bootstrap_auc_ci(y_train_bin[:, i], y_proba_train[:, i])

        # Test ROC
        fpr_test, tpr_test, _ = roc_curve(y_test_bin[:, i], y_proba_test[:, i])
        auc_test = auc(fpr_test, tpr_test)
        ci_low_test, ci_high_test = bootstrap_auc_ci(y_test_bin[:, i], y_proba_test[:, i])

        # Plot curves
        ax.plot(fpr_train, tpr_train, color=color, lw=2,
                label=f'Train Class {classes[i]} (AUC={auc_train:.2f}, 95% CI [{ci_low_train:.2f}, {ci_high_train:.2f}])')
        ax.plot(fpr_test, tpr_test, color=color, lw=2, linestyle='--',
                label=f'Test Class {classes[i]} (AUC={auc_test:.2f}, 95% CI [{ci_low_test:.2f}, {ci_high_test:.2f}])')

    # Micro-average ROC
    if n_classes > 2:
        fpr_train_micro, tpr_train_micro, _ = roc_curve(y_train_bin.ravel(), y_proba_train.ravel())
        auc_train_micro = auc(fpr_train_micro, tpr_train_micro)
        ci_low_train_micro, ci_high_train_micro = bootstrap_auc_ci(y_train_bin.ravel(), y_proba_train.ravel())

        fpr_test_micro, tpr_test_micro, _ = roc_curve(y_test_bin.ravel(), y_proba_test.ravel())
        auc_test_micro = auc(fpr_test_micro, tpr_test_micro)
        ci_low_test_micro, ci_high_test_micro = bootstrap_auc_ci(y_test_bin.ravel(), y_proba_test.ravel())

        ax.plot(fpr_train_micro, tpr_train_micro, color='#696969', lw=2,
                label=f'Micro-average Train (AUC={auc_train_micro:.2f}, 95% CI [{ci_low_train_micro:.2f}, {ci_high_train_micro:.2f}])')
        ax.plot(fpr_test_micro, tpr_test_micro, color='#696969', lw=2, linestyle='--',
                label=f'Micro-average Test (AUC={auc_test_micro:.2f}, 95% CI [{ci_low_test_micro:.2f}, {ci_high_test_micro:.2f}])')

    # Reference line
    ax.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC Curve - {title}')
    ax.legend(loc="lower right", fontsize='small')

    plt.tight_layout()

    # Save in multiple formats
    try:
        fig.savefig(f'{out_path}_{task_name}_roc.svg', format='svg', dpi=300, bbox_inches='tight')
        fig.savefig(f'{out_path}_{task_name}_roc.pdf', format='pdf', dpi=300, bbox_inches='tight')
        print(f"ROC curves saved: {out_path}_{task_name}_roc.svg/pdf")
    except Exception as e:
        print(f"Failed to save ROC curves: {e}")

    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, title, out_path, task_name):
    """Plot and save confusion matrix using standard ConfusionMatrixDisplay with Reds colormap."""
    from sklearn.metrics import ConfusionMatrixDisplay

    cm = confusion_matrix(y_true, y_pred)

    # Calculate proper vmax to avoid oversaturation
    vmax = int(cm.max()) if cm.size else 1
    vmax = max(vmax, 1)

    fig, ax = plt.subplots(figsize=(5, 4))

    # Use ConfusionMatrixDisplay with Reds colormap (matching deepforest style)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(
        cmap='Reds',               # Red gradient colormap (plt.cm.Reds)
        ax=ax,
        colorbar=True,
        include_values=True,
        values_format='d',
        im_kw={'vmin': 0, 'vmax': vmax},
        text_kw={'color': 'black', 'fontsize': 10},
    )

    ax.set_title(f'Confusion Matrix - {title}', fontsize=12, pad=15)
    ax.set_xlabel('Predicted Label', fontsize=10)
    ax.set_ylabel('True Label', fontsize=10)

    plt.tight_layout()

    try:
        fig.savefig(f'{out_path}_{task_name}_confusion.svg', format='svg', dpi=300, bbox_inches='tight')
        fig.savefig(f'{out_path}_{task_name}_confusion.pdf', format='pdf', dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved: {out_path}_{task_name}_confusion.svg/pdf")
    except Exception as e:
        print(f"Failed to save confusion matrix: {e}")

    plt.close(fig)


def load_fallback_dataset():
    """Fallback data loader that works without imblearn."""
    data_path = Path('..') / 'final_filtered_data新1.csv'

    if not data_path.exists():
        # Create dummy data for testing
        print("Data file not found, creating dummy data for testing...")
        np.random.seed(42)
        n_samples = 1000
        n_features = 25
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 3, (n_samples, 3))  # 3 tasks, 3 classes each
        tasks = ['dummy_task_1', 'dummy_task_2', 'dummy_task_3']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        return X_train, X_test, y_train, y_test, tasks

    # Load real data
    data = pd.read_csv(data_path)

    # Basic preprocessing without SMOTE
    categorical_features = data.columns[1:20].tolist()
    continuous_features = data.columns[20:28].tolist()
    target_columns = data.columns[-3:].tolist()

    # Process features
    X_categorical = data[categorical_features].values
    X_continuous = data[continuous_features].values
    y = data[target_columns].values

    # Scale continuous features
    scaler = StandardScaler()
    X_continuous = scaler.fit_transform(X_continuous)

    # Encode categorical features
    for i, col in enumerate(categorical_features):
        if data[col].dtype == 'object' or data[col].dtype == 'category':
            le = LabelEncoder()
            X_categorical[:, i] = le.fit_transform(X_categorical[:, i])

    X_categorical = X_categorical.astype(int)

    # Combine features
    X_combined = np.hstack((X_categorical, X_continuous))

    # Simple train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_combined, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test, target_columns


def compute_metrics(y_true, y_pred, y_proba):
    """Compute classification metrics."""
    metrics = {}

    # Basic metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)

    # Precision, recall, F1
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    metrics['precision_macro'] = p
    metrics['recall_macro'] = r
    metrics['f1_macro'] = f1

    # AUC (if multiclass)
    try:
        if len(np.unique(y_true)) > 2:
            metrics['auc_macro'] = roc_auc_score(y_true, y_proba, average='macro', multi_class='ovr')
        else:
            metrics['auc_macro'] = roc_auc_score(y_true, y_proba[:, 1])
    except:
        metrics['auc_macro'] = np.nan

    return metrics


# Define expert models
def get_experts():
    """Get available expert models."""
    experts = {
        'rf': lambda: RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=5, random_state=42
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
    if HAS_LGBM:
        experts['lgbm'] = lambda: LGBMClassifier(
            n_estimators=300, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, random_state=42, verbose=-1
        )

    if HAS_XGB:
        experts['xgb'] = lambda: XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            objective='multi:softprob', eval_metric='mlogloss',
            random_state=42, verbosity=0
        )

    return experts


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
        m.fit(X_tr, y_tr)
        oof[va_idx] = m.predict_proba(X_va)
        test_blend += m.predict_proba(X_test) / n_splits

    return oof, test_blend


def save_results_table(results, out_path):
    """Save results in a nice format."""
    df = pd.DataFrame(results)
    df.to_csv(out_path, index=False)

    # Print summary
    print(f"\nResults saved to: {out_path}")
    print("\n=== SUMMARY ===")
    for _, row in df.iterrows():
        task = row['task']
        acc = row.get('accuracy', 0)
        f1 = row.get('f1_macro', 0)
        auc = row.get('auc_macro', 0)
        print(f"{task}: Acc={acc:.3f}, F1={f1:.3f}, AUC={auc:.3f}")


def main():
    print("=== ENHANCED HETEROGENEOUS EXPERTS MODEL ===")
    print("Integrating all available models with comprehensive evaluation")

    # Load data
    if HAS_UTILS:
        try:
            print("Using standard data loader...")
            X_train, X_test, y_train, y_test, tasks = load_dataset(use_screened_features=True)
        except:
            print("Standard loader failed, using fallback...")
            X_train, X_test, y_train, y_test, tasks = load_fallback_dataset()
    else:
        print("Using fallback data loader...")
        X_train, X_test, y_train, y_test, tasks = load_fallback_dataset()

    print(f"Dataset: X_train={X_train.shape}, y_train={y_train.shape}")
    print(f"Tasks: {tasks}")

    # Create output directory
    out_root = Path('..') / 'results' / 'hetero_experts_enhanced'
    ensure_dir(out_root)

    # Get available experts
    experts = get_experts()
    print(f"Available experts: {list(experts.keys())}")

    # Results storage
    all_results = []
    task_probas = []

    n_tasks = y_train.shape[1]

    for t in range(n_tasks):
        print(f"\n=== Task {t+1}: {tasks[t]} ===")
        yt_tr = y_train[:, t]
        yt_te = y_test[:, t]

        expert_oof_list = []
        expert_test_list = []
        expert_names = []

        # Train each expert
        for name, factory in experts.items():
            try:
                print(f'Training expert: {name}')
                oof, te = oof_stack_proba(factory, X_train, yt_tr, X_test)
                expert_oof_list.append(oof)
                expert_test_list.append(te)
                expert_names.append(name)
            except Exception as e:
                print(f'Failed to train expert {name}: {e}')

        print(f'Successfully trained {len(expert_names)} experts: {expert_names}')

        # Stack expert probabilities
        X_meta_tr = np.hstack(expert_oof_list)
        X_meta_te = np.hstack(expert_test_list)

        # Train meta-learner
        meta = LogisticRegression(max_iter=300, random_state=42)
        meta.fit(X_meta_tr, yt_tr)

        # Generate predictions
        train_proba = meta.predict_proba(X_meta_tr)
        test_proba = meta.predict_proba(X_meta_te)
        train_pred = train_proba.argmax(axis=1)
        test_pred = test_proba.argmax(axis=1)

        # Create task-specific directory
        task_dir = out_root / f'task_{t+1}'
        ensure_dir(task_dir)

        # Generate ROC curves with 95% CI
        plot_multiclass_roc_with_ci(
            yt_tr, train_proba, yt_te, test_proba,
            f'{tasks[t]} - Heterogeneous Experts',
            str(task_dir / 'hetero_experts'), tasks[t].replace(' ', '_')
        )

        # Generate confusion matrices
        plot_confusion_matrix(
            yt_tr, train_pred, f'{tasks[t]} Train - Heterogeneous Experts',
            str(task_dir / 'hetero_experts'), f'{tasks[t].replace(" ", "_")}_train'
        )
        plot_confusion_matrix(
            yt_te, test_pred, f'{tasks[t]} Test - Heterogeneous Experts',
            str(task_dir / 'hetero_experts'), f'{tasks[t].replace(" ", "_")}_test'
        )

        # Store probabilities for multi-task evaluation
        task_probas.append((train_proba, test_proba))

        # Compute metrics
        train_metrics = compute_metrics(yt_tr, train_pred, train_proba)
        test_metrics = compute_metrics(yt_te, test_pred, test_proba)

        # Save individual task results
        train_row = {'model': 'hetero_experts', 'task': tasks[t], 'split': 'train'}
        train_row.update(train_metrics)

        test_row = {'model': 'hetero_experts', 'task': tasks[t], 'split': 'test'}
        test_row.update(test_metrics)

        all_results.extend([train_row, test_row])

        # Print task results
        print(f"Task {t+1} Results:")
        print(f"  Train: Acc={train_metrics['accuracy']:.3f}, F1={train_metrics['f1_macro']:.3f}")
        print(f"  Test:  Acc={test_metrics['accuracy']:.3f}, F1={test_metrics['f1_macro']:.3f}")

    # Save comprehensive results
    save_results_table(all_results, out_root / 'comprehensive_results.csv')

    # Save test-only results for compatibility
    test_results = [r for r in all_results if r['split'] == 'test']
    test_df = pd.DataFrame(test_results)
    if 'split' in test_df.columns:
        test_df = test_df.drop('split', axis=1)
    test_df.to_csv(out_root / 'metrics_test_summary.csv', index=False)

    # Create final summary
    train_rows = [r for r in all_results if r['split'] == 'train']
    test_rows = [r for r in all_results if r['split'] == 'test']

    if train_rows and test_rows:
        train_df = pd.DataFrame(train_rows)
        test_df_full = pd.DataFrame(test_rows)

        print(f"\n=== OVERALL SUMMARY ===")
        print(f"Train Performance:")
        print(f"  Avg Accuracy: {train_df['accuracy'].mean():.3f}")
        print(f"  Avg F1: {train_df['f1_macro'].mean():.3f}")
        print(f"  Avg AUC: {train_df['auc_macro'].mean():.3f}")

        print(f"Test Performance:")
        print(f"  Avg Accuracy: {test_df_full['accuracy'].mean():.3f}")
        print(f"  Avg F1: {test_df_full['f1_macro'].mean():.3f}")
        print(f"  Avg AUC: {test_df_full['auc_macro'].mean():.3f}")

    print(f"\n✅ Enhanced heterogeneous experts training completed!")
    print(f"📊 Results saved to: {out_root}")
    print(f"📈 Main results: {out_root / 'comprehensive_results.csv'}")
    print(f"📋 Test summary: {out_root / 'metrics_test_summary.csv'}")


if __name__ == '__main__':
    main()