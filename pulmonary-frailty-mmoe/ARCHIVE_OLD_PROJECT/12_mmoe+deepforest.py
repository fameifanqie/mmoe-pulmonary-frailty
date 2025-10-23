#!/usr/bin/env python
# coding: utf-8

import os
os.environ['OMP_NUM_THREADS'] = '1'

# Handle NumPy compatibility issues
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import argparse
import json
import random
from pathlib import Path

# Try to import our custom deepforest implementation
try:
    from cascade_forest import CascadeForestClassifier  # 使用我们的DeepForest实现
    DEEPFOREST_AVAILABLE = True
    print("✅ Using custom CascadeForestClassifier implementation")
except ImportError as e:
    print(f"Warning: Could not import CascadeForestClassifier: {e}")
    print("Falling back to sklearn.ensemble.RandomForestClassifier")
    from sklearn.ensemble import RandomForestClassifier as CascadeForestClassifier
    DEEPFOREST_AVAILABLE = False

from imblearn.over_sampling import SMOTE
from collections import Counter
import optuna
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Handle matplotlib import with compatibility
try:
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import matplotlib: {e}")
    MATPLOTLIB_AVAILABLE = False

from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from itertools import cycle

# 检查GPU是否可用
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -------------------------------
# CLI args and checkpoint/resume
# -------------------------------
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--resume', action='store_true', help='Resume training from checkpoints')
parser.add_argument('--checkpoint_dir', type=str, default='../checkpoints/mmoe_deepforest', help='Directory to store checkpoints and study DB')
parser.add_argument('--save_every', type=int, default=1, help='Save checkpoint every N epochs')
parser.add_argument('--total_trials', type=int, default=50, help='Total desired Optuna trials (respects existing study)')
args, _ = parser.parse_known_args()

CHECKPOINT_DIR = Path(args.checkpoint_dir)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

def _save_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f)

def _load_json(path: Path) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

# 定义MMoE模型
class MMoE(nn.Module):
    def __init__(self, num_tasks, num_classes_per_task, input_dim, num_experts, expert_hidden_units):
        super(MMoE, self).__init__()
        self.num_tasks = num_tasks
        self.num_classes_per_task = num_classes_per_task
        self.num_experts = num_experts

        # 定义专家层，增加专家层的深度
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, expert_hidden_units),
                nn.ReLU(),
                nn.Dropout(0.5),  # 稍微降低Dropout比例
                nn.Linear(expert_hidden_units, expert_hidden_units),  # 增加一层
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(expert_hidden_units, input_dim)
            ) for _ in range(self.num_experts)
        ])

        # 定义门控层
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, self.num_experts),
                nn.Softmax(dim=1)
            ) for _ in range(num_tasks)
        ])

        # 任务特定层，增加隐藏层和深度
        self.task_layers = nn.ModuleList([nn.Sequential(
            nn.Linear(input_dim, expert_hidden_units),
            nn.ReLU(),
            nn.Linear(expert_hidden_units, expert_hidden_units // 2),  # 新增隐藏层
            nn.ReLU(),
        ) for _ in range(num_tasks)])

        # 输出层
        self.output_layers = nn.ModuleList([nn.Linear(expert_hidden_units // 2, num_classes_per_task[i]) for i in range(num_tasks)])

    def forward(self, X):
        expert_outputs = torch.stack([expert(X) for expert in self.experts], dim=1)  # (batch_size, num_experts, input_dim)
        task_outputs = []
        for i in range(self.num_tasks):
            gate_values = self.gates[i](X)  # (batch_size, num_experts)
            gated_output = torch.einsum('bn,bnd->bd', gate_values, expert_outputs)  # (batch_size, input_dim)
            task_output = self.task_layers[i](gated_output)
            task_output = self.output_layers[i](task_output)
            task_outputs.append(task_output)
        return torch.stack(task_outputs, dim=1)  # (batch_size, num_tasks, num_classes_per_task[i])

# 加载数据
data = pd.read_csv('../final_filtered_data新1.csv')

# 提取ID列
ids = data.iloc[:, 0].values  # 第一列是ID列

# 数据预处理
categorical_features = data.columns[1:20].tolist()  # 第2到20列是分类特征
continuous_features = data.columns[20:28].tolist()  # 第21到28列是连续特征
target_columns = data.columns[-3:].tolist()  # 最后三列是目标变量

# 提取特征和标签
X_categorical = data[categorical_features].values
X_continuous = data[continuous_features].values
y = data[target_columns].values  # y的形状为(num_samples, num_tasks)

# 标准化连续特征
scaler = StandardScaler()
X_continuous = scaler.fit_transform(X_continuous)

# 编码分类特征
for i, col in enumerate(categorical_features):
    if data[col].dtype == 'object' or data[col].dtype == 'category':
        le = LabelEncoder()
        X_categorical[:, i] = le.fit_transform(X_categorical[:, i])

X_categorical = X_categorical.astype(int)

# 合并分类和连续特征
X_combined = np.hstack((X_categorical, X_continuous))

# 使用 SMOTE 进行过采样
def oversample_task(X, y_task):
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X, y_task)
    return X_resampled, y_resampled

# 对所有任务进行过采样并获取最大样本数
X_resampled_list = []
y_resampled_list = []
max_samples = 0

for i in range(y.shape[1]):
    X_res, y_res = oversample_task(X_combined, y[:, i])
    X_resampled_list.append(X_res)
    y_resampled_list.append(y_res)
    if X_res.shape[0] > max_samples:
        max_samples = X_res.shape[0]

# 对每个任务的过采样结果进行填充，使其具有相同的样本数
for i in range(len(X_resampled_list)):
    X_res = X_resampled_list[i]
    y_res = y_resampled_list[i]
    if X_res.shape[0] < max_samples:
        additional_samples = max_samples - X_res.shape[0]
        indices = np.random.choice(X_res.shape[0], size=additional_samples, replace=True)
        X_additional = X_res[indices]
        y_additional = y_res[indices]
        X_resampled_list[i] = np.vstack((X_res, X_additional))
        y_resampled_list[i] = np.hstack((y_res, y_additional))

assert all(X_resampled.shape[0] == max_samples for X_resampled in X_resampled_list)

X_resampled = X_resampled_list[0]
y_resampled = np.column_stack(y_resampled_list)

# 定义目标函数供 OPTUNA 优化
def objective(trial):
    # 要调整的超参数
    num_experts = trial.suggest_int('num_experts', 4, 8)
    expert_hidden_units = trial.suggest_int('expert_hidden_units', 64, 256)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)

    # DeepForest的超参数
    n_estimators = trial.suggest_int('n_estimators', 50, 200)
    max_layers = trial.suggest_int('max_layers', 4, 8)

    # KFold 交叉验证
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    cv_results = []

    for fold, (train_idx, test_idx) in enumerate(kf.split(X_resampled)):
        print(f'Fold {fold + 1}/10')

        X_train_np, X_test_np = X_resampled[train_idx], X_resampled[test_idx]
        y_train_np, y_test_np = y_resampled[train_idx], y_resampled[test_idx]

        # 对每个任务训练 DeepForest/RandomForest 并进行特征转换
        X_train_transformed_list = []
        X_test_transformed_list = []
        for i in range(y_train_np.shape[1]):
            if DEEPFOREST_AVAILABLE:
                df_model = CascadeForestClassifier(
                    n_estimators=n_estimators,
                    max_layers=max_layers,
                    random_state=42,
                    verbose=0
                )
            else:
                # Fallback to RandomForest with similar parameters
                df_model = CascadeForestClassifier(
                    n_estimators=n_estimators,
                    random_state=42
                )
            df_model.fit(X_train_np, y_train_np[:, i])
            # 使用 predict_proba 方法获取概率作为新特征
            X_train_proba = df_model.predict_proba(X_train_np)
            X_test_proba = df_model.predict_proba(X_test_np)
            # 如果是二分类，predict_proba 返回一个二维数组，需要取第二列
            if X_train_proba.ndim == 2 and X_train_proba.shape[1] == 2:
                X_train_proba = X_train_proba[:, 1].reshape(-1, 1)
                X_test_proba = X_test_proba[:, 1].reshape(-1, 1)
            X_train_transformed_list.append(X_train_proba)
            X_test_transformed_list.append(X_test_proba)

        # 将所有任务的特征拼接起来
        X_train_transformed = np.hstack([X_train_np] + X_train_transformed_list)
        X_test_transformed = np.hstack([X_test_np] + X_test_transformed_list)
        input_dim = X_train_transformed.shape[1]

        # 转换为PyTorch tensors
        X_train = torch.tensor(X_train_transformed, dtype=torch.float32).to(device)
        X_test = torch.tensor(X_test_transformed, dtype=torch.float32).to(device)
        y_train = torch.tensor(y_train_np, dtype=torch.long).to(device)
        y_test = torch.tensor(y_test_np, dtype=torch.long).to(device)

        # 定义模型
        num_classes_per_task = [len(np.unique(y_resampled[:, i])) for i in range(y_resampled.shape[1])]
        model = MMoE(
            num_tasks=len(target_columns),
            num_classes_per_task=num_classes_per_task,
            input_dim=input_dim,
            num_experts=num_experts,
            expert_hidden_units=expert_hidden_units
        ).to(device)

        # 定义优化器和学习率调度器
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

        # 定义任务权重
        task_weights = [1.0, 1.5, 1.5]  # 对第二和第三个任务增加权重

        # 训练循环
        epochs = 50  # 为了节省时间，超参数优化时使用较少的轮数
        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            outputs = model(X_train)
            loss = 0
            for i in range(len(target_columns)):
                criterion = nn.CrossEntropyLoss()
                task_loss = criterion(outputs[:, i, :], y_train[:, i])
                loss += task_weights[i] * task_loss
            loss.backward()
            optimizer.step()
            # Step LR on validation loss (not training loss)
            with torch.no_grad():
                val_outputs = model(X_test)
                val_loss = 0
                for i in range(len(target_columns)):
                    criterion = nn.CrossEntropyLoss()
                    task_loss = criterion(val_outputs[:, i, :], y_test[:, i])
                    val_loss += task_weights[i] * task_loss
            scheduler.step(val_loss.item())

        # 验证集损失
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_test)
            val_loss = 0
            for i in range(len(target_columns)):
                criterion = nn.CrossEntropyLoss()
                task_loss = criterion(val_outputs[:, i, :], y_test[:, i])
                val_loss += task_weights[i] * task_loss.item()

        cv_results.append(val_loss)

    # 返回平均验证损失
    avg_val_loss = np.mean(cv_results)
    return avg_val_loss

# 运行 OPTUNA 进行超参数优化（带断点续跑）
optuna_db = CHECKPOINT_DIR / 'optuna_study.db'
storage_url = f"sqlite:///{optuna_db.resolve()}"
try:
    study = optuna.create_study(
        storage=storage_url,
        study_name='mmoe_deepforest',
        direction='minimize',
        load_if_exists=True,
    )
except Exception as e:
    print(f"Optuna storage init failed ({e}), falling back to in-memory study")
    study = optuna.create_study(direction='minimize')

desired_trials = int(args.total_trials)
try:
    completed = len([t for t in study.get_trials(deepcopy=False) if t.state.name in ('COMPLETE','PRUNED')])
    remaining = max(0, desired_trials - completed)
except Exception:
    remaining = desired_trials

if remaining > 0:
    print(f"Running Optuna optimization for {remaining} trials (total target {desired_trials}).")
    study.optimize(objective, n_trials=remaining)
else:
    print(f"Optuna already has {desired_trials} trials; skipping optimize().")

# 获取最佳超参数
best_trial = study.best_trial
print('Best trial: score {}, params {}'.format(best_trial.value, best_trial.params))

# 使用最佳超参数训练最终模型
best_num_experts = best_trial.params['num_experts']
best_expert_hidden_units = best_trial.params['expert_hidden_units']
best_lr = best_trial.params['lr']
best_n_estimators = best_trial.params['n_estimators']
best_max_layers = best_trial.params['max_layers']

# KFold 交叉验证
kf = KFold(n_splits=10, shuffle=True, random_state=42)

# Resume state for final KFold training
state_path = CHECKPOINT_DIR / 'final_kfold_state.json'
if args.resume and state_path.exists():
    try:
        state = _load_json(state_path)
        start_fold = int(state.get('next_fold', 1))
        final_results = list(state.get('final_results', []))
        print(f"Resuming final training from fold {start_fold}.")
    except Exception as e:
        print(f"Failed to load resume state: {e}. Starting from fold 1.")
        start_fold = 1
        final_results = []
else:
    start_fold = 1
    final_results = []

fold = 1
for fold_idx, (train_index, val_index) in enumerate(kf.split(X_resampled), start=1):
    if fold_idx < start_fold:
        fold = fold_idx + 1
        continue
    fold = fold_idx
    print(f"Starting Fold {fold}/10")
    X_train_np, X_val_np = X_resampled[train_index], X_resampled[val_index]
    y_train_np, y_val_np = y_resampled[train_index], y_resampled[val_index]

    # 对每个任务训练 DeepForest 并进行特征转换
    X_train_transformed_list = []
    X_val_transformed_list = []
    for i in range(y_train_np.shape[1]):
        df_model = CascadeForestClassifier(
            n_estimators=best_n_estimators,
            max_layers=best_max_layers,
            random_state=42,
            verbose=0
        )
        df_model.fit(X_train_np, y_train_np[:, i])
        X_train_proba = df_model.predict_proba(X_train_np)
        X_val_proba = df_model.predict_proba(X_val_np)
        if X_train_proba.ndim == 2 and X_train_proba.shape[1] == 2:
            X_train_proba = X_train_proba[:, 1].reshape(-1, 1)
            X_val_proba = X_val_proba[:, 1].reshape(-1, 1)
        X_train_transformed_list.append(X_train_proba)
        X_val_transformed_list.append(X_val_proba)

    # 将所有任务的特征拼接起来
    X_train_transformed = np.hstack([X_train_np] + X_train_transformed_list)
    X_val_transformed = np.hstack([X_val_np] + X_val_transformed_list)
    input_dim = X_train_transformed.shape[1]

    # Save transformed features for resume
    fold_dir = CHECKPOINT_DIR / f'fold_{fold}'
    fold_dir.mkdir(parents=True, exist_ok=True)
    np.save(fold_dir / 'X_train_transformed.npy', X_train_transformed)
    np.save(fold_dir / 'X_val_transformed.npy', X_val_transformed)
    np.savez(fold_dir / 'indices.npz', train_index=train_index, val_index=val_index)

    # 转换为PyTorch tensors
    X_train = torch.tensor(X_train_transformed, dtype=torch.float32).to(device)
    X_val = torch.tensor(X_val_transformed, dtype=torch.float32).to(device)
    y_train = torch.tensor(y_train_np, dtype=torch.long).to(device)
    y_val = torch.tensor(y_val_np, dtype=torch.long).to(device)

    num_classes_per_task = [len(np.unique(y_resampled[:, i])) for i in range(y_resampled.shape[1])]
    model = MMoE(
        num_tasks=len(target_columns),
        num_classes_per_task=num_classes_per_task,
        input_dim=input_dim,
        num_experts=best_num_experts,
        expert_hidden_units=best_expert_hidden_units
    ).to(device)

    # 定义优化器和学习率调度器
    optimizer = optim.Adam(model.parameters(), lr=best_lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # 定义任务权重
    # Use plain Python floats for weights to avoid creating CUDA tensors that leak into
    # validation metrics aggregation (which later gets passed to NumPy).
    # Keeping these as floats ensures val losses are plain floats, so np.mean works.
    task_weights = [1.0, 1.5, 1.5]

    # 训练循环（支持断点续训）
    epochs = 200
    ckpt_path = fold_dir / 'checkpoint.pt'
    start_epoch = 0
    if args.resume and ckpt_path.exists():
        try:
            ckpt = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(ckpt['model_state'])
            optimizer.load_state_dict(ckpt['optimizer_state'])
            scheduler.load_state_dict(ckpt['scheduler_state'])
            start_epoch = int(ckpt.get('epoch', 0))
            print(f"Resumed fold {fold} from epoch {start_epoch}.")
        except Exception as e:
            print(f"Failed to load checkpoint for fold {fold}: {e}. Starting from epoch 0.")
            start_epoch = 0

    for epoch in range(start_epoch, epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = 0
        for i in range(len(target_columns)):
            criterion = nn.CrossEntropyLoss()
            task_loss = criterion(outputs[:, i, :], y_train[:, i])
            loss += task_weights[i] * task_loss
        loss.backward()
        optimizer.step()
        # Step LR on validation loss (not training loss)
        with torch.no_grad():
            val_outputs = model(X_val)
            val_loss = 0
            for i in range(len(target_columns)):
                criterion = nn.CrossEntropyLoss()
                task_loss = criterion(val_outputs[:, i, :], y_val[:, i])
                val_loss += task_weights[i] * task_loss
        scheduler.step(val_loss.item())

        # Save checkpoint periodically
        if (epoch + 1) % max(1, args.save_every) == 0 or epoch + 1 == epochs:
            payload = {
                'epoch': epoch + 1,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'fold': fold,
                'input_dim': input_dim,
                'num_classes_per_task': num_classes_per_task,
                'task_weights': task_weights,
            }
            try:
                torch.save(payload, ckpt_path)
            except Exception as e:
                print(f"Warning: failed to save checkpoint for fold {fold} at epoch {epoch+1}: {e}")

    # 验证集损失
    model.eval()
    with torch.no_grad():
        y_pred_val = model(X_val)
        val_loss = 0
        for i in range(len(target_columns)):
            criterion = nn.CrossEntropyLoss()
            task_loss = criterion(y_pred_val[:, i, :], y_val[:, i])
            # task_weights is a float list, task_loss.item() is a float → val_loss stays float
            val_loss += task_weights[i] * task_loss.item()

        # Ensure we append a float (not a Tensor) for safe downstream NumPy ops
        final_results.append(float(val_loss))
    print(f"Fold {fold} completed with validation loss: {val_loss:.4f}")

    # Update global state for resume
    try:
        _save_json(state_path, {
            'next_fold': fold + 1,
            'final_results': final_results,
        })
    except Exception as e:
        print(f"Warning: failed to update KFold state after fold {fold}: {e}")

    y_test = y_val
    y_pred_test = y_pred_val
    fold += 1

print("Cross-validation results:")
for i, loss in enumerate(final_results):
    print(f"Fold {i + 1}: Loss = {loss:.4f}")

print(f"Average validation loss: {np.mean(final_results):.4f}")

# Mark final state as completed
try:
    _save_json(state_path, {
        'next_fold': 11,
        'final_results': final_results,
    })
except Exception as e:
    print(f"Warning: failed to write final KFold state: {e}")

# Ensure evaluation context when resuming after completion
if ('model' not in locals()) or ('X_train' not in locals()) or ('y_val' not in locals()):
    try:
        fold_dirs = [p for p in CHECKPOINT_DIR.glob('fold_*') if (p / 'checkpoint.pt').exists()]
        if fold_dirs:
            last_done = max(int(p.name.split('_')[1]) for p in fold_dirs)
            fold_dir = CHECKPOINT_DIR / f'fold_{last_done}'
            ckpt = torch.load(fold_dir / 'checkpoint.pt', map_location=device)
            input_dim = ckpt['input_dim']
            num_classes_per_task = ckpt.get('num_classes_per_task', [len(np.unique(y_resampled[:, i])) for i in range(y_resampled.shape[1])])
            model = MMoE(
                num_tasks=len(target_columns),
                num_classes_per_task=num_classes_per_task,
                input_dim=input_dim,
                num_experts=best_num_experts,
                expert_hidden_units=best_expert_hidden_units
            ).to(device)
            model.load_state_dict(ckpt['model_state'])

            X_train_transformed = np.load(fold_dir / 'X_train_transformed.npy')
            X_val_transformed = np.load(fold_dir / 'X_val_transformed.npy')
            idxs = np.load(fold_dir / 'indices.npz')
            train_index = idxs['train_index']
            val_index = idxs['val_index']
            X_train = torch.tensor(X_train_transformed, dtype=torch.float32).to(device)
            X_val = torch.tensor(X_val_transformed, dtype=torch.float32).to(device)
            y_train_np = y_resampled[train_index]
            y_val_np = y_resampled[val_index]
            y_train = torch.tensor(y_train_np, dtype=torch.long).to(device)
            y_val = torch.tensor(y_val_np, dtype=torch.long).to(device)
            with torch.no_grad():
                y_pred_val = model(X_val)
                y_pred_train = model(X_train)
            y_test = y_val
            y_pred_test = y_pred_val
            print(f"Loaded last fold ({last_done}) context for evaluation.")
        else:
            print("No fold checkpoints found; skipping evaluation context restore.")
    except Exception as e:
        print(f"Resume-eval context load failed: {e}")

# 定义辅助函数
def print_classification_metrics(y_true, y_pred, set_name):
    y_pred = torch.argmax(y_pred, dim=-1).cpu().numpy()
    y_true = y_true.cpu().numpy()
    for i in range(y_true.shape[1]):
        print(f'{set_name} Classification Report for {target_columns[i]}:')
        unique_classes = np.unique(y_true[:, i])
        target_names = [f'Class {cls}' for cls in unique_classes]
        print(classification_report(y_true[:, i], y_pred[:, i], target_names=target_names))

def plot_confusion_matrices(y_true, y_pred, title, output_filename):
    if not MATPLOTLIB_AVAILABLE:
        print(f"Matplotlib not available, skipping confusion matrix plot for {title}")
        return

    y_pred = torch.argmax(y_pred, dim=-1).cpu().numpy()
    y_true = y_true.cpu().numpy()
    confusion_cmap = plt.cm.Reds
    plt.figure(figsize=(15, 10))

    for i in range(y_true.shape[1]):
        cm = confusion_matrix(y_true[:, i], y_pred[:, i])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        plt.subplot(2, 3, i + 1)
        disp.plot(cmap=confusion_cmap, ax=plt.gca(), colorbar=False)
        plt.title(f'{title} - {target_columns[i]}')
        plt.xlabel('Predicted')
        plt.ylabel('True')

    plt.tight_layout()
    # 尝试保存图表，如果失败则跳过
    try:
        import os
        save_dir = os.path.abspath('../deepforest')
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f'{output_filename}.svg')
        plt.savefig(save_path, format='svg')
        print(f"Confusion matrix saved to: {save_path}")
    except Exception as e:
        print(f"Failed to save confusion matrix: {e}")
    try:
        plt.show()
    except:
        plt.close()  # Close figure if show() fails

def bootstrap_auc(y_true, y_pred, n_bootstraps=1000, alpha=0.95):
    bootstrapped_scores = []
    rng = np.random.RandomState(seed=42)

    for _ in range(n_bootstraps):
        # 生成一个与原始数据相同大小的bootstrap样本
        indices = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[indices])) < 2:
            # 需要至少包含一个正样本和一个负样本
            continue

        score = roc_auc_score(y_true[indices], y_pred[indices])
        bootstrapped_scores.append(score)

    sorted_scores = np.array(bootstrapped_scores)
    sorted_scores.sort()

    # 计算置信区间
    lower = np.percentile(sorted_scores, (1 - alpha) / 2 * 100)
    upper = np.percentile(sorted_scores, (1 + alpha) / 2 * 100)

    return lower, upper

# 绘制多分类任务的ROC曲线，并计算AUC的95%置信区间
def plot_multiclass_roc_with_ci(y_true_train, y_pred_train, y_true_test, y_pred_test, title, target_column_index, output_filename):
    if not MATPLOTLIB_AVAILABLE:
        print(f"Matplotlib not available, skipping ROC plot for {title}")
        return

    # 定义Morandi色系
    morandi_colors = ['#B0C4DE', '#F0E68C', '#E6A8D7', '#B0E0E6', '#D8BFD8', '#FFDAB9']

    # Binarize labels
    y_true_train_bin = label_binarize(y_true_train[:, target_column_index], classes=np.unique(y_true_train[:, target_column_index]))
    y_true_test_bin = label_binarize(y_true_test[:, target_column_index], classes=np.unique(y_true_test[:, target_column_index]))

    n_classes = y_true_train_bin.shape[1]

    plt.figure(figsize=(10, 8))

    # Compute ROC curve and AUC for each class
    for i, color in zip(range(n_classes), cycle(morandi_colors)):
        # 从预测结果中提取当前任务的预测概率
        y_pred_train_task = torch.softmax(y_pred_train[:, target_column_index, :], dim=1).cpu().numpy()[:, i]
        y_pred_test_task = torch.softmax(y_pred_test[:, target_column_index, :], dim=1).cpu().numpy()[:, i]

        # Train ROC curve and AUC
        fpr_train, tpr_train, _ = roc_curve(y_true_train_bin[:, i], y_pred_train_task)
        roc_auc_train = auc(fpr_train, tpr_train)

        # Test ROC curve and AUC
        fpr_test, tpr_test, _ = roc_curve(y_true_test_bin[:, i], y_pred_test_task)
        roc_auc_test = auc(fpr_test, tpr_test)

        # 计算训练集AUC的95%置信区间
        ci_lower_train, ci_upper_train = bootstrap_auc(y_true_train_bin[:, i], y_pred_train_task)
        # 计算测试集AUC的95%置信区间
        ci_lower_test, ci_upper_test = bootstrap_auc(y_true_test_bin[:, i], y_pred_test_task)

        # Plot train ROC curve with CI
        plt.plot(fpr_train, tpr_train, color=color, lw=2, label=f'Train ROC (Class {i+1}) (area = {roc_auc_train:.2f}, 95% CI [{ci_lower_train:.2f}, {ci_upper_train:.2f}])')

        # Plot test ROC curve with CI
        plt.plot(fpr_test, tpr_test, color=color, lw=2, linestyle='--', label=f'Test ROC (Class {i+1}) (area = {roc_auc_test:.2f}, 95% CI [{ci_lower_test:.2f}, {ci_upper_test:.2f}])')

    # Micro-ROC computation for both train and test
    y_pred_train_micro = torch.softmax(y_pred_train[:, target_column_index, :], dim=1).cpu().numpy().ravel()
    y_pred_test_micro = torch.softmax(y_pred_test[:, target_column_index, :], dim=1).cpu().numpy().ravel()
    y_true_train_micro = y_true_train_bin.ravel()
    y_true_test_micro = y_true_test_bin.ravel()

    fpr_train_micro, tpr_train_micro, _ = roc_curve(y_true_train_micro, y_pred_train_micro)
    roc_auc_train_micro = auc(fpr_train_micro, tpr_train_micro)

    fpr_test_micro, tpr_test_micro, _ = roc_curve(y_true_test_micro, y_pred_test_micro)
    roc_auc_test_micro = auc(fpr_test_micro, tpr_test_micro)

    # 计算微观训练集AUC的95%置信区间
    ci_lower_micro_train, ci_upper_micro_train = bootstrap_auc(y_true_train_micro, y_pred_train_micro)
    # 计算微观测试集AUC的95%置信区间
    ci_lower_micro_test, ci_upper_micro_test = bootstrap_auc(y_true_test_micro, y_pred_test_micro)

    # Plot micro-ROC curve for train with CI
    plt.plot(fpr_train_micro, tpr_train_micro, color='#696969', linestyle='-', linewidth=2,
             label=f'Micro-ROC (Train) (area = {roc_auc_train_micro:.2f}, 95% CI [{ci_lower_micro_train:.2f}, {ci_upper_micro_train:.2f}])')

    # Plot micro-ROC curve for test with CI
    plt.plot(fpr_test_micro, tpr_test_micro, color='#696969', linestyle='--', linewidth=2,
             label=f'Micro-ROC (Test) (area = {roc_auc_test_micro:.2f}, 95% CI [{ci_lower_micro_test:.2f}, {ci_upper_micro_test:.2f}])')

    # Plot reference line
    plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {title}')
    plt.legend(loc="lower right")

    # Save path - 使用绝对路径并添加错误处理
    try:
        import os
        save_dir = os.path.abspath('../deepforest')
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, output_filename)
        plt.savefig(f'{save_path}.svg', format='svg')
        plt.savefig(f'{save_path}.pdf', format='pdf')
        print(f"ROC curves saved to: {save_path}.svg and {save_path}.pdf")
    except Exception as e:
        print(f"Failed to save ROC curves: {e}")

    try:
        plt.show()
    except:
        plt.close()  # Close figure if show() fails

# 在训练集和验证集上评估模型
model.eval()
with torch.no_grad():
    y_pred_train = model(X_train)

print_classification_metrics(y_train, y_pred_train, 'Train Set')
print_classification_metrics(y_test, y_pred_test, 'Test Set')

# 绘制并保存混淆矩阵
plot_confusion_matrices(y_train, y_pred_train, 'Train Set', 'train_set_confusion_matrix')
plot_confusion_matrices(y_test, y_pred_test, 'Test Set', 'test_set_confusion_matrix')

# 绘制每个年份的ROC曲线并保存为SVG和PDF文件，包含AUC的95%置信区间
y_train_np_plot = y_train.cpu().numpy()
y_test_np_plot = y_test.cpu().numpy()

plot_multiclass_roc_with_ci(y_train_np_plot, y_pred_train, y_test_np_plot, y_pred_test, '2013 frailty', 0, '2013_frailty_roc')
plot_multiclass_roc_with_ci(y_train_np_plot, y_pred_train, y_test_np_plot, y_pred_test, '2015 frailty', 1, '2015_frailty_roc')
plot_multiclass_roc_with_ci(y_train_np_plot, y_pred_train, y_test_np_plot, y_pred_test, '2018 frailty', 2, '2018_frailty_roc')

# === Unified evaluation (auto-generated) ===
try:
    import numpy as np
    from pathlib import Path
    from utils_metrics import evaluate_multitask, ensure_dir, emit_baseline_style_multitask
    # Convert tensors to numpy if needed
    def _to_np(x):
        try:
            import torch
            if isinstance(x, torch.Tensor):
                return x.detach().cpu().numpy()
        except Exception:
            pass
        return x
    y_train_np_eval = _to_np(y_train)
    y_test_np_eval = _to_np(y_test)
    y_pred_train_np_logits = _to_np(y_pred_train)
    y_pred_test_np_logits = _to_np(y_pred_test)
    y_pred_train_np_cls = y_pred_train_np_logits.argmax(axis=-1)
    y_pred_test_np_cls = y_pred_test_np_logits.argmax(axis=-1)

    import re
    stem = Path(__file__).stem
    stem = re.sub(r'^\d+[_-]+', '', stem)
    model_dirname = stem.replace('+','_').lower()
    out_root = Path('..') / 'results' / model_dirname
    ensure_dir(out_root)
    evaluate_multitask(y_train_np_eval, y_pred_train_np_cls, y_pred_train_np_logits, target_columns, out_root, 'train')
    evaluate_multitask(y_test_np_eval, y_pred_test_np_cls, y_pred_test_np_logits, target_columns, out_root, 'test')
    emit_baseline_style_multitask(
        y_train_np_eval, y_pred_train_np_logits,
        y_test_np_eval, y_pred_test_np_logits,
        target_columns, out_root,
    )
    print(f'Evaluation saved to: {out_root}')
except Exception as e:
    print('evaluation block failed:', e)
# === End evaluation ===
