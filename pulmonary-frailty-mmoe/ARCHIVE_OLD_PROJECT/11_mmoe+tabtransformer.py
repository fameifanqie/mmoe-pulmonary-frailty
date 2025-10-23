#!/usr/bin/env python
# coding: utf-8
import mpl_nogui  # noqa: F401

# In[9]:


import os
os.environ['OMP_NUM_THREADS'] = '1'

import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from imblearn.over_sampling import SMOTE
from collections import Counter
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from itertools import cycle
import matplotlib
from tab_transformer_pytorch import TabTransformer

# 检查GPU是否可用
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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
    X_res, y_res = oversample_task(X_categorical, y[:, i])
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

X_resampled_categorical = X_resampled_list[0]
X_resampled_continuous = np.tile(X_continuous, (max_samples // X_continuous.shape[0] + 1, 1))[:max_samples]
y_resampled = np.column_stack(y_resampled_list)

# KFold 交叉验证
kf = KFold(n_splits=10, shuffle=True, random_state=42)
fold = 1
final_results = []

for train_index, val_index in kf.split(X_resampled_categorical):
    print(f"Starting Fold {fold}/10")
    X_train_categ_np, X_val_categ_np = X_resampled_categorical[train_index], X_resampled_categorical[val_index]
    X_train_cont_np, X_val_cont_np = X_resampled_continuous[train_index], X_resampled_continuous[val_index]
    y_train_np, y_val_np = y_resampled[train_index], y_resampled[val_index]

    categories = [len(np.unique(X_resampled_categorical[:, i])) for i in range(X_resampled_categorical.shape[1])]
    num_continuous = X_resampled_continuous.shape[1]
    tab_transformer = TabTransformer(
        categories=categories,
        num_continuous=num_continuous,
        dim=32,
        depth=6,
        heads=8,
        dim_head=16,
        mlp_hidden_mults=(4, 2),
        dim_out=32
    ).to(device)

    X_train_categ = torch.tensor(X_train_categ_np, dtype=torch.long).to(device)
    X_train_cont = torch.tensor(X_train_cont_np, dtype=torch.float32).to(device)
    X_val_categ = torch.tensor(X_val_categ_np, dtype=torch.long).to(device)
    X_val_cont = torch.tensor(X_val_cont_np, dtype=torch.float32).to(device)

    X_train_transformed = tab_transformer(X_train_categ, X_train_cont)
    X_val_transformed = tab_transformer(X_val_categ, X_val_cont)
    input_dim = X_train_transformed.shape[1]

    y_train = torch.tensor(y_train_np, dtype=torch.long).to(device)
    y_val = torch.tensor(y_val_np, dtype=torch.long).to(device)

    num_classes_per_task = [len(np.unique(y_resampled[:, i])) for i in range(y_resampled.shape[1])]
    model = MMoE(
        num_tasks=len(target_columns),
        num_classes_per_task=num_classes_per_task,
        input_dim=input_dim,
        num_experts=4,
        expert_hidden_units=256  # 增加隐藏单元大小
    ).to(device)

    # 定义优化器和学习率调度器
    l2_lambda = 0.001  # 减小L2正则化的强度
    optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=l2_lambda)  # 减小学习率
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # 动态调整任务权重，使用每个任务的损失自动调整
    task_weights = torch.ones(len(target_columns)).to(device)

    # 训练循环
    epochs = 300  # 增加训练轮数至300
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_transformed)
        loss = 0
        task_losses = []
        for i in range(len(target_columns)):
            criterion = nn.CrossEntropyLoss()
            task_loss = criterion(outputs[:, i, :], y_train[:, i])
            task_losses.append(task_loss.item())  # 保存各个任务的损失
            loss += task_weights[i] * task_loss

        loss.backward(retain_graph=True)
        optimizer.step()
        # Step LR on validation loss (not training loss)
        with torch.no_grad():
            val_outputs = (final_model if 'final_model' in globals() else model)(X_val_transformed)
            val_loss = 0
            for i in range(len(target_columns)):
                criterion = nn.CrossEntropyLoss()
                task_loss = criterion(val_outputs[:, i, :], y_val[:, i])
                val_loss += task_weights[i] * task_loss
        scheduler.step(val_loss.item())

        # 动态调整任务权重：根据每个任务的损失调整权重
        task_losses_tensor = torch.tensor(task_losses)
        task_weights = task_losses_tensor / task_losses_tensor.sum()  # 根据损失比例调整权重

    # 验证集损失
    model.eval()
    with torch.no_grad():
        y_pred_val = model(X_val_transformed)
        val_loss = 0
        for i in range(len(target_columns)):
            criterion = nn.CrossEntropyLoss()
            task_loss = criterion(y_pred_val[:, i, :], y_val[:, i])
            val_loss += task_weights[i] * task_loss.item()

        final_results.append(val_loss)
    print(f"Fold {fold} completed with validation loss: {val_loss:.4f}")

    y_test = y_val
    y_pred_test = y_pred_val
    fold += 1

print("Cross-validation results:")
for i, loss in enumerate(final_results):
    print(f"Fold {i + 1}: Loss = {loss:.4f}")

print(f"Average validation loss: {np.mean(final_results):.4f}")

# 训练完成后使用整个数据集重新训练模型
print("Training final model on the entire dataset...")
final_model = MMoE(
    num_tasks=len(target_columns),
    num_classes_per_task=num_classes_per_task,
    input_dim=input_dim,
    num_experts=4,
    expert_hidden_units=256
).to(device)

optimizer = optim.Adam(final_model.parameters(), lr=0.0005, weight_decay=l2_lambda)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

epochs = 300
loss_history = []

for epoch in range(epochs):
    final_model.train()
    optimizer.zero_grad()
    outputs = final_model(X_train_transformed)
    loss = 0
    for i in range(len(target_columns)):
        criterion = nn.CrossEntropyLoss()
        task_loss = criterion(outputs[:, i, :], y_train[:, i])
        loss += task_weights[i] * task_loss
    loss.backward(retain_graph=True)
    optimizer.step()
    # Step LR on validation loss (not training loss)
    with torch.no_grad():
        # Use last fold's validation set as held-out for LR scheduling
        val_outputs = final_model(X_val_transformed)
        val_loss = 0
        for i in range(len(target_columns)):
            criterion = nn.CrossEntropyLoss()
            task_loss = criterion(val_outputs[:, i, :], y_val[:, i])
            val_loss += task_weights[i] * task_loss
    scheduler.step(val_loss.item())

    loss_history.append(loss.item())

    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}')

# 定义缺失的函数
def print_classification_metrics(y_true, y_pred, set_name):
    y_pred = torch.argmax(y_pred, dim=-1).cpu().numpy()
    y_true = y_true.cpu().numpy()
    for i in range(y_true.shape[1]):
        print(f'{set_name} Classification Report for {target_columns[i]}:')
        unique_classes = np.unique(y_true[:, i])
        target_names = [f'Class {cls}' for cls in unique_classes]
        print(classification_report(y_true[:, i], y_pred[:, i], target_names=target_names))

def plot_confusion_matrices(y_true, y_pred, title, output_filename):
    y_pred = torch.argmax(y_pred, dim=-1).cpu().numpy()
    y_true = y_true.cpu().numpy()
    cmap = 'Blues' if 'Train' in title else 'Oranges'
    n_tasks = y_true.shape[1]
    vmax = 1
    cms = []
    for i in range(n_tasks):
        cm = confusion_matrix(y_true[:, i], y_pred[:, i])
        cms.append(cm)
        if cm.size:
            vmax = max(vmax, int(cm.max()))

    plt.figure(figsize=(15, 10))
    for i in range(n_tasks):
        cm = cms[i]
        with np.errstate(invalid='ignore', divide='ignore'):
            row_sums = cm.sum(axis=1, keepdims=True)
            cm_norm = np.divide(cm, row_sums, where=row_sums > 0)
        ax = plt.subplot(2, 3, i + 1)
        n, m = cm.shape
        x_edges = np.arange(m + 1)
        y_edges = np.arange(n + 1)
        im = ax.pcolormesh(x_edges, y_edges, cm_norm, vmin=0.0, vmax=1.0, cmap=cmap, shading='nearest')
        ax.set_xticks(np.arange(m) + 0.5); ax.set_yticks(np.arange(n) + 0.5)
        ax.set_xticklabels(np.arange(m)); ax.set_yticklabels(np.arange(n))
        ax.set_xlim(0, m); ax.set_ylim(0, n); ax.invert_yaxis()
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                color = 'white' if cm_norm[r, c] >= 0.5 else 'black'
                ax.text(c, r, f"{cm[r, c]}\n({cm_norm[r, c]*100:.1f}%)", ha='center', va='center', color=color, fontsize=9)
        ax.set_title(f'{title} - {target_columns[i]}')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label('Row proportion')

    plt.tight_layout()
    try:
        import os
        save_dir = os.path.abspath('../tabtransformer')
        os.makedirs(save_dir, exist_ok=True)
        base = os.path.join(save_dir, output_filename)
        plt.savefig(f'{base}.svg', format='svg')
        plt.savefig(f'{base}.pdf', format='pdf')
        print(f"Confusion matrices saved to: {base}.svg/.pdf")
    except Exception as e:
        print(f"Failed to save confusion matrix: {e}")
    plt.show()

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
        save_dir = os.path.abspath('../tabtransformer')
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, output_filename)
        plt.savefig(f'{save_path}.svg', format='svg')
        plt.savefig(f'{save_path}.pdf', format='pdf')
        print(f"ROC curves saved to: {save_path}.svg and {save_path}.pdf")
    except Exception as e:
        print(f"Failed to save ROC curves: {e}")

    plt.show()

final_model.eval()
with torch.no_grad():
    y_pred_train = final_model(X_train_transformed)

print_classification_metrics(y_train, y_pred_train, 'Train Set')
plot_confusion_matrices(y_train, y_pred_train, 'Train Set', 'train_set_confusion_matrix')
plot_confusion_matrices(y_test, y_pred_test, 'Test Set', 'test_set_confusion_matrix')

plot_multiclass_roc_with_ci(y_train.cpu().numpy(), y_pred_train, y_test.cpu().numpy(), y_pred_test, '2013 frailty', 0, '2013_frailty_roc')
plot_multiclass_roc_with_ci(y_train.cpu().numpy(), y_pred_train, y_test.cpu().numpy(), y_pred_test, '2015 frailty', 1, '2015_frailty_roc')
plot_multiclass_roc_with_ci(y_train.cpu().numpy(), y_pred_train, y_test.cpu().numpy(), y_pred_test, '2018 frailty', 2, '2018_frailty_roc')


# In[7]:


# pip install ft_transformer


# In[11]:


import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from deepforest import CascadeForestClassifier  # 使用DeepForest
from imblearn.over_sampling import SMOTE
from collections import Counter
import optuna
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from itertools import cycle
import matplotlib
# 绘制多分类任务的ROC曲线，并计算AUC的95%置信区间
def plot_multiclass_roc_with_ci(y_true_train, y_pred_train, y_true_test, y_pred_test, title, target_column_index, output_filename):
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
        save_dir = os.path.abspath('../tabtransformer')
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, output_filename)
        plt.savefig(f'{save_path}.svg', format='svg')
        plt.savefig(f'{save_path}.pdf', format='pdf')
        print(f"ROC curves saved to: {save_path}.svg and {save_path}.pdf")
    except Exception as e:
        print(f"Failed to save ROC curves: {e}")

    plt.show()

# 将张量转换为numpy数组用于绘图
y_train_np_plot = y_train.cpu().numpy()
y_test_np_plot = y_test.cpu().numpy()

# 绘制每个年份的ROC曲线并保存为SVG和PDF文件，包含AUC的95%置信区间
plot_multiclass_roc_with_ci(y_train_np_plot, y_pred_train, y_test_np_plot, y_pred_test, '2013 frailty', 0, '2013_frailty_roc')
plot_multiclass_roc_with_ci(y_train_np_plot, y_pred_train, y_test_np_plot, y_pred_test, '2015 frailty', 1, '2015_frailty_roc')
plot_multiclass_roc_with_ci(y_train_np_plot, y_pred_train, y_test_np_plot, y_pred_test, '2018 frailty', 2, '2018_frailty_roc')


# In[ ]:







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
