#!/usr/bin/env python
# coding: utf-8
import mpl_nogui  # noqa: F401

# In[1]:


import os
# 限制线程数量，避免OpenBLAS相关问题
os.environ['OMP_NUM_THREADS'] = '1'

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from imblearn.over_sampling import SMOTE
import optuna
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from itertools import cycle
import matplotlib
from sklearn.utils import resample

# 检查GPU是否可用
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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

# 检查所有任务的样本数是否一致
assert all(X_resampled.shape[0] == max_samples for X_resampled in X_resampled_list)

# 由于X在所有任务中相同，可以使用第一个任务的X
X_resampled = X_resampled_list[0]
y_resampled = np.column_stack(y_resampled_list)

# 对每个任务使用CNN进行特征提取
X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42
)

# 定义CNN模型进行特征提取
class CNNFeatureExtractor(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(CNNFeatureExtractor, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(32 * input_dim, 128)
        self.fc2 = nn.Linear(128, output_dim)

    def forward(self, X):
        X = X.unsqueeze(1)  # 将输入形状转换为 (batch_size, 1, input_dim)
        X = torch.relu(self.conv1(X))
        X = torch.relu(self.conv2(X))
        X = X.view(X.size(0), -1)  # 展平
        X = torch.relu(self.fc1(X))
        X = self.fc2(X)
        return X

# 使用CNN提取特征
cnn_model = CNNFeatureExtractor(input_dim=X_train_np.shape[1], output_dim=128).to(device)
optimizer_cnn = optim.Adam(cnn_model.parameters(), lr=1e-3)

X_train_tensor = torch.tensor(X_train_np, dtype=torch.float32).to(device)
X_test_tensor = torch.tensor(X_test_np, dtype=torch.float32).to(device)

# 训练CNN特征提取器
epochs_cnn = 10
for epoch in range(epochs_cnn):
    cnn_model.train()
    optimizer_cnn.zero_grad()
    cnn_features_train = cnn_model(X_train_tensor)
    loss = cnn_features_train.mean()  # 使用简单的损失函数占位
    loss.backward()
    optimizer_cnn.step()
    print(f'Epoch [{epoch+1}/{epochs_cnn}], Loss: {loss.item():.4f}')

# 提取训练集和测试集的特征
cnn_model.eval()
with torch.no_grad():
    X_train_transformed = cnn_model(X_train_tensor).cpu().numpy()
    X_test_transformed = cnn_model(X_test_tensor).cpu().numpy()
# Concatenate raw features with CNN embeddings for MMoE input
X_train_transformed = np.hstack([X_train_np, X_train_transformed])
X_test_transformed = np.hstack([X_test_np, X_test_transformed])

input_dim = X_train_transformed.shape[1]

# 转换为PyTorch tensors
X_train = torch.tensor(X_train_transformed, dtype=torch.float32).to(device)
X_test = torch.tensor(X_test_transformed, dtype=torch.float32).to(device)
y_train = torch.tensor(y_train_np, dtype=torch.long).to(device)
y_test = torch.tensor(y_test_np, dtype=torch.long).to(device)

# 定义MMoE模型
class MMoE(nn.Module):
    def __init__(self, num_tasks, num_classes_per_task, input_dim, num_experts, expert_hidden_units):
        super(MMoE, self).__init__()
        self.num_tasks = num_tasks
        self.num_classes_per_task = num_classes_per_task

        self.num_experts = num_experts
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, expert_hidden_units),
                nn.ReLU(),
                nn.Dropout(0.6),
                nn.Linear(expert_hidden_units, input_dim)
            ) for _ in range(self.num_experts)
        ])
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, self.num_experts),
                nn.Softmax(dim=1)
            ) for _ in range(num_tasks)
        ])

        self.task_layers = nn.ModuleList([nn.Linear(input_dim, expert_hidden_units) for _ in range(num_tasks)])
        self.output_layers = nn.ModuleList([nn.Linear(expert_hidden_units, num_classes_per_task[i]) for i in range(num_tasks)])

    def forward(self, X):
        expert_outputs = torch.stack([expert(X) for expert in self.experts], dim=1)
        task_outputs = []
        for i in range(self.num_tasks):
            gate_values = self.gates[i](X)
            gated_output = torch.einsum('bn,bnd->bd', gate_values, expert_outputs)
            task_output = self.task_layers[i](gated_output)
            task_output = self.output_layers[i](task_output)
            task_outputs.append(task_output)
        return torch.stack(task_outputs, dim=1)

# 定义目标函数供OPTUNA优化
def objective(trial):
    num_experts = trial.suggest_int('num_experts', 4, 8)
    expert_hidden_units = trial.suggest_int('expert_hidden_units', 64, 256)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)

    num_classes_per_task = [len(np.unique(y_resampled[:, i])) for i in range(y_resampled.shape[1])]
    model = MMoE(
        num_tasks=len(target_columns),
        num_classes_per_task=num_classes_per_task,
        input_dim=input_dim,
        num_experts=num_experts,
        expert_hidden_units=expert_hidden_units
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    task_weights = [1.0, 1.5, 1.5]  # 对第二和第三个任务增加权重
    epochs = 20  # 用于超参数优化的较少轮数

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
            val_outputs = (final_model if 'final_model' in globals() else model)(X_test)
            val_loss = 0
            for i in range(len(target_columns)):
                criterion = nn.CrossEntropyLoss()
                task_loss = criterion(val_outputs[:, i, :], y_test[:, i])
                val_loss += task_weights[i] * task_loss
        scheduler.step(val_loss.item())

    # 验证集损失
    model.eval()
    with torch.no_grad():
        val_outputs = (final_model if 'final_model' in globals() else model)(X_test)
        val_loss = 0
        for i in range(len(target_columns)):
            criterion = nn.CrossEntropyLoss()
            task_loss = criterion(val_outputs[:, i, :], y_test[:, i])
            val_loss += task_weights[i] * task_loss.item()

    return val_loss

# 运行OPTUNA进行超参数优化
study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=100)

# 获取最佳超参数
best_trial = study.best_trial
print('Best trial: score {}, params {}'.format(best_trial.value, best_trial.params))

# 使用最佳超参数训练最终模型
best_num_experts = best_trial.params['num_experts']
best_expert_hidden_units = best_trial.params['expert_hidden_units']
best_lr = best_trial.params['lr']
num_classes_per_task = [len(np.unique(y_resampled[:, i])) for i in range(y_resampled.shape[1])]
final_model = MMoE(
    num_tasks=len(target_columns),
    num_classes_per_task=num_classes_per_task,
    input_dim=input_dim,
    num_experts=best_num_experts,
    expert_hidden_units=best_expert_hidden_units
).to(device)

optimizer = optim.Adam(final_model.parameters(), lr=best_lr)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

task_weights = [1.0, 1.5, 1.5]
epochs = 200  # 增加训练轮数至200
loss_history = []

for epoch in range(epochs):
    final_model.train()
    optimizer.zero_grad()
    outputs = final_model(X_train)
    loss = 0
    for i in range(len(target_columns)):
        criterion = nn.CrossEntropyLoss()
        task_loss = criterion(outputs[:, i, :], y_train[:, i])
        loss += task_weights[i] * task_loss
    loss.backward()
    optimizer.step()
    # Step LR on validation loss (not training loss)
    with torch.no_grad():
        val_outputs = (final_model if 'final_model' in globals() else model)(X_test)
        val_loss = 0
        for i in range(len(target_columns)):
            criterion = nn.CrossEntropyLoss()
            task_loss = criterion(val_outputs[:, i, :], y_test[:, i])
            val_loss += task_weights[i] * task_loss
    scheduler.step(val_loss.item())

    loss_history.append(loss.item())

    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}')

# 在训练集和验证集上评估模型
final_model.eval()
with torch.no_grad():
    y_pred_train = final_model(X_train)
    y_pred_test = final_model(X_test)

# 打印分类报告
def print_classification_metrics(y_true, y_pred, set_name):
    y_pred = torch.argmax(y_pred, dim=-1).cpu().numpy()
    y_true = y_true.cpu().numpy()
    for i in range(y_true.shape[1]):
        print(f'{set_name} Classification Report for {target_columns[i]}:')
        unique_classes = np.unique(y_true[:, i])
        target_names = [f'Class {cls}' for cls in unique_classes]
        print(classification_report(y_true[:, i], y_pred[:, i], target_names=target_names))

print_classification_metrics(y_train, y_pred_train, 'Train Set')
print_classification_metrics(y_test, y_pred_test, 'Test Set')

# 绘制并保存混沌矩阵
def plot_confusion_matrices(y_true, y_pred, title, output_filename):
    """Readable per-task confusion matrices in a single figure.
    - Add value annotations
    - Use light colormap and per-figure shared color scale
    - Different cmap for Train vs Test by title keyword
    """
    y_pred = torch.argmax(y_pred, dim=-1).cpu().numpy()
    y_true = y_true.cpu().numpy()
    # Pick cmap by split
    cmap = 'Blues' if 'Train' in title else 'Oranges'
    n_tasks = y_true.shape[1]
    # Pre-compute a global vmax across tasks for this figure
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
    save_base = f'../CNN/{output_filename}'
    plt.savefig(f'{save_base}.svg', format='svg')
    plt.savefig(f'{save_base}.pdf', format='pdf')
    plt.show()

# 绘制训练集和测试集的混淆矩阵
plot_confusion_matrices(y_train, y_pred_train, 'Train Set', 'train_set_confusion_matrix')
plot_confusion_matrices(y_test, y_pred_test, 'Test Set', 'test_set_confusion_matrix')

# 定义Morandi色系
morandi_colors = ['#B0C4DE', '#F0E68C', '#E6A8D7', '#B0E0E6', '#D8BFD8', '#FFDAB9']

# 绘制ROC曲线并计算AUC置信区间
def plot_multiclass_roc_with_ci(y_true_train, y_pred_train, y_true_test, y_pred_test, title, target_column_index, output_filename):
    y_true_train_bin = label_binarize(y_true_train[:, target_column_index], classes=np.unique(y_true_train[:, target_column_index]))
    y_true_test_bin = label_binarize(y_true_test[:, target_column_index], classes=np.unique(y_true_test[:, target_column_index]))
    n_classes = y_true_train_bin.shape[1]

    plt.figure(figsize=(10, 8))

    for i, color in zip(range(n_classes), cycle(morandi_colors)):
        y_pred_train_task = torch.softmax(y_pred_train[:, target_column_index, :], dim=1).detach().cpu().numpy()[:, i]
        y_pred_test_task = torch.softmax(y_pred_test[:, target_column_index, :], dim=1).detach().cpu().numpy()[:, i]

        fpr_train, tpr_train, _ = roc_curve(y_true_train_bin[:, i], y_pred_train_task)
        roc_auc_train = auc(fpr_train, tpr_train)

        fpr_test, tpr_test, _ = roc_curve(y_true_test_bin[:, i], y_pred_test_task)
        roc_auc_test = auc(fpr_test, tpr_test)

        plt.plot(fpr_train, tpr_train, color=color, lw=2, label=f'Train ROC (Class {i+1}) (area = {roc_auc_train:.2f})')
        plt.plot(fpr_test, tpr_test, color=color, lw=2, linestyle='--', label=f'Test ROC (Class {i+1}) (area = {roc_auc_test:.2f})')

    y_pred_train_micro = torch.softmax(y_pred_train[:, target_column_index, :], dim=1).detach().cpu().numpy().ravel()
    y_pred_test_micro = torch.softmax(y_pred_test[:, target_column_index, :], dim=1).detach().cpu().numpy().ravel()
    y_true_train_micro = y_true_train_bin.ravel()
    y_true_test_micro = y_true_test_bin.ravel()

    fpr_train_micro, tpr_train_micro, _ = roc_curve(y_true_train_micro, y_pred_train_micro)
    roc_auc_train_micro = auc(fpr_train_micro, tpr_train_micro)

    fpr_test_micro, tpr_test_micro, _ = roc_curve(y_true_test_micro, y_pred_test_micro)
    roc_auc_test_micro = auc(fpr_test_micro, tpr_test_micro)

    plt.plot(fpr_train_micro, tpr_train_micro, color='#696969', linestyle='-', linewidth=2,
             label=f'Micro-ROC (Train) (area = {roc_auc_train_micro:.2f})')
    plt.plot(fpr_test_micro, tpr_test_micro, color='#696969', linestyle='--', linewidth=2,
             label=f'Micro-ROC (Test) (area = {roc_auc_test_micro:.2f})')

    plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {title}')
    plt.legend(loc="lower right")

    save_path = f'../CNN/{output_filename}'
    plt.savefig(f'{save_path}.svg', format='svg')
    plt.savefig(f'{save_path}.pdf', format='pdf')

    plt.show()

y_train_np_plot = y_train.cpu().numpy()
y_test_np_plot = y_test.cpu().numpy()

# 绘制每个年份的ROC曲线并保存
plot_multiclass_roc_with_ci(y_train_np_plot, y_pred_train, y_test_np_plot, y_pred_test, '2013 frailty', 0, '2013_frailty_roc')
plot_multiclass_roc_with_ci(y_train_np_plot, y_pred_train, y_test_np_plot, y_pred_test, '2015 frailty', 1, '2015_frailty_roc')
plot_multiclass_roc_with_ci(y_train_np_plot, y_pred_train, y_test_np_plot, y_pred_test, '2018 frailty', 2, '2018_frailty_roc')



# In[3]:


import os
# 限制线程数量，避免OpenBLAS相关问题
os.environ['OMP_NUM_THREADS'] = '1'

import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from imblearn.over_sampling import SMOTE
import optuna
from sklearn.utils import resample
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from itertools import cycle
import matplotlib

# 检查GPU是否可用
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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

# 检查所有任务的样本数是否一致
assert all(X_resampled.shape[0] == max_samples for X_resampled in X_resampled_list)

# 由于X在所有任务中相同，可以使用第一个任务的X
X_resampled = X_resampled_list[0]
y_resampled = np.column_stack(y_resampled_list)

# 定义CNN模型进行特征提取
class CNNFeatureExtractor(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(CNNFeatureExtractor, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(32 * input_dim, 128)
        self.fc2 = nn.Linear(128, output_dim)

    def forward(self, X):
        X = X.unsqueeze(1)  # 将输入形状转换为 (batch_size, 1, input_dim)
        X = torch.relu(self.conv1(X))
        X = torch.relu(self.conv2(X))
        X = X.view(X.size(0), -1)  # 展平
        X = torch.relu(self.fc1(X))
        X = self.fc2(X)
        return X

# 定义MMoE模型
class MMoE(nn.Module):
    def __init__(self, num_tasks, num_classes_per_task, input_dim, num_experts, expert_hidden_units):
        super(MMoE, self).__init__()
        self.num_tasks = num_tasks
        self.num_classes_per_task = num_classes_per_task

        self.num_experts = num_experts
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, expert_hidden_units),
                nn.ReLU(),
                nn.Dropout(0.6),
                nn.Linear(expert_hidden_units, input_dim)
            ) for _ in range(self.num_experts)
        ])
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, self.num_experts),
                nn.Softmax(dim=1)
            ) for _ in range(num_tasks)
        ])

        self.task_layers = nn.ModuleList([nn.Linear(input_dim, expert_hidden_units) for _ in range(num_tasks)])
        self.output_layers = nn.ModuleList([nn.Linear(expert_hidden_units, num_classes_per_task[i]) for i in range(num_tasks)])

    def forward(self, X):
        expert_outputs = torch.stack([expert(X) for expert in self.experts], dim=1)
        task_outputs = []
        for i in range(self.num_tasks):
            gate_values = self.gates[i](X)
            gated_output = torch.einsum('bn,bnd->bd', gate_values, expert_outputs)
            task_output = self.task_layers[i](gated_output)
            task_output = self.output_layers[i](task_output)
            task_outputs.append(task_output)
        return torch.stack(task_outputs, dim=1)

# 定义目标函数供OPTUNA优化
def objective(trial):
    num_experts = trial.suggest_int('num_experts', 4, 8)
    expert_hidden_units = trial.suggest_int('expert_hidden_units', 64, 256)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)

    num_classes_per_task = [len(np.unique(y_resampled[:, i])) for i in range(y_resampled.shape[1])]
    model = MMoE(
        num_tasks=len(target_columns),
        num_classes_per_task=num_classes_per_task,
        input_dim=input_dim,
        num_experts=num_experts,
        expert_hidden_units=expert_hidden_units
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    task_weights = [1.0, 1.5, 1.5]
    epochs = 20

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
            val_outputs = (final_model if 'final_model' in globals() else model)(X_test)
            val_loss = 0
            for i in range(len(target_columns)):
                criterion = nn.CrossEntropyLoss()
                task_loss = criterion(val_outputs[:, i, :], y_test[:, i])
                val_loss += task_weights[i] * task_loss
        scheduler.step(val_loss.item())

    # 验证集损失
    model.eval()
    with torch.no_grad():
        val_outputs = (final_model if 'final_model' in globals() else model)(X_test)
        val_loss = 0
        for i in range(len(target_columns)):
            criterion = nn.CrossEntropyLoss()
            task_loss = criterion(val_outputs[:, i, :], y_test[:, i])
            val_loss += task_weights[i] * task_loss.item()

    return val_loss

# 10折交叉验证和OPTUNA优化
kf = KFold(n_splits=10, shuffle=True, random_state=42)
fold = 1

for train_index, test_index in kf.split(X_resampled):
    print(f'Fold {fold}')
    fold += 1

    # 划分训练集和测试集
    X_train_np, X_test_np = X_resampled[train_index], X_resampled[test_index]
    y_train_np, y_test_np = y_resampled[train_index], y_resampled[test_index]

    # 使用CNN提取特征
    cnn_model = CNNFeatureExtractor(input_dim=X_train_np.shape[1], output_dim=128).to(device)
    optimizer_cnn = optim.Adam(cnn_model.parameters(), lr=1e-3)

    X_train_tensor = torch.tensor(X_train_np, dtype=torch.float32).to(device)
    X_test_tensor = torch.tensor(X_test_np, dtype=torch.float32).to(device)

    # 训练CNN特征提取器
    epochs_cnn = 10
    for epoch in range(epochs_cnn):
        cnn_model.train()
        optimizer_cnn.zero_grad()
        cnn_features_train = cnn_model(X_train_tensor)
        loss = cnn_features_train.mean()  # 使用简单的损失函数占位
        loss.backward()
        optimizer_cnn.step()

    # 提取训练集和测试集的特征
    cnn_model.eval()
    with torch.no_grad():
        X_train_transformed = cnn_model(X_train_tensor).cpu().numpy()
        X_test_transformed = cnn_model(X_test_tensor).cpu().numpy()
    # Concatenate raw features with CNN embeddings for MMoE input
    X_train_transformed = np.hstack([X_train_np, X_train_transformed])
    X_test_transformed = np.hstack([X_test_np, X_test_transformed])

    X_train = torch.tensor(X_train_transformed, dtype=torch.float32).to(device)
    X_test = torch.tensor(X_test_transformed, dtype=torch.float32).to(device)
    y_train = torch.tensor(y_train_np, dtype=torch.long).to(device)
    y_test = torch.tensor(y_test_np, dtype=torch.long).to(device)

    # 使用OPTUNA进行参数寻优
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=20)

    # 获取最佳超参数
    best_trial = study.best_trial
    print(f'Best trial: score {best_trial.value}, params {best_trial.params}')

    # 使用最佳超参数训练最终模型
    best_num_experts = best_trial.params['num_experts']
    best_expert_hidden_units = best_trial.params['expert_hidden_units']
    best_lr = best_trial.params['lr']

    model = MMoE(
        num_tasks=len(target_columns),
        num_classes_per_task=num_classes_per_task,
        input_dim=input_dim,
        num_experts=best_num_experts,
        expert_hidden_units=best_expert_hidden_units
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=best_lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    task_weights = [1.0, 1.5, 1.5]
    epochs = 20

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
            val_outputs = (final_model if 'final_model' in globals() else model)(X_test)
            val_loss = 0
            for i in range(len(target_columns)):
                criterion = nn.CrossEntropyLoss()
                task_loss = criterion(val_outputs[:, i, :], y_test[:, i])
                val_loss += task_weights[i] * task_loss
        scheduler.step(val_loss.item())

    # 在训练集和测试集上评估模型
    model.eval()
    with torch.no_grad():
        y_pred_train = model(X_train)
        y_pred_test = model(X_test)

    # 打印分类报告
    def print_classification_metrics(y_true, y_pred, set_name):
        y_pred = torch.argmax(y_pred, dim=-1).cpu().numpy()
        y_true = y_true.cpu().numpy()
        for i in range(y_true.shape[1]):
            print(f'{set_name} Classification Report for {target_columns[i]}:')
            unique_classes = np.unique(y_true[:, i])
            target_names = [f'Class {cls}' for cls in unique_classes]
            print(classification_report(y_true[:, i], y_pred[:, i], target_names=target_names))

    print_classification_metrics(y_train, y_pred_train, 'Train Set')
    print_classification_metrics(y_test, y_pred_test, 'Test Set')


# In[5]:


# 绘制并保存混沌矩阵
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
    save_base = f'../CNN/{output_filename}'
    plt.savefig(f'{save_base}.svg', format='svg')
    plt.savefig(f'{save_base}.pdf', format='pdf')
    plt.show()

# 绘制训练集和测试集的混淆矩阵
plot_confusion_matrices(y_train, y_pred_train, 'Train Set', 'train_set_confusion_matrix')
plot_confusion_matrices(y_test, y_pred_test, 'Test Set', 'test_set_confusion_matrix')

# 定义Morandi色系
morandi_colors = ['#B0C4DE', '#F0E68C', '#E6A8D7', '#B0E0E6', '#D8BFD8', '#FFDAB9']

import numpy as np
from sklearn.utils import resample

# 计算AUC的95%置信区间
def bootstrap_auc(y_true, y_pred, n_bootstraps=1000, alpha=0.95):
    bootstrapped_scores = []
    rng = np.random.RandomState(seed=42)

    for i in range(n_bootstraps):
        # bootstrap by sampling with replacement on the prediction indices
        indices = rng.randint(0, len(y_pred), len(y_pred))
        if len(np.unique(y_true[indices])) < 2:
            # If the sample is not good (e.g., only one class present), skip this iteration
            continue

        score = roc_auc_score(y_true[indices], y_pred[indices])
        bootstrapped_scores.append(score)

    sorted_scores = np.array(bootstrapped_scores)
    sorted_scores.sort()

    # Compute confidence interval
    lower_bound = np.percentile(sorted_scores, ((1.0 - alpha) / 2.0) * 100)
    upper_bound = np.percentile(sorted_scores, (alpha + (1.0 - alpha) / 2.0) * 100)

    return lower_bound, upper_bound

# 绘制ROC曲线并计算AUC置信区间
def plot_multiclass_roc_with_ci(y_true_train, y_pred_train, y_true_test, y_pred_test, title, target_column_index, output_filename):
    # Binarize labels
    y_true_train_bin = label_binarize(y_true_train[:, target_column_index], classes=np.unique(y_true_train[:, target_column_index]))
    y_true_test_bin = label_binarize(y_true_test[:, target_column_index], classes=np.unique(y_true_test[:, target_column_index]))
    n_classes = y_true_train_bin.shape[1]

    plt.figure(figsize=(10, 8))

    for i, color in zip(range(n_classes), cycle(morandi_colors)):
        y_pred_train_task = torch.softmax(y_pred_train[:, target_column_index, :], dim=1).detach().cpu().numpy()[:, i]
        y_pred_test_task = torch.softmax(y_pred_test[:, target_column_index, :], dim=1).detach().cpu().numpy()[:, i]

        fpr_train, tpr_train, _ = roc_curve(y_true_train_bin[:, i], y_pred_train_task)
        roc_auc_train = auc(fpr_train, tpr_train)

        fpr_test, tpr_test, _ = roc_curve(y_true_test_bin[:, i], y_pred_test_task)
        roc_auc_test = auc(fpr_test, tpr_test)

        # 计算训练集AUC的95%置信区间
        ci_lower_train, ci_upper_train = bootstrap_auc(y_true_train_bin[:, i], y_pred_train_task)
        # 计算测试集AUC的95%置信区间
        ci_lower_test, ci_upper_test = bootstrap_auc(y_true_test_bin[:, i], y_pred_test_task)

        plt.plot(fpr_train, tpr_train, color=color, lw=2, label=f'Train ROC (Class {i+1}) (area = {roc_auc_train:.2f}, 95% CI [{ci_lower_train:.2f}, {ci_upper_train:.2f}])')
        plt.plot(fpr_test, tpr_test, color=color, lw=2, linestyle='--', label=f'Test ROC (Class {i+1}) (area = {roc_auc_test:.2f}, 95% CI [{ci_lower_test:.2f}, {ci_upper_test:.2f}])')

    y_pred_train_micro = torch.softmax(y_pred_train[:, target_column_index, :], dim=1).detach().cpu().numpy().ravel()
    y_pred_test_micro = torch.softmax(y_pred_test[:, target_column_index, :], dim=1).detach().cpu().numpy().ravel()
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

    plt.plot(fpr_train_micro, tpr_train_micro, color='#696969', linestyle='-', linewidth=2,
             label=f'Micro-ROC (Train) (area = {roc_auc_train_micro:.2f}, 95% CI [{ci_lower_micro_train:.2f}, {ci_upper_micro_train:.2f}])')
    plt.plot(fpr_test_micro, tpr_test_micro, color='#696969', linestyle='--', linewidth=2,
             label=f'Micro-ROC (Test) (area = {roc_auc_test_micro:.2f}, 95% CI [{ci_lower_micro_test:.2f}, {ci_upper_micro_test:.2f}])')

    plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {title}')
    plt.legend(loc="lower right")

    save_path = f'../CNN/{output_filename}'
    plt.savefig(f'{save_path}.svg', format='svg')
    plt.savefig(f'{save_path}.pdf', format='pdf')

    plt.show()

y_train_np_plot = y_train.cpu().numpy()
y_test_np_plot = y_test.cpu().numpy()

# 绘制每个年份的ROC曲线并保存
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
