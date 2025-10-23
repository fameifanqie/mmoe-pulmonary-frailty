#!/usr/bin/env python
# coding: utf-8
import mpl_nogui  # noqa: F401

# In[5]:


import os
# 限制线程数量，避免OpenBLAS相关问题
os.environ['OMP_NUM_THREADS'] = '1'

import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
# NOTE: xgboost is not used in this script; avoid importing it to drop optional dependency
from imblearn.over_sampling import SMOTE
from collections import Counter
import optuna
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from itertools import cycle
import matplotlib
from sklearn.utils import resample
from sklearn.svm import SVC  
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
        # 计算需要增加的样本数
        additional_samples = max_samples - X_res.shape[0]
        # 随机选择样本进行重复
        indices = np.random.choice(X_res.shape[0], size=additional_samples, replace=True)
        X_additional = X_res[indices]
        y_additional = y_res[indices]
        # 合并到原始数据中
        X_resampled_list[i] = np.vstack((X_res, X_additional))
        y_resampled_list[i] = np.hstack((y_res, y_additional))

# 检查所有任务的样本数是否一致
assert all(X_resampled.shape[0] == max_samples for X_resampled in X_resampled_list)

# 由于X在所有任务中相同，可以使用第一个任务的X
X_resampled = X_resampled_list[0]
# 构建新的y_resampled
y_resampled = np.column_stack(y_resampled_list)

# 对每个任务训练XGBOOST并进行特征转换
X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42
)

# 对每个任务训练SVM并进行特征转换
X_train_transformed_list = []
X_test_transformed_list = []
for i in range(y_train_np.shape[1]):
    # 定义SVM模型
    svm_model = SVC(kernel='linear', probability=True, random_state=42)  # 使用线性核，支持预测概率
    svm_model.fit(X_train_np, y_train_np[:, i])
    # 使用 predict_proba 方法获取概率作为新特征
    X_train_proba = svm_model.predict_proba(X_train_np)
    X_test_proba = svm_model.predict_proba(X_test_np)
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

        # 任务特定层
        self.task_layers = nn.ModuleList([nn.Linear(input_dim, expert_hidden_units) for _ in range(num_tasks)])
        self.output_layers = nn.ModuleList([nn.Linear(expert_hidden_units, num_classes_per_task[i]) for i in range(num_tasks)])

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

# 定义目标函数供 OPTUNA 优化
def objective(trial):
    # 要调整的超参数
    num_experts = trial.suggest_int('num_experts', 4, 8)
    expert_hidden_units = trial.suggest_int('expert_hidden_units', 64, 256)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)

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
    l2_lambda = 0.1  # 设置L2正则化的强度，防止过学习
    # Use the trial's suggested learning rate (previously hardcoded 0.1)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=l2_lambda)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # 定义任务权重
    task_weights = [1.0, 1.5, 1.5]  # 对第二和第三个任务增加权重

    # 训练循环
    epochs = 20  # 为了节省时间，超参数优化时使用较少的轮数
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

# 定义用于计算AUC置信区间的函数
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

# 运行 OPTUNA 进行超参数优化
study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=100)

# 获取最佳超参数
best_trial = study.best_trial
print('Best trial: score {},/nparams {}'.format(best_trial.value, best_trial.params))

# 使用最佳超参数训练最终模型
best_num_experts = best_trial.params['num_experts']
best_expert_hidden_units = best_trial.params['expert_hidden_units']
best_lr = best_trial.params['lr']

# 定义最终模型
num_classes_per_task = [len(np.unique(y_resampled[:, i])) for i in range(y_resampled.shape[1])]
final_model = MMoE(
    num_tasks=len(target_columns),
    num_classes_per_task=num_classes_per_task,
    input_dim=input_dim,
    num_experts=best_num_experts,
    expert_hidden_units=best_expert_hidden_units
).to(device)

# 定义优化器和学习率调度器
l2_lambda = 0.1
optimizer = optim.Adam(final_model.parameters(), lr=best_lr, weight_decay=l2_lambda)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

# 定义任务权重
task_weights = [1.0, 1.5, 1.5]  # 对第二和第三个任务增加权重

# 训练最终模型并记录损失
epochs = 200  # 增加训练轮数至200
loss_history = []

for epoch in range(epochs):
    print(f'Starting epoch {epoch + 1}/{epochs}')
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

# 计算并打印分类报告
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
    y_pred = torch.argmax(y_pred, dim=-1).cpu().numpy()
    y_true = y_true.cpu().numpy()
    cmap = 'Blues' if 'Train' in title else 'Oranges'
    plt.figure(figsize=(15, 10))
    for i in range(y_true.shape[1]):
        cm = confusion_matrix(y_true[:, i], y_pred[:, i])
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
                ax.text(c, r, f"{cm[r, c]}\n({cm_norm[r, c]*100:.1f}%)", ha='center', va='center',
                        color=('white' if cm_norm[r, c] >= 0.5 else 'black'), fontsize=9)
        plt.title(f'{title} - {target_columns[i]}')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label('Row proportion')

    plt.tight_layout()
    import os
    os.makedirs('../SVM', exist_ok=True)
    base = f'../SVM/{output_filename}'
    plt.savefig(f'{base}.svg', format='svg')
    plt.savefig(f'{base}.pdf', format='pdf')
    plt.show()

# 绘制训练集混沌矩阵并保存
plot_confusion_matrices(y_train, y_pred_train, 'Train Set', 'train_set_confusion_matrix')

# 绘制测试集混沌矩阵并保存
plot_confusion_matrices(y_test, y_pred_test, 'Test Set', 'test_set_confusion_matrix')

# 设置字体
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

# 定义Morandi色系
morandi_colors = ['#B0C4DE', '#F0E68C', '#E6A8D7', '#B0E0E6', '#D8BFD8', '#FFDAB9']


# 绘制多分类任务的ROC曲线，并计算AUC的95%置信区间
def plot_multiclass_roc_with_ci(y_true_train, y_pred_train, y_true_test, y_pred_test, title, target_column_index, output_filename):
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

    # Save path
    save_path = f'../SVM/{output_filename}'
    plt.savefig(f'{save_path}.svg', format='svg')
    plt.savefig(f'{save_path}.pdf', format='pdf')

    plt.show()

# 将张量转换为numpy数组用于绘图
y_train_np_plot = y_train.cpu().numpy()
y_test_np_plot = y_test.cpu().numpy()

# 绘制每个年份的ROC曲线并保存为SVG和PDF文件，包含AUC的95%置信区间
plot_multiclass_roc_with_ci(y_train_np_plot, y_pred_train, y_test_np_plot, y_pred_test, '2013 frailty', 0, '2013_frailty_roc')
plot_multiclass_roc_with_ci(y_train_np_plot, y_pred_train, y_test_np_plot, y_pred_test, '2015 frailty', 1, '2015_frailty_roc')
plot_multiclass_roc_with_ci(y_train_np_plot, y_pred_train, y_test_np_plot, y_pred_test, '2018 frailty', 2, '2018_frailty_roc')


# In[ ]:


import os
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, roc_curve, auc
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from lightgbm import LGBMClassifier  # 使用LightGBM模型
from imblearn.over_sampling import SMOTE
import optuna
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from itertools import cycle
from sklearn.preprocessing import label_binarize
from sklearn.utils import resample
import matplotlib

# 限制线程数量，避免OpenBLAS相关问题
os.environ['OMP_NUM_THREADS'] = '1'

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

X_resampled = X_resampled_list[0]
y_resampled = np.column_stack(y_resampled_list)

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

        # 任务特定层
        self.task_layers = nn.ModuleList([nn.Linear(input_dim, expert_hidden_units) for _ in range(num_tasks)])
        self.output_layers = nn.ModuleList([nn.Linear(expert_hidden_units, num_classes_per_task[i]) for i in range(num_tasks)])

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

# 定义用于评估每个折叠的函数
def calculate_classification_metrics(y_true, y_pred):
    y_pred = torch.argmax(y_pred, dim=-1).cpu().numpy()
    y_true = y_true.cpu().numpy()
    accuracy_list = []
    f1_list = []
    for i in range(y_true.shape[1]):
        acc = accuracy_score(y_true[:, i], y_pred[:, i])
        f1 = f1_score(y_true[:, i], y_pred[:, i], average='macro')
        accuracy_list.append(acc)
        f1_list.append(f1)
    return accuracy_list, f1_list

# 定义用于Optuna超参数优化的目标函数
def objective(trial):
    # Optuna调整的超参数
    num_experts = trial.suggest_int('num_experts', 4, 8)
    expert_hidden_units = trial.suggest_int('expert_hidden_units', 64, 256)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)

    # KFold交叉验证
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    cv_results = []

    for fold, (train_idx, test_idx) in enumerate(kf.split(X_resampled)):
        print(f'Fold {fold + 1}/10')

        X_train_np, X_test_np = X_resampled[train_idx], X_resampled[test_idx]
        y_train_np, y_test_np = y_resampled[train_idx], y_resampled[test_idx]

        # 对每个任务训练LightGBM并进行特征转换
        X_train_transformed_list = []
        X_test_transformed_list = []
        for i in range(y_train_np.shape[1]):
            lgbm_model = LGBMClassifier(n_estimators=100, random_state=42)
            lgbm_model.fit(X_train_np, y_train_np[:, i])
            X_train_proba = lgbm_model.predict_proba(X_train_np)
            X_test_proba = lgbm_model.predict_proba(X_test_np)
            if X_train_proba.ndim == 2 and X_train_proba.shape[1] == 2:
                X_train_proba = X_train_proba[:, 1].reshape(-1, 1)
                X_test_proba = X_test_proba[:, 1].reshape(-1, 1)
            X_train_transformed_list.append(X_train_proba)
            X_test_transformed_list.append(X_test_proba)

        X_train_transformed = np.hstack([X_train_np] + X_train_transformed_list)
        X_test_transformed = np.hstack([X_test_np] + X_test_transformed_list)
        input_dim = X_train_transformed.shape[1]

        # 转换为PyTorch tensors
        X_train = torch.tensor(X_train_transformed, dtype=torch.float32).to(device)
        X_test = torch.tensor(X_test_transformed, dtype=torch.float32).to(device)
        y_train = torch.tensor(y_train_np, dtype=torch.long).to(device)
        y_test = torch.tensor(y_test_np, dtype=torch.long).to(device)

        # 定义并训练MMoE模型
        num_classes_per_task = [len(np.unique(y_resampled[:, i])) for i in range(y_resampled.shape[1])]
        model = MMoE(
            num_tasks=len(target_columns),
            num_classes_per_task=num_classes_per_task,
            input_dim=input_dim,
            num_experts=num_experts,
            expert_hidden_units=expert_hidden_units
        ).to(device)

        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=0.1)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

        epochs = 100  # 使用较少的轮数进行超参数优化
        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            outputs = model(X_train)
            loss = 0
            task_weights = [1.0, 1.5, 1.5]  # 任务权重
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

        # 评估模型在当前折叠上的表现
        model.eval()
        with torch.no_grad():
            y_pred_test = model(X_test)

        accuracy, f1 = calculate_classification_metrics(y_test, y_pred_test)
        cv_results.append({'fold': fold + 1, 'accuracy': accuracy, 'f1': f1})

    # 计算平均损失
    mean_accuracy = np.mean([result['accuracy'] for result in cv_results], axis=0)
    return np.mean(mean_accuracy)

# 使用Optuna进行超参数优化
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=20)  # 设置较少的试验次数以加快搜索速度

# 最佳超参数
best_trial = study.best_trial
best_params = best_trial.params
print('Best parameters found by Optuna:', best_params)

# 使用最佳超参数训练最终模型
kf = KFold(n_splits=10, shuffle=True, random_state=42)
cv_results = []

# 训练最终模型并绘制ROC、AUC等
for fold, (train_idx, test_idx) in enumerate(kf.split(X_resampled)):
    print(f'Fold {fold + 1}/10')

    X_train_np, X_test_np = X_resampled[train_idx], X_resampled[test_idx]
    y_train_np, y_test_np = y_resampled[train_idx], y_resampled[test_idx]

    # LightGBM训练和特征转换
    X_train_transformed_list = []
    X_test_transformed_list = []
    for i in range(y_train_np.shape[1]):
        lgbm_model = LGBMClassifier(n_estimators=100, random_state=42)
        lgbm_model.fit(X_train_np, y_train_np[:, i])
        X_train_proba = lgbm_model.predict_proba(X_train_np)
        X_test_proba = lgbm_model.predict_proba(X_test_np)
        if X_train_proba.ndim == 2 and X_train_proba.shape[1] == 2:
            X_train_proba = X_train_proba[:, 1].reshape(-1, 1)
            X_test_proba = X_test_proba[:, 1].reshape(-1, 1)
        X_train_transformed_list.append(X_train_proba)
        X_test_transformed_list.append(X_test_proba)

    X_train_transformed = np.hstack([X_train_np] + X_train_transformed_list)
    X_test_transformed = np.hstack([X_test_np] + X_test_transformed_list)
    input_dim = X_train_transformed.shape[1]

    # 转换为PyTorch tensors
    X_train = torch.tensor(X_train_transformed, dtype=torch.float32).to(device)
    X_test = torch.tensor(X_test_transformed, dtype=torch.float32).to(device)
    y_train = torch.tensor(y_train_np, dtype=torch.long).to(device)
    y_test = torch.tensor(y_test_np, dtype=torch.long).to(device)

    # 使用最佳超参数训练MMoE
    num_classes_per_task = [len(np.unique(y_resampled[:, i])) for i in range(y_resampled.shape[1])]
    model = MMoE(
        num_tasks=len(target_columns),
        num_classes_per_task=num_classes_per_task,
        input_dim=input_dim,
        num_experts=best_params['num_experts'],
        expert_hidden_units=best_params['expert_hidden_units']
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=best_params['lr'], weight_decay=0.1)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    epochs = 200
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = 0
        task_weights = [1.0, 1.5, 1.5]  # 任务权重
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

    # 评估模型在当前折叠上的表现
    model.eval()
    with torch.no_grad():
        y_pred_train = model(X_train)
        y_pred_test = model(X_test)

    # 计算并打印分类报告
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
        y_pred = torch.argmax(y_pred, dim=-1).cpu().numpy()
        y_true = y_true.cpu().numpy()
        confusion_cmap = plt.cm.Reds
        plt.figure(figsize=(15, 10))

        for i in range(y_true.shape[1]):
            cm = confusion_matrix(y_true[:, i], y_pred[:, i])

        # Calculate proper vmax to avoid oversaturation and ensure consistency
        vmax = int(cm.max()) if cm.size else 1
        vmax = max(vmax, 1)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm)
            plt.subplot(2, 3, i + 1)
            disp.plot(
            cmap=confusion_cmap,
            ax=plt.gca(),
            colorbar=True,  # Enable colorbar for better visualization
            include_values=True,
            values_format='d',
            im_kw={'vmin': 0, 'vmax': vmax},  # Fixed color range
            text_kw={'color': 'black', 'fontsize': 10}  # Consistent black text
        )
            plt.title(f'{title} - {target_columns[i]}')
            plt.xlabel('Predicted')
            plt.ylabel('True')

        plt.tight_layout()

        # 保存为SVG文件
        save_path = f'../SVM/{output_filename}.svg'
        plt.savefig(save_path, format='svg')

        plt.show()

    plot_confusion_matrices(y_train, y_pred_train, 'Train Set', f'train_set_confusion_matrix_fold{fold+1}')
    plot_confusion_matrices(y_test, y_pred_test, 'Test Set', f'test_set_confusion_matrix_fold{fold+1}')

    # 设置字体
    matplotlib.rcParams['pdf.fonttype'] = 42
    matplotlib.rcParams['ps.fonttype'] = 42
    matplotlib.rcParams['font.family'] = 'DejaVu Sans'

    # 定义Morandi色系
    morandi_colors = ['#B0C4DE', '#F0E68C', '#E6A8D7', '#B0E0E6', '#D8BFD8', '#FFDAB9']

    # 绘制多分类任务的ROC曲线，并计算AUC的95%置信区间
    def plot_multiclass_roc_with_ci(y_true_train, y_pred_train, y_true_test, y_pred_test, title, target_column_index, output_filename):
        # Binarize labels
        y_true_train_bin = label_binarize(y_true_train[:, target_column_index], classes=np.unique(y_true_train[:, target_column_index]))
        y_true_test_bin = label_binarize(y_true_test[:, target_column_index], classes=np.unique(y_true_test[:, target_column_index]))

        n_classes = y_true_train_bin.shape[1]

        plt.figure(figsize=(10, 8))

        # Compute ROC curve and AUC for each class
        for i, color in zip(range(n_classes), cycle(morandi_colors)):
            y_pred_train_task = torch.softmax(y_pred_train[:, target_column_index, :], dim=1).cpu().numpy()[:, i]
            y_pred_test_task = torch.softmax(y_pred_test[:, target_column_index, :], dim=1).cpu().numpy()[:, i]

            # Train ROC curve and AUC
            fpr_train, tpr_train, _ = roc_curve(y_true_train_bin[:, i], y_pred_train_task)
            roc_auc_train = auc(fpr_train, tpr_train)

            # Test ROC curve and AUC
            fpr_test, tpr_test, _ = roc_curve(y_true_test_bin[:, i], y_pred_test_task)
            roc_auc_test = auc(fpr_test, tpr_test)

            # Plot train ROC curve
            plt.plot(fpr_train, tpr_train, color=color, lw=2, label=f'Train ROC (Class {i+1}) (area = {roc_auc_train:.2f})')

            # Plot test ROC curve
            plt.plot(fpr_test, tpr_test, color=color, lw=2, linestyle='--', label=f'Test ROC (Class {i+1}) (area = {roc_auc_test:.2f})')

        # Micro-ROC computation for both train and test
        y_pred_train_micro = torch.softmax(y_pred_train[:, target_column_index, :], dim=1).cpu().numpy().ravel()
        y_pred_test_micro = torch.softmax(y_pred_test[:, target_column_index, :], dim=1).cpu().numpy().ravel()
        y_true_train_micro = y_true_train_bin.ravel()
        y_true_test_micro = y_true_test_bin.ravel()

        fpr_train_micro, tpr_train_micro, _ = roc_curve(y_true_train_micro, y_pred_train_micro)
        roc_auc_train_micro = auc(fpr_train_micro, tpr_train_micro)

        fpr_test_micro, tpr_test_micro, _ = roc_curve(y_true_test_micro, y_pred_test_micro)
        roc_auc_test_micro = auc(fpr_test_micro, tpr_test_micro)

        # Plot micro-ROC curve for train
        plt.plot(fpr_train_micro, tpr_train_micro, color='#696969', linestyle='-', linewidth=2,
                 label=f'Micro-ROC (Train) (area = {roc_auc_train_micro:.2f})')

        # Plot micro-ROC curve for test
        plt.plot(fpr_test_micro, tpr_test_micro, color='#696969', linestyle='--', linewidth=2,
                 label=f'Micro-ROC (Test) (area = {roc_auc_test_micro:.2f})')

        # Plot reference line
        plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {title}')
        plt.legend(loc="lower right")

        # Save path
        save_path = f'../SVM/{output_filename}'
        plt.savefig(f'{save_path}.svg', format='svg')
        plt.savefig(f'{save_path}.pdf', format='pdf')

        plt.show()

    # 将张量转换为numpy数组用于绘图
    y_train_np_plot = y_train.cpu().numpy()
    y_test_np_plot = y_test.cpu().numpy()

    # 绘制每个年份的ROC曲线并保存为SVG和PDF文件，包含AUC的95%置信区间
    plot_multiclass_roc_with_ci(y_train_np_plot, y_pred_train, y_test_np_plot, y_pred_test, '2013 frailty', 0, '2013_frailty_roc')
    plot_multiclass_roc_with_ci(y_train_np_plot, y_pred_train, y_test_np_plot, y_pred_test, '2015 frailty', 1, '2015_frailty_roc')
    plot_multiclass_roc_with_ci(y_train_np_plot, y_pred_train, y_test_np_plot, y_pred_test, '2018 frailty', 2, '2018_frailty_roc')

# 输出交叉验证结果
print(f'Best trial: {best_trial}')


# In[1]:


import os
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, roc_curve, auc
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.svm import SVC  # 使用SVM模型
from imblearn.over_sampling import SMOTE
import optuna
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from itertools import cycle
from sklearn.preprocessing import label_binarize
from sklearn.utils import resample
import matplotlib

# 限制线程数量，避免OpenBLAS相关问题
os.environ['OMP_NUM_THREADS'] = '1'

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

X_resampled = X_resampled_list[0]
y_resampled = np.column_stack(y_resampled_list)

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

        # 任务特定层
        self.task_layers = nn.ModuleList([nn.Linear(input_dim, expert_hidden_units) for _ in range(num_tasks)])
        self.output_layers = nn.ModuleList([nn.Linear(expert_hidden_units, num_classes_per_task[i]) for i in range(num_tasks)])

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

# 定义用于评估每个折叠的函数
def calculate_classification_metrics(y_true, y_pred):
    y_pred = torch.argmax(y_pred, dim=-1).cpu().numpy()
    y_true = y_true.cpu().numpy()
    accuracy_list = []
    f1_list = []
    for i in range(y_true.shape[1]):
        acc = accuracy_score(y_true[:, i], y_pred[:, i])
        f1 = f1_score(y_true[:, i], y_pred[:, i], average='macro')
        accuracy_list.append(acc)
        f1_list.append(f1)
    return accuracy_list, f1_list

# 定义用于Optuna超参数优化的目标函数
def objective(trial):
    # Optuna调整的超参数
    num_experts = trial.suggest_int('num_experts', 4, 8)
    expert_hidden_units = trial.suggest_int('expert_hidden_units', 64, 256)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)

    # KFold交叉验证
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    cv_results = []

    for fold, (train_idx, test_idx) in enumerate(kf.split(X_resampled)):
        print(f'Fold {fold + 1}/10')

        X_train_np, X_test_np = X_resampled[train_idx], X_resampled[test_idx]
        y_train_np, y_test_np = y_resampled[train_idx], y_resampled[test_idx]

        # 对每个任务训练SVM并进行特征转换
        X_train_transformed_list = []
        X_test_transformed_list = []
        for i in range(y_train_np.shape[1]):
            svm_model = SVC(kernel='linear', probability=True, random_state=42)  # 使用线性核
            svm_model.fit(X_train_np, y_train_np[:, i])
            X_train_proba = svm_model.predict_proba(X_train_np)
            X_test_proba = svm_model.predict_proba(X_test_np)
            if X_train_proba.ndim == 2 and X_train_proba.shape[1] == 2:
                X_train_proba = X_train_proba[:, 1].reshape(-1, 1)
                X_test_proba = X_test_proba[:, 1].reshape(-1, 1)
            X_train_transformed_list.append(X_train_proba)
            X_test_transformed_list.append(X_test_proba)

        X_train_transformed = np.hstack([X_train_np] + X_train_transformed_list)
        X_test_transformed = np.hstack([X_test_np] + X_test_transformed_list)
        input_dim = X_train_transformed.shape[1]

        # 转换为PyTorch tensors
        X_train = torch.tensor(X_train_transformed, dtype=torch.float32).to(device)
        X_test = torch.tensor(X_test_transformed, dtype=torch.float32).to(device)
        y_train = torch.tensor(y_train_np, dtype=torch.long).to(device)
        y_test = torch.tensor(y_test_np, dtype=torch.long).to(device)

        # 定义并训练MMoE模型
        num_classes_per_task = [len(np.unique(y_resampled[:, i])) for i in range(y_resampled.shape[1])]
        model = MMoE(
            num_tasks=len(target_columns),
            num_classes_per_task=num_classes_per_task,
            input_dim=input_dim,
            num_experts=num_experts,
            expert_hidden_units=expert_hidden_units
        ).to(device)

        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=0.1)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

        epochs = 100  # 使用较少的轮数进行超参数优化
        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            outputs = model(X_train)
            loss = 0
            task_weights = [1.0, 1.5, 1.5]  # 任务权重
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

        # 评估模型在当前折叠上的表现
        model.eval()
        with torch.no_grad():
            y_pred_test = model(X_test)

        accuracy, f1 = calculate_classification_metrics(y_test, y_pred_test)
        cv_results.append({'fold': fold + 1, 'accuracy': accuracy, 'f1': f1})

    # 计算平均损失
    mean_accuracy = np.mean([result['accuracy'] for result in cv_results], axis=0)
    return np.mean(mean_accuracy)

# 使用Optuna进行超参数优化
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=20)  # 设置较少的试验次数以加快搜索速度

# 最佳超参数
best_trial = study.best_trial
best_params = best_trial.params
print('Best parameters found by Optuna:', best_params)

# 使用最佳超参数训练最终模型
kf = KFold(n_splits=10, shuffle=True, random_state=42)
cv_results = []

# 训练最终模型并绘制ROC、AUC等
for fold, (train_idx, test_idx) in enumerate(kf.split(X_resampled)):
    print(f'Fold {fold + 1}/10')

    X_train_np, X_test_np = X_resampled[train_idx], X_resampled[test_idx]
    y_train_np, y_test_np = y_resampled[train_idx], y_resampled[test_idx]

    # SVM训练和特征转换
    X_train_transformed_list = []
    X_test_transformed_list = []
    for i in range(y_train_np.shape[1]):
        svm_model = SVC(kernel='linear', probability=True, random_state=42)
        svm_model.fit(X_train_np, y_train_np[:, i])
        X_train_proba = svm_model.predict_proba(X_train_np)
        X_test_proba = svm_model.predict_proba(X_test_np)
        if X_train_proba.ndim == 2 and X_train_proba.shape[1] == 2:
            X_train_proba = X_train_proba[:, 1].reshape(-1, 1)
            X_test_proba = X_test_proba[:, 1].reshape(-1, 1)
        X_train_transformed_list.append(X_train_proba)
        X_test_transformed_list.append(X_test_proba)

    X_train_transformed = np.hstack([X_train_np] + X_train_transformed_list)
    X_test_transformed = np.hstack([X_test_np] + X_test_transformed_list)
    input_dim = X_train_transformed.shape[1]

    # 转换为PyTorch tensors
    X_train = torch.tensor(X_train_transformed, dtype=torch.float32).to(device)
    X_test = torch.tensor(X_test_transformed, dtype=torch.float32).to(device)
    y_train = torch.tensor(y_train_np, dtype=torch.long).to(device)
    y_test = torch.tensor(y_test_np, dtype=torch.long).to(device)

    # 使用最佳超参数训练MMoE
    num_classes_per_task = [len(np.unique(y_resampled[:, i])) for i in range(y_resampled.shape[1])]
    model = MMoE(
        num_tasks=len(target_columns),
        num_classes_per_task=num_classes_per_task,
        input_dim=input_dim,
        num_experts=best_params['num_experts'],
        expert_hidden_units=best_params['expert_hidden_units']
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=best_params['lr'], weight_decay=0.1)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    epochs = 200
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = 0
        task_weights = [1.0, 1.5, 1.5]  # 任务权重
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

    # 评估模型在当前折叠上的表现
    model.eval()
    with torch.no_grad():
        y_pred_train = model(X_train)
        y_pred_test = model(X_test)

    # 计算并打印分类报告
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
        y_pred = torch.argmax(y_pred, dim=-1).cpu().numpy()
        y_true = y_true.cpu().numpy()
        confusion_cmap = plt.cm.Reds
        plt.figure(figsize=(15, 10))

        for i in range(y_true.shape[1]):
            cm = confusion_matrix(y_true[:, i], y_pred[:, i])

        # Calculate proper vmax to avoid oversaturation and ensure consistency
        vmax = int(cm.max()) if cm.size else 1
        vmax = max(vmax, 1)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm)
            plt.subplot(2, 3, i + 1)
            disp.plot(
            cmap=confusion_cmap,
            ax=plt.gca(),
            colorbar=True,  # Enable colorbar for better visualization
            include_values=True,
            values_format='d',
            im_kw={'vmin': 0, 'vmax': vmax},  # Fixed color range
            text_kw={'color': 'black', 'fontsize': 10}  # Consistent black text
        )
            plt.title(f'{title} - {target_columns[i]}')
            plt.xlabel('Predicted')
            plt.ylabel('True')

        plt.tight_layout()

        # 保存为SVG文件
        save_path = f'../SVM/{output_filename}.svg'
        plt.savefig(save_path, format='svg')

        plt.show()

    plot_confusion_matrices(y_train, y_pred_train, 'Train Set', f'train_set_confusion_matrix_fold{fold+1}')
    plot_confusion_matrices(y_test, y_pred_test, 'Test Set', f'test_set_confusion_matrix_fold{fold+1}')

    # 设置字体
    matplotlib.rcParams['pdf.fonttype'] = 42
    matplotlib.rcParams['ps.fonttype'] = 42
    matplotlib.rcParams['font.family'] = 'DejaVu Sans'

    # 定义Morandi色系
    morandi_colors = ['#B0C4DE', '#F0E68C', '#E6A8D7', '#B0E0E6', '#D8BFD8', '#FFDAB9']

    # 绘制多分类任务的ROC曲线，并计算AUC的95%置信区间
    def plot_multiclass_roc_with_ci(y_true_train, y_pred_train, y_true_test, y_pred_test, title, target_column_index, output_filename):
        # Binarize labels
        y_true_train_bin = label_binarize(y_true_train[:, target_column_index], classes=np.unique(y_true_train[:, target_column_index]))
        y_true_test_bin = label_binarize(y_true_test[:, target_column_index], classes=np.unique(y_true_test[:, target_column_index]))

        n_classes = y_true_train_bin.shape[1]

        plt.figure(figsize=(10, 8))

        # Compute ROC curve and AUC for each class
        for i, color in zip(range(n_classes), cycle(morandi_colors)):
            y_pred_train_task = torch.softmax(y_pred_train[:, target_column_index, :], dim=1).cpu().numpy()[:, i]
            y_pred_test_task = torch.softmax(y_pred_test[:, target_column_index, :], dim=1).cpu().numpy()[:, i]

            # Train ROC curve and AUC
            fpr_train, tpr_train, _ = roc_curve(y_true_train_bin[:, i], y_pred_train_task)
            roc_auc_train = auc(fpr_train, tpr_train)

            # Test ROC curve and AUC
            fpr_test, tpr_test, _ = roc_curve(y_true_test_bin[:, i], y_pred_test_task)
            roc_auc_test = auc(fpr_test, tpr_test)

            # Plot train ROC curve
            plt.plot(fpr_train, tpr_train, color=color, lw=2, label=f'Train ROC (Class {i+1}) (area = {roc_auc_train:.2f})')

            # Plot test ROC curve
            plt.plot(fpr_test, tpr_test, color=color, lw=2, linestyle='--', label=f'Test ROC (Class {i+1}) (area = {roc_auc_test:.2f})')

        # Micro-ROC computation for both train and test
        y_pred_train_micro = torch.softmax(y_pred_train[:, target_column_index, :], dim=1).cpu().numpy().ravel()
        y_pred_test_micro = torch.softmax(y_pred_test[:, target_column_index, :], dim=1).cpu().numpy().ravel()
        y_true_train_micro = y_true_train_bin.ravel()
        y_true_test_micro = y_true_test_bin.ravel()

        fpr_train_micro, tpr_train_micro, _ = roc_curve(y_true_train_micro, y_pred_train_micro)
        roc_auc_train_micro = auc(fpr_train_micro, tpr_train_micro)

        fpr_test_micro, tpr_test_micro, _ = roc_curve(y_true_test_micro, y_pred_test_micro)
        roc_auc_test_micro = auc(fpr_test_micro, tpr_test_micro)

        # Plot micro-ROC curve for train
        plt.plot(fpr_train_micro, tpr_train_micro, color='#696969', linestyle='-', linewidth=2,
                 label=f'Micro-ROC (Train) (area = {roc_auc_train_micro:.2f})')

        # Plot micro-ROC curve for test
        plt.plot(fpr_test_micro, tpr_test_micro, color='#696969', linestyle='--', linewidth=2,
                 label=f'Micro-ROC (Test) (area = {roc_auc_test_micro:.2f})')

        # Plot reference line
        plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {title}')
        plt.legend(loc="lower right")

        # Save path
        save_path = f'../SVM/{output_filename}'
        plt.savefig(f'{save_path}.svg', format='svg')
        plt.savefig(f'{save_path}.pdf', format='pdf')

        plt.show()

    # 将张量转换为numpy数组用于绘图
    y_train_np_plot = y_train.cpu().numpy()
    y_test_np_plot = y_test.cpu().numpy()

    # 绘制每个年份的ROC曲线并保存为SVG和PDF文件，包含AUC的95%置信区间
    plot_multiclass_roc_with_ci(y_train_np_plot, y_pred_train, y_test_np_plot, y_pred_test, '2013 frailty', 0, '2013_frailty_roc')
    plot_multiclass_roc_with_ci(y_train_np_plot, y_pred_train, y_test_np_plot, y_pred_test, '2015 frailty', 1, '2015_frailty_roc')
    plot_multiclass_roc_with_ci(y_train_np_plot, y_pred_train, y_test_np_plot, y_pred_test, '2018 frailty', 2, '2018_frailty_roc')

# 输出交叉验证结果
print(f'Best trial: {best_trial}')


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
