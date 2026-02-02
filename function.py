import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision.models as models
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score
import copy
import warnings
import random

# 导入超参数与数据配置
from HYPERPARAMETERS import DEVICE, HYPERPARAMETERS, SEED
from data import A_PRIVILEGED, A_UNPRIVILEGED, SENSITIVE_COLUMN

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. 模型定义：适配图像任务的 ResNet-18
# ==============================================================================
class CelebAResNet(nn.Module):
    """
    针对 CelebA (64x64) 图像任务优化的 ResNet-18。
    """
    def __init__(self, num_features=None, num_classes=2, seed=123):
        # num_features 参数保留以维持与旧代码的兼容性
        super(CelebAResNet, self).__init__()
        torch.manual_seed(seed)
        
        # 加载基础 ResNet-18
        self.resnet = models.resnet18(weights=None)
        
        # 适配 64x64 输入：修改第一层卷积并移除最大池化
        self.resnet.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.resnet.maxpool = nn.Identity() 
        
        # 修改输出全连接层为 2 分类
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        return self.resnet(x)

# ==============================================================================
# 2. 公平性指标计算 (AEOD & ASPD)
# ==============================================================================
def compute_fairness_metrics(y_true, y_pred, sensitive_features):
    """
    计算公平性指标：SPD (统计规律差异) 和 EOD (均等机会差异)。
    """
    # 转换为 numpy 确保计算一致性
    privileged_group = (sensitive_features == A_PRIVILEGED)
    unprivileged_group = (sensitive_features == A_UNPRIVILEGED)

    # TPR 计算 (用于 EOD)
    TPR_privileged = (
        np.sum((y_pred == 1) & (y_true == 1) & privileged_group) / np.sum((y_true == 1) & privileged_group)
        if np.sum((y_true == 1) & privileged_group) > 0 else 0)
    
    TPR_unprivileged = (
        np.sum((y_pred == 1) & (y_true == 1) & unprivileged_group) / np.sum((y_true == 1) & unprivileged_group)
        if np.sum((y_true == 1) & unprivileged_group) > 0 else 0)
    
    EOD = TPR_unprivileged - TPR_privileged

    # 正类预测率计算 (用于 SPD)
    SPD_privileged = (
        np.sum((y_pred == 1) & privileged_group) / np.sum(privileged_group)
        if np.sum(privileged_group) > 0 else 0)
    
    SPD_unprivileged = (
        np.sum((y_pred == 1) & unprivileged_group) / np.sum(unprivileged_group)
        if np.sum(unprivileged_group) > 0 else 0)
    
    SPD = SPD_unprivileged - SPD_privileged

    return {
        "SPD": SPD, 
        "EOD": EOD, 
        "TPR_privileged": TPR_privileged, 
        "TPR_unprivileged": TPR_unprivileged
    }

# ==============================================================================
# 3. 测试推理函数
# ==============================================================================
def test_inference_modified(global_model, test_loader, model_class):
    """
    测试图像分类性能并返回分群统计。
    """
    global_model.eval()
    y_true, y_pred, sex_values = [], [], []
    loss_total = 0.0
    criteria = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in test_loader:
            # 数据解包：X_batch, y_batch, sex_batch
            X_batch, y_batch, sex_batch = batch
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            logits = global_model(X_batch)
            loss = criteria(logits, y_batch).item()
            loss_total += loss * X_batch.size(0)

            preds = torch.argmax(logits, dim=1)
            
            y_pred.extend(preds.cpu().numpy())
            y_true.extend(y_batch.cpu().numpy())
            sex_values.extend(sex_batch.cpu().numpy())

    loss_test = loss_total / len(y_true) if len(y_true) > 0 else 0.0
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    sex_values = np.array(sex_values)

    fairness_metrics = compute_fairness_metrics(y_true, y_pred, sex_values)

    # 计算分群统计 (X: 敏感属性, Y: 真实标签)
    per_category = {
        '(X+,Y+)': {'total': 0, 'correct': 0},
        '(X+,Y-)': {'total': 0, 'correct': 0},
        '(X-,Y+)': {'total': 0, 'correct': 0},
        '(X-,Y-)': {'total': 0, 'correct': 0}
    }

    for i in range(len(y_true)):
        s, y, p = sex_values[i], y_true[i], y_pred[i]
        cat_key = f"(X{'+' if s==1 else '-'},Y{'+' if y==1 else '-'})"
        per_category[cat_key]['total'] += 1
        if p == y:
            per_category[cat_key]['correct'] += 1

    return loss_test, accuracy_score(y_true, y_pred), fairness_metrics, per_category

# ==============================================================================
# 4. 公平性重加权 (Reweighing) 逻辑
# ==============================================================================
def compute_reweighing_weights(train_df, sensitive_column, class_column):
    """
    计算全局重加权权重，缓解训练集中潜在的偏见。
    """
    total = len(train_df)
    P_S = train_df[sensitive_column].value_counts(normalize=True).to_dict()
    P_C = train_df[class_column].value_counts(normalize=True).to_dict()
    
    P_exp = {}
    for s in train_df[sensitive_column].unique():
        for c in train_df[class_column].unique():
            P_exp[(s, c)] = P_S.get(s, 0) * P_C.get(c, 0)
            
    P_obs = {}
    for (s, c), count in train_df.groupby([sensitive_column, class_column]).size().items():
        P_obs[(s, c)] = count / total

    weights = {}
    for key in P_exp:
        obs = P_obs.get(key, 0)
        weights[key] = P_exp[key] / obs if obs > 0 else 1.0
    return weights

def assign_sample_weights_to_clients(clients_data, weights, sensitive_column, class_column='income'):
    """
    为客户端的图像样本分配计算好的 RW 权重。
    """
    for client_id, client_data in clients_data.items():
        s = client_data['sensitive']
        c = client_data['y'].cpu().numpy()
        client_weights = np.array([weights.get((s_i, c_i), 1.0) for s_i, c_i in zip(s, c)])
        clients_data[client_id]["sample_weights"] = client_weights

# ==============================================================================
# 5. 权重聚合与损失函数
# ==============================================================================
def weighted_average_weights(w, nc, n):
    """
    FedAvg 权重聚合逻辑。
    """
    w_avg = copy.deepcopy(w[0])
    for key in w_avg.keys():
        w_avg[key] *= nc[0]
        
    for i in range(1, len(w)):
        for key in w_avg.keys():
            w_avg[key] += w[i][key] * nc[i]
        
    for key in w_avg.keys(): 
        w_avg[key] = torch.div(w_avg[key], n)
    return w_avg

def weighted_loss(logits, targets, weights, mean=True):
    """
    带样本权重的交叉熵损失，用于公平性 RW 训练。
    """
    acc_loss = F.cross_entropy(logits, targets, reduction='none')
    if mean:
        weights_sum = weights.sum().item()
        acc_loss = torch.sum(acc_loss * weights / weights_sum)
    else:
        acc_loss = torch.sum(acc_loss * weights)
    return acc_loss