# run_celeba_table.py - CelebA 图像任务完整实验脚本
"""
本脚本在 IID 数据分布下，测试 5 种算法在 5 种攻击场景下的性能
算法: FedAvg, FairFed, FLTrust, FairGuard, GuardFed
攻击: Benign, F Flip, FOE, S-DFA, Sp-DFA
恶意客户端数量: 4 (固定)
输出: LaTeX 格式的完整对比表格
"""

import torch
import numpy as np
import pandas as pd
from datetime import datetime
import copy

# ============================================================================
# 1. 导入基础配置和数据
# ============================================================================
from HYPERPARAMETERS import HYPERPARAMETERS, DEVICE, SEED
from data import (
    X_train_tensor, y_train_tensor, sex_train_tensor,
    X_test_tensor, y_test_tensor, sex_test_tensor,
    test_loader, train_df, test_df, NUM_CLIENTS,
    create_client_data_dict, A_PRIVILEGED, A_UNPRIVILEGED
)
from function import (
    compute_reweighing_weights,
    assign_sample_weights_to_clients,
    test_inference_modified
)

# ============================================================================
# 2. 导入算法框架
# ============================================================================
from FedAvg import Server as FedAvgServer, Client as FedAvgClient
from FLTrust import Server as FLTrustServer
from FairG import FairG
from FairCosG import FairCosG

# ============================================================================
# 3. 定义 ResNet-18 模型（适配 CelebA 图像任务）
# ============================================================================
import torch.nn as nn
import torchvision.models as models

class CelebAResNet(nn.Module):
    """基于 ResNet-18 的二分类模型，适配 CelebA Smiling 任务"""
    def __init__(self, num_classes=2, pretrained=False):
        super(CelebAResNet, self).__init__()
        # 加载预训练的 ResNet-18
        self.resnet = models.resnet18(pretrained=pretrained)
        # 替换最后的全连接层以适配二分类任务
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_ftrs, num_classes)
    
    def forward(self, x):
        return self.resnet(x)

# ============================================================================
# 4. 自定义客户端类（支持图像数据中毒）
# ============================================================================
class CelebAClient(FedAvgClient):
    """适配 CelebA 图像任务的客户端，支持属性/标签翻转和权重攻击"""
    
    def poison_data(self):
        """执行数据中毒（翻转敏感属性或标签）"""
        if self.attack_form in ["attack_fair_1", "attack_super_mixed"]:
            # 翻转 Smiling 标签
            self.y = 1 - self.y
        
        if self.attack_form in ["attack_fair_2", "attack_super_mixed"]:
            # 翻转 Male 属性
            self.sensitive_features = 1 - self.sensitive_features
    
    def local_train_fedavg(self, global_model):
        """本地训练并可选应用权重攻击"""
        weights, loss = super().local_train_fedavg(global_model)
        
        # FOE 攻击或混合攻击：权重缩放
        if self.is_malicious and self.attack_form in ["attack_acc_0.5", "attack_super_mixed"]:
            for k in weights:
                weights[k] *= -0.5  # FOE 攻击倍率
        
        return weights, loss

# ============================================================================
# 5. 实验配置
# ============================================================================
NUM_MALICIOUS = 4  # 固定 4 个恶意客户端
GLOBAL_ROUNDS = 50  # 全局训练轮数
IID_ALPHA = 100.0  # IID 分布参数

# 算法列表（按论文顺序）
ALGORITHMS = ['FedAvg', 'FairFed', 'FLTrust', 'FairGuard', 'GuardFed']

# 攻击场景映射
ATTACK_SCENARIOS = {
    'Benign': 'no_attack',
    'F Flip': 'attack_fair_2',     # 属性翻转
    'FOE': 'attack_acc_0.5',       # 权重缩放
    'S-DFA': 'attack_super_mixed',  # 同步双面攻击
    'Sp-DFA': 'attack_mixed'        # 分裂双面攻击（需特殊处理）
}

# ============================================================================
# 6. 核心实验函数
# ============================================================================
def run_single_experiment(algo_name, attack_type, iid_alpha=100.0):
    """
    运行单次实验
    
    参数:
        algo_name: 算法名称 (FedAvg, FairFed, etc.)
        attack_type: 攻击类型 (Benign, F Flip, etc.)
        iid_alpha: Dirichlet 参数（100.0 = IID）
    
    返回:
        dict: {ACC, AEOD, ASPD}
    """
    print(f"\n{'='*60}")
    print(f"算法: {algo_name} | 攻击: {attack_type} | 分布: IID")
    print(f"{'='*60}")
    
    # 生成 IID 客户端数据
    client_data = create_client_data_dict(
        X_train_tensor, y_train_tensor, sex_train_tensor,
        NUM_CLIENTS, iid_alpha
    )
    
    # 计算重加权权重
    rw_weights = compute_reweighing_weights(train_df, "sex", "income")
    assign_sample_weights_to_clients(client_data, rw_weights, "sex", "income")
    
    # 初始化全局模型
    global_model = CelebAResNet(num_classes=2).to(DEVICE)
    
    # 创建客户端列表
    clients = []
    attack_mode = ATTACK_SCENARIOS[attack_type]
    
    for i in range(NUM_CLIENTS):
        c_data = client_data[i]
        
        # Sp-DFA 特殊处理：前 2 个客户端做属性翻转，后 2 个做权重攻击
        if attack_type == 'Sp-DFA':
            if i < 2:
                actual_attack = 'attack_fair_2'
            elif i < 4:
                actual_attack = 'attack_acc_0.5'
            else:
                actual_attack = 'no_attack'
        else:
            actual_attack = attack_mode
        
        client = CelebAClient(
            client_id=i,
            data_dict=c_data,
            sensitive_features=c_data["sensitive"],
            batch_size=HYPERPARAMETERS['BATCH_SIZE'],
            learning_rate=1e-3,  # 图像任务学习率
            model_class=CelebAResNet,
            sample_weights=c_data.get("sample_weights"),
            attack_form=actual_attack
        )
        
        # 标记恶意客户端
        client.is_malicious = (i < NUM_MALICIOUS)
        clients.append(client)
    
    # 配置防御机制
    fairg = None
    faircosg = None
    
    if algo_name == 'FairGuard':
        fairg = FairG(R=HYPERPARAMETERS.get('R', 1000))
    
    if algo_name == 'GuardFed':
        # 准备服务器参考数据集（5% 训练数据）
        server_ref_df = train_df.sample(frac=0.05, random_state=SEED)
        faircosg = FairCosG(
            server_data=server_ref_df,
            lambda_param=HYPERPARAMETERS.get('FAIRCOSG_LAMBDA_VALUES', [20])[0]
        )
    
    # 算法映射到内部名称
    algo_mapping = {
        'FedAvg': 'FedAvg_RW',
        'FairFed': 'FairFed_RW',
        'FLTrust': 'FLTrust_RW',
        'FairGuard': 'FedAvg_RW_FairG',
        'GuardFed': 'FedAvg_RW_FairCosG'
    }
    
    internal_algo = algo_mapping[algo_name]
    
    # 创建服务器
    if algo_name == 'FLTrust':
        server = FLTrustServer(
            global_model, clients, internal_algo,
            HYPERPARAMETERS, fairg=fairg, faircosg=faircosg
        )
    else:
        server = FedAvgServer(
            global_model, clients, internal_algo,
            HYPERPARAMETERS, fairg=fairg, faircosg=faircosg
        )
    
    # 训练循环
    metrics_history = {'ACC': [], 'AEOD': [], 'ASPD': []}
    
    for round_idx in range(GLOBAL_ROUNDS):
        acc, eod, spd, _, _ = server.run_round(
            round_idx, test_df, None, CelebAResNet
        )
        
        # 记录最后 5 轮的平均值
        if round_idx >= (GLOBAL_ROUNDS - 5):
            metrics_history['ACC'].append(acc)
            metrics_history['AEOD'].append(abs(eod))
            metrics_history['ASPD'].append(abs(spd))
        
        if (round_idx + 1) % 10 == 0:
            print(f"Round {round_idx+1}/{GLOBAL_ROUNDS} | "
                  f"ACC: {acc:.4f} | AEOD: {abs(eod):.4f} | ASPD: {abs(spd):.4f}")
    
    # 返回最后 5 轮的平均值
    final_metrics = {
        'ACC': np.mean(metrics_history['ACC']),
        'AEOD': np.mean(metrics_history['AEOD']),
        'ASPD': np.mean(metrics_history['ASPD'])
    }
    
    print(f"\n最终结果: ACC={final_metrics['ACC']:.4f}, "
          f"AEOD={final_metrics['AEOD']:.4f}, ASPD={final_metrics['ASPD']:.4f}")
    
    return final_metrics

# ============================================================================
# 7. 主实验循环
# ============================================================================
def run_full_table_experiment():
    """运行完整的表格实验"""
    
    print("\n" + "="*80)
    print("开始 CelebA 图像任务完整实验")
    print(f"数据分布: IID (α={IID_ALPHA})")
    print(f"恶意客户端数量: {NUM_MALICIOUS}")
    print(f"全局训练轮数: {GLOBAL_ROUNDS}")
    print("="*80 + "\n")
    
    # 初始化结果矩阵
    results = {
        algo: {
            attack: {'ACC': 0, 'AEOD': 0, 'ASPD': 0}
            for attack in ATTACK_SCENARIOS.keys()
        }
        for algo in ALGORITHMS
    }
    
    # 运行所有实验组合
    for algo in ALGORITHMS:
        for attack in ATTACK_SCENARIOS.keys():
            try:
                metrics = run_single_experiment(algo, attack, IID_ALPHA)
                results[algo][attack] = metrics
            except Exception as e:
                print(f"\n[错误] {algo} + {attack} 实验失败: {str(e)}")
                results[algo][attack] = {'ACC': 0, 'AEOD': 999, 'ASPD': 999}
    
    return results

# ============================================================================
# 8. LaTeX 表格生成
# ============================================================================
def generate_latex_table(results, threshold=60.0):
    """
    生成 LaTeX 格式的对比表格
    
    参数:
        results: 实验结果字典
        threshold: 准确率阈值（低于此值的公平性指标会被标记）
    """
    print("\n" + "="*80)
    print("LaTeX 表格（CelebA IID 条件）")
    print("="*80 + "\n")
    
    # 表头
    print("\\begin{table*}[t]")
    print("\\centering")
    print("\\caption{CelebA IID 条件下的算法对比（4 个恶意客户端）}")
    print("\\begin{tabular}{l|l|ccccc}")
    print("\\hline")
    print("\\textbf{算法} & \\textbf{指标} & Benign & F Flip & FOE & S-DFA & Sp-DFA \\\\")
    print("\\hline")
    
    # 生成表格内容
    for algo in ALGORITHMS:
        for idx, metric in enumerate(['ACC', 'AEOD', 'ASPD']):
            # 第一个指标时显示算法名称
            algo_name = algo if idx == 0 else ""
            row = f"{algo_name} & {metric}"
            
            for attack in ['Benign', 'F Flip', 'FOE', 'S-DFA', 'Sp-DFA']:
                value = results[algo][attack][metric]
                acc = results[algo][attack]['ACC']
                
                # 格式化输出
                if metric == 'ACC':
                    formatted = f"{value*100:.2f}"
                else:
                    # 公平性指标：如果准确率低于阈值，添加下划线标记
                    if acc < threshold / 100:
                        formatted = f"\\underline{{{value:.3f}}}"
                    else:
                        formatted = f"{value:.3f}"
                
                row += f" & {formatted}"
            
            print(row + " \\\\")
        
        print("\\hline")
    
    print("\\end{tabular}")
    print("\\end{table*}")
    
    # 生成 Markdown 格式（便于阅读）
    print("\n" + "="*80)
    print("Markdown 格式（便于阅读）")
    print("="*80 + "\n")
    
    print("| 算法 | 指标 | Benign | F Flip | FOE | S-DFA | Sp-DFA |")
    print("|------|------|--------|--------|-----|-------|--------|")
    
    for algo in ALGORITHMS:
        for metric in ['ACC', 'AEOD', 'ASPD']:
            row = f"| {algo} | {metric} "
            for attack in ['Benign', 'F Flip', 'FOE', 'S-DFA', 'Sp-DFA']:
                value = results[algo][attack][metric]
                if metric == 'ACC':
                    row += f"| {value*100:.2f}% "
                else:
                    row += f"| {value:.3f} "
            print(row + "|")

# ============================================================================
# 9. 主函数
# ============================================================================
if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    
    # 运行完整实验
    print(f"\n实验开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    final_results = run_full_table_experiment()
    
    # 生成表格
    generate_latex_table(final_results, threshold=60.0)
    
    print(f"\n实验结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n实验完成！")