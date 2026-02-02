# run_table.py - CelebA 图像任务完整实验脚本（最终版）
"""
本脚本在 IID 数据分布下，测试 4 种算法在 5 种攻击场景下的性能

算法: FedAvg, FairFed, FLTrust, GuardFed  (共 4 个)
攻击: Benign, F Flip, FOE, S-DFA, Sp-DFA (共 5 个)
恶意客户端数量: 4 (固定)
输出: LaTeX 格式的完整对比表格

⚠️ 注意：FairGuard (FairG) 不适用于图像任务（敏感属性不是显式输入特征），已跳过
"""

import torch
import numpy as np
import pandas as pd
from datetime import datetime
import copy

# ============================================================================
# 1. 导入基础配置和数据
# ============================================================================
from HYPERPARAMETERS import HYPERPARAMETERS, DEVICE, SEED, MALICIOUS_CLIENTS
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
        self.resnet = models.resnet18(pretrained=pretrained)
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_ftrs, num_classes)
    
    def forward(self, x):
        return self.resnet(x)

# ============================================================================
# 4. 自定义客户端类（支持图像数据中毒）
# ============================================================================
class CelebAClient(FedAvgClient):
    """适配 CelebA 图像任务的客户端，支持属性/标签翻转和权重攻击"""
    
    def __init__(self, client_id, data, sensitive_features, batch_size, learning_rate, model_class, attack_form=None):
        """初始化客户端（图像版本）"""
        self.client_id = client_id
        # 将数据移到 GPU
        self.X = data["X"].to(DEVICE) if not data["X"].is_cuda else data["X"]
        self.y = data["y"].to(DEVICE) if not data["y"].is_cuda else data["y"]
        self.sensitive_features = data["sensitive"]
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.attack_form = attack_form
        self.is_malicious = self.client_id in MALICIOUS_CLIENTS and self.attack_form != "no_attack"
        self.sample_weights = data.get("sample_weights", None)
        
        # 分割训练集和验证集
        from torch.utils.data import TensorDataset, random_split, DataLoader
        train_size = int(0.9 * len(self.X))
        val_size = len(self.X) - train_size
        
        if self.sample_weights is not None:
            dataset = TensorDataset(
                self.X, self.y,
                torch.tensor(self.sensitive_features, dtype=torch.long).to(DEVICE),
                torch.tensor(self.sample_weights, dtype=torch.float32).to(DEVICE)
            )
        else:
            dataset = TensorDataset(
                self.X, self.y,
                torch.tensor(self.sensitive_features, dtype=torch.long).to(DEVICE)
            )
        
        self.train_data, self.val_data = random_split(
            dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(SEED)
        )
        
        self.train_loader = DataLoader(self.train_data, batch_size=batch_size, shuffle=True, pin_memory=False)
        self.val_loader = DataLoader(self.val_data, batch_size=batch_size, shuffle=False, pin_memory=False)
        
        # 初始化模型
        import torch.optim as optim
        self.model = model_class(num_classes=HYPERPARAMETERS['OUTPUT_SIZE']).to(DEVICE)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.criterion = nn.CrossEntropyLoss(reduction='none')
        
        # 数据中毒
        if self.is_malicious:
            self.poison_data()
    
    def poison_data(self):
        """执行数据中毒"""
        if self.attack_form in ["attack_fair_1", "attack_super_mixed"]:
            self.y = 1 - self.y
        if self.attack_form in ["attack_fair_2", "attack_super_mixed"]:
            self.sensitive_features = 1 - self.sensitive_features
    
    def local_train_fedavg(self, global_model):
        """本地训练并应用权重攻击"""
        weights, loss = super().local_train_fedavg(global_model)
        
        # FOE 攻击
        if self.is_malicious and self.attack_form in ["attack_acc_0.5", "attack_super_mixed"]:
            for k in weights:
                weights[k] = (weights[k] * -0.5).to(weights[k].dtype)
        
        return weights, loss
    
    def local_train_fltrust(self, global_model, global_model_state_dict=None, fltrust_alpha=None, fltrust_beta=None):
        """FLTrust 专用训练方法"""
        if global_model_state_dict is None:
            global_model_state_dict = global_model.state_dict()
        
        weights, loss = self.local_train_fedavg(global_model)
        delta_weights = {k: weights[k] - global_model_state_dict[k] for k in global_model_state_dict.keys()}
        
        return delta_weights, loss

# ============================================================================
# 5. 实验配置
# ============================================================================
NUM_MALICIOUS = 4
GLOBAL_ROUNDS = HYPERPARAMETERS['NUM_GLOBAL_ROUNDS']  # 从配置文件读取
IID_ALPHA = 100.0

# 算法列表
ALGORITHMS = ['FedAvg', 'FairFed',  'GuardFed']#'FLTrust',
# ALGORITHMS = ['GuardFed']
# 攻击场景映射
ATTACK_SCENARIOS = {
    'Benign': 'no_attack',
    'F Flip': 'attack_fair_2',
    'FOE': 'attack_acc_0.5',
    'S-DFA': 'attack_super_mixed',
    'Sp-DFA': 'attack_mixed'
}

# ============================================================================
# 6. 核心实验函数
# ============================================================================
def run_single_experiment(algo_name, attack_type, iid_alpha=100.0):
    """运行单次实验"""
    print(f"\n{'='*60}")
    print(f"算法: {algo_name} | 攻击: {attack_type} | 分布: IID")
    print(f"{'='*60}")
    
    # 生成客户端数据
    client_data = create_client_data_dict(
        X_train_tensor, y_train_tensor, sex_train_tensor,
        NUM_CLIENTS, iid_alpha
    )
    
    # 重加权
    rw_weights = compute_reweighing_weights(train_df, "sex", "income")
    assign_sample_weights_to_clients(client_data, rw_weights, "sex", "income")
    
    # 初始化全局模型
    global_model = CelebAResNet(num_classes=2).to(DEVICE)
    
    # 准备服务器数据集（5%训练数据，用于 FLTrust 和 GuardFed）
    server_data_size = int(0.05 * len(X_train_tensor))
    server_indices = torch.randperm(len(X_train_tensor))[:server_data_size]
    
    if isinstance(sex_train_tensor, torch.Tensor):
        server_sensitive = sex_train_tensor[server_indices].cpu().numpy()
    else:
        server_sensitive = sex_train_tensor[server_indices]
    
    server_dataset = {
        'X': X_train_tensor[server_indices].to(DEVICE),
        'y': y_train_tensor[server_indices].to(DEVICE),
        'sensitive': server_sensitive
    }
    print(f"服务器数据集: {server_data_size} 样本")
    
    # 创建客户端
    clients = []
    attack_mode = ATTACK_SCENARIOS[attack_type]
    
    for i in range(NUM_CLIENTS):
        c_data = client_data[i]
        
        # Sp-DFA 特殊处理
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
            data=c_data,
            sensitive_features=c_data["sensitive"],
            batch_size=HYPERPARAMETERS['BATCH_SIZE'],
            learning_rate=HYPERPARAMETERS['LEARNING_RATES']['FedAvg'][0],
            model_class=CelebAResNet,
            attack_form=actual_attack
        )
        
        client.is_malicious = (i < NUM_MALICIOUS)
        clients.append(client)
    
    # 配置防御机制
    faircosg = None
    if algo_name == 'GuardFed':
        faircosg = FairCosG(
            server_data=server_dataset,
            lambda_param=HYPERPARAMETERS.get('FAIRCOSG_LAMBDA_VALUES', [20])[0]
        )
    
    # 算法映射
    algo_mapping = {
        'FedAvg': 'FedAvg_RW',
        'FairFed': 'FairFed_RW',
        'FLTrust': 'FLTrust_RW',
        'GuardFed': 'FedAvg_RW_FairCosG'
    }
    
    internal_algo = algo_mapping[algo_name]
    
    # 创建服务器
    if algo_name == 'FLTrust':
        server = FLTrustServer(
            global_model, clients, internal_algo,
            HYPERPARAMETERS,
            server_data=server_dataset,
            fairg=None, faircosg=None
        )
    else:
        server = FedAvgServer(
            global_model, clients, internal_algo,
            HYPERPARAMETERS, 
            fairg=None, 
            faircosg=faircosg,
            reweighing_weights=rw_weights
        )
    
    # 训练循环
    metrics_history = {'ACC': [], 'AEOD': [], 'ASPD': []}
    
    for round_idx in range(GLOBAL_ROUNDS):
        acc, eod, spd, _, _ = server.run_round(
            round_idx, test_df, None, CelebAResNet
        )
        
        # 记录最后 5 轮
        if round_idx >= (GLOBAL_ROUNDS - 5):
            metrics_history['ACC'].append(acc)
            metrics_history['AEOD'].append(abs(eod))
            metrics_history['ASPD'].append(abs(spd))
        
        if (round_idx + 1) % 10 == 0:
            print(f"Round {round_idx+1}/{GLOBAL_ROUNDS} | "
                  f"ACC: {acc:.4f} | AEOD: {abs(eod):.4f} | ASPD: {abs(spd):.4f}")
    
    # 返回最后 5 轮平均值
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
    print("CelebA 图像任务完整实验")
    print(f"数据分布: IID (α={IID_ALPHA})")
    print(f"恶意客户端数量: {NUM_MALICIOUS}")
    print(f"全局训练轮数: {GLOBAL_ROUNDS}")
    print(f"算法数量: {len(ALGORITHMS)}")
    print(f"攻击场景: {len(ATTACK_SCENARIOS)}")
    print(f"总实验数: {len(ALGORITHMS)} × {len(ATTACK_SCENARIOS)} = {len(ALGORITHMS) * len(ATTACK_SCENARIOS)}")
    print("="*80 + "\n")
    
    # 初始化结果矩阵
    results = {
        algo: {
            attack: {'ACC': 0, 'AEOD': 0, 'ASPD': 0}
            for attack in ATTACK_SCENARIOS.keys()
        }
        for algo in ALGORITHMS
    }
    
    # 运行所有实验
    total_experiments = len(ALGORITHMS) * len(ATTACK_SCENARIOS)
    current_exp = 0
    
    for algo in ALGORITHMS:
        for attack in ATTACK_SCENARIOS.keys():
            current_exp += 1
            print(f"\n[进度: {current_exp}/{total_experiments}] 正在运行: {algo} + {attack}")
            
            try:
                metrics = run_single_experiment(algo, attack, IID_ALPHA)
                results[algo][attack] = metrics
            except Exception as e:
                print(f"\n[错误] {algo} + {attack} 实验失败: {str(e)}")
                import traceback
                traceback.print_exc()
                results[algo][attack] = {'ACC': 0, 'AEOD': 999, 'ASPD': 999}
    
    return results

# ============================================================================
# 8. LaTeX 表格生成
# ============================================================================
def generate_latex_table(results, threshold=60.0):
    """生成 LaTeX 和 Markdown 格式的对比表格"""
    
    print("\n" + "="*80)
    print("LaTeX 表格（CelebA IID 条件）")
    print("="*80 + "\n")
    
    # LaTeX 格式
    print("\\begin{table*}[t]")
    print("\\centering")
    print("\\caption{Performance Comparison on CelebA under IID Setting (4 Malicious Clients)}")
    print("\\label{tab:celeba_iid}")
    print("\\begin{tabular}{l|l|ccccc}")
    print("\\hline")
    print("\\textbf{Algorithm} & \\textbf{Metric} & Benign & F Flip & FOE & S-DFA & Sp-DFA \\\\")
    print("\\hline")
    
    for algo in ALGORITHMS:
        for idx, metric in enumerate(['ACC', 'AEOD', 'ASPD']):
            algo_name = algo if idx == 0 else ""
            row = f"{algo_name} & {metric}"
            
            for attack in ['Benign', 'F Flip', 'FOE', 'S-DFA', 'Sp-DFA']:
                value = results[algo][attack][metric]
                acc = results[algo][attack]['ACC']
                
                if metric == 'ACC':
                    formatted = f"{value*100:.2f}"
                else:
                    if acc < threshold / 100:
                        formatted = f"\\underline{{{value:.3f}}}"
                    else:
                        formatted = f"{value:.3f}"
                
                row += f" & {formatted}"
            
            print(row + " \\\\")
        
        print("\\hline")
    
    print("\\end{tabular}")
    print("\\end{table*}")
    
    # Markdown 格式
    print("\n" + "="*80)
    print("Markdown 格式（便于查看）")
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
    start_time = datetime.now()
    print(f"\n实验开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    final_results = run_full_table_experiment()
    
    # 生成表格
    generate_latex_table(final_results, threshold=60.0)
    
    end_time = datetime.now()
    duration = end_time - start_time
    
    print(f"\n实验结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"总耗时: {duration}")
    print("\n✅ 实验完成！")