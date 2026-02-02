# test_faircosg_only.py - 单独测试 GuardFed (FairCosG)

import torch
import numpy as np
from datetime import datetime

from HYPERPARAMETERS import HYPERPARAMETERS, DEVICE, SEED, MALICIOUS_CLIENTS
from data import (
    X_train_tensor, y_train_tensor, sex_train_tensor,
    test_loader, train_df, test_df, NUM_CLIENTS,
    create_client_data_dict
)
from function import compute_reweighing_weights, assign_sample_weights_to_clients
from run_table import CelebAResNet, CelebAClient
from FedAvg import Server as FedAvgServer
from FairCosG import FairCosG

print("\n" + "="*70)
print("🧪 GuardFed (FairCosG) 单独测试")
print("="*70)
print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"设备: {DEVICE}")
print("="*70 + "\n")

# ============================================================================
# 1. 准备数据
# ============================================================================
print("📊 准备数据...")

IID_ALPHA = 100.0
client_data = create_client_data_dict(
    X_train_tensor, y_train_tensor, sex_train_tensor,
    NUM_CLIENTS, IID_ALPHA
)
print(f"✅ 客户端数据生成完成 (α={IID_ALPHA})")

rw_weights = compute_reweighing_weights(train_df, "sex", "income")
assign_sample_weights_to_clients(client_data, rw_weights, "sex", "income")
print(f"✅ 重加权权重计算完成")

# 准备服务器数据（5% 训练数据）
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
print(f"✅ 服务器数据集准备完成: {server_data_size} 样本\n")

# ============================================================================
# 2. 初始化 FairCosG
# ============================================================================
print("🛡️  初始化 FairCosG 防御框架...")

faircosg = FairCosG(
    server_data=server_dataset,
    lambda_param=HYPERPARAMETERS.get('FAIRCOSG_LAMBDA_VALUES', [20])[0]
)
print(f"✅ FairCosG 初始化完成\n")

# ============================================================================
# 3. 初始化模型和客户端
# ============================================================================
print("🏗️  初始化模型和客户端...")

global_model = CelebAResNet(num_classes=2).to(DEVICE)
print(f"✅ 全局模型初始化完成")

# 创建客户端（4 个恶意，测试 F Flip 攻击）
clients = []
for i in range(NUM_CLIENTS):
    attack_form = 'attack_fair_2' if i < 4 else 'no_attack'  # 前 4 个恶意
    
    client = CelebAClient(
        client_id=i,
        data=client_data[i],
        sensitive_features=client_data[i]["sensitive"],
        batch_size=HYPERPARAMETERS['BATCH_SIZE'],
        learning_rate=5e-3,
        model_class=CelebAResNet,
        attack_form=attack_form
    )
    clients.append(client)

print(f"✅ {len(clients)} 个客户端创建完成")
print(f"   恶意客户端: {MALICIOUS_CLIENTS}")
print(f"   攻击方式: F Flip (attack_fair_2)\n")

# ============================================================================
# 4. 创建 FedAvg + FairCosG 服务器
# ============================================================================
print("🖥️  创建 FedAvg + FairCosG 服务器...")

server = FedAvgServer(
    global_model=global_model,
    clients=clients,
    algorithm='FedAvg_RW_FairCosG',
    hyperparams=HYPERPARAMETERS,
    fairg=None,
    faircosg=faircosg,
    reweighing_weights=rw_weights
)
print(f"✅ FedAvg + FairCosG 服务器创建完成\n")

# ============================================================================
# 5. 训练循环
# ============================================================================
print("🚀 开始训练...")
print("="*70)

NUM_ROUNDS = 10
results = []

for round_idx in range(NUM_ROUNDS):
    acc, eod, spd, _, faircosg_scores = server.run_round(
        round_num=round_idx,
        test_df=test_df,
        y_test_values=None,
        model_class=CelebAResNet
    )
    
    results.append({
        'round': round_idx + 1,
        'ACC': acc,
        'EOD': abs(eod),
        'SPD': abs(spd)
    })
    
    if (round_idx + 1) % 2 == 0:
        print(f"Round {round_idx+1:2d}/{NUM_ROUNDS} | "
              f"ACC: {acc:.4f} | AEOD: {abs(eod):.4f} | ASPD: {abs(spd):.4f}")

print("="*70 + "\n")

# ============================================================================
# 6. 显示结果
# ============================================================================
print("📈 训练结果摘要")
print("="*70)

last_3_rounds = results[-3:]
avg_acc = np.mean([r['ACC'] for r in last_3_rounds])
avg_eod = np.mean([r['EOD'] for r in last_3_rounds])
avg_spd = np.mean([r['SPD'] for r in last_3_rounds])

print(f"\n最后 3 轮平均值:")
print(f"  ACC:  {avg_acc:.4f} ({avg_acc*100:.2f}%)")
print(f"  AEOD: {avg_eod:.4f}")
print(f"  ASPD: {avg_spd:.4f}")

print("\n所有轮次详细结果:")
print(f"{'轮次':<6s} {'准确率':<10s} {'AEOD':<10s} {'ASPD':<10s}")
print("-" * 40)
for r in results:
    print(f"{r['round']:<6d} {r['ACC']:<10.4f} {r['EOD']:<10.4f} {r['SPD']:<10.4f}")

print("\n" + "="*70)
print(f"✅ FairCosG 测试完成！")
print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*70 + "\n")