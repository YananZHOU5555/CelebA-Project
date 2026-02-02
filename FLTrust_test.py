# test_fltrust_debug.py - FLTrust 完整调试测试脚本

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
from FLTrust import Server as FLTrustServer

print("\n" + "="*70)
print("🧪 FLTrust 完整调试测试")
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
print(f"✅ 服务器数据集准备完成: {server_data_size} 样本")
print(f"   X shape: {server_dataset['X'].shape}")
print(f"   y shape: {server_dataset['y'].shape}")
print(f"   sensitive shape: {len(server_dataset['sensitive'])}\n")

# ============================================================================
# 2. 初始化模型和客户端
# ============================================================================
print("🏗️  初始化模型和客户端...")

global_model = CelebAResNet(num_classes=2).to(DEVICE)
print(f"✅ 全局模型初始化完成")
print(f"   模型类型: {type(global_model).__name__}")

# 创建客户端（测试 Benign 场景）
clients = []
for i in range(NUM_CLIENTS):
    attack_form = 'no_attack'  # 无攻击，测试基础功能
    
    client = CelebAClient(
        client_id=i,
        data=client_data[i],
        sensitive_features=client_data[i]["sensitive"],
        batch_size=HYPERPARAMETERS['BATCH_SIZE'],
        learning_rate=HYPERPARAMETERS['LEARNING_RATES']['FLTrust_RW'][0],
        model_class=CelebAResNet,
        attack_form=attack_form
    )
    clients.append(client)

print(f"✅ {len(clients)} 个客户端创建完成")
print(f"   攻击方式: Benign (no_attack)")
print(f"   客户端 0 数据: {len(client_data[0]['X'])} 样本\n")

# ============================================================================
# 3. 创建 FLTrust 服务器
# ============================================================================
print("🖥️  创建 FLTrust 服务器...")
print(f"  算法: FLTrust_RW")
print(f"  服务器数据: {len(server_dataset['X'])} 样本")
print(f"  Alpha: {HYPERPARAMETERS.get('FLTRUST_ALPHA', 0.5)}")
print(f"  Beta: {HYPERPARAMETERS.get('FLTRUST_BETA', 5e-3)}")

try:
    server = FLTrustServer(
        global_model=global_model,
        clients=clients,
        algorithm='FLTrust_RW',
        hyperparams=HYPERPARAMETERS,
        server_data=server_dataset,
        fairg=None,
        faircosg=None
    )
    print(f"✅ FLTrust 服务器创建完成")
    print(f"   服务器类型: {type(server).__name__}\n")
except Exception as e:
    print(f"\n❌ FLTrust 服务器创建失败！")
    print(f"错误类型: {type(e).__name__}")
    print(f"错误信息: {e}")
    import traceback
    print("\n完整堆栈:")
    traceback.print_exc()
    exit(1)

# ============================================================================
# 4. 训练循环
# ============================================================================
print("🚀 开始训练...")
print("="*70)

NUM_ROUNDS = 5  # 只测试 5 轮
results = []

for round_idx in range(NUM_ROUNDS):
    print(f"\n{'='*70}")
    print(f"Round {round_idx + 1}/{NUM_ROUNDS}")
    print(f"{'='*70}")
    
    try:
        acc, eod, spd, _, _ = server.run_round(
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
        
        print(f"\n✅ Round {round_idx+1} 完成")
        print(f"   ACC: {acc:.4f} ({acc*100:.2f}%)")
        print(f"   AEOD: {abs(eod):.4f}")
        print(f"   ASPD: {abs(spd):.4f}")
    
    except Exception as e:
        print(f"\n❌ Round {round_idx+1} 失败！")
        print(f"错误类型: {type(e).__name__}")
        print(f"错误信息: {e}")
        import traceback
        print("\n完整堆栈:")
        traceback.print_exc()
        break

print("\n" + "="*70)

# ============================================================================
# 5. 显示结果
# ============================================================================
if results:
    print("\n📈 训练结果总结")
    print("="*70)
    
    print(f"\n{'轮次':<6s} {'准确率':<12s} {'AEOD':<12s} {'ASPD':<12s}")
    print("-" * 48)
    for r in results:
        print(f"{r['round']:<6d} {r['ACC']:<12.4f} {r['EOD']:<12.4f} {r['SPD']:<12.4f}")
    
    # 平均值
    if len(results) > 0:
        avg_acc = np.mean([r['ACC'] for r in results])
        avg_eod = np.mean([r['EOD'] for r in results])
        avg_spd = np.mean([r['SPD'] for r in results])
        
        print("-" * 48)
        print(f"{'平均':<6s} {avg_acc:<12.4f} {avg_eod:<12.4f} {avg_spd:<12.4f}")
        
        print(f"\n最终结果:")
        print(f"  平均准确率: {avg_acc:.4f} ({avg_acc*100:.2f}%)")
        print(f"  平均 AEOD: {avg_eod:.4f}")
        print(f"  平均 ASPD: {avg_spd:.4f}")
    
    print("\n" + "="*70)
    print("✅ FLTrust 测试成功完成！")
else:
    print("\n❌ 没有成功完成任何轮次")
    print("请检查上面的错误信息")

print(f"\n结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*70 + "\n")