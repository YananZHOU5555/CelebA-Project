# HYPERPARAMETERS.py - CelebA 配置文件（最终版 - 基于 Adult 逻辑）
"""
特性：
1. 无缓存机制
2. 支持调试模式（子集采样）
3. 完整配置所有算法参数
4. 基于 Adult 数据集的 FairCosG 逻辑
"""

import torch
import random
import numpy as np

# ============================================================================
# 1. 基础配置
# ============================================================================
SEED = 123
np.random.seed(SEED)
torch.manual_seed(SEED)
random.seed(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================================
# 2. 运行模式配置 ⭐️
# ============================================================================
# True = 调试模式（使用子集，快速测试）
# False = 完整模式（使用全部数据）
DEBUG_MODE = True  # ⭐️ 改为 False 使用完整数据集

if DEBUG_MODE:
    print("\n" + "="*60)
    print("⚡ 调试模式：使用数据子集")
    print("="*60)
    USE_SUBSET = True
    SUBSET_SIZE = 5000
    NUM_CLIENTS = 10
    NUM_GLOBAL_ROUNDS = 30  # 调试模式：30 轮
    LOCAL_EPOCHS = 5        # ⭐️ 本地训练轮数 = 5
    BATCH_SIZE = 256
    print(f"子集大小: {SUBSET_SIZE}")
    print(f"客户端数: {NUM_CLIENTS}")
    print(f"全局训练轮数: {NUM_GLOBAL_ROUNDS}")
    print(f"本地训练轮数: {LOCAL_EPOCHS}")
    print("="*60 + "\n")
else:
    print("\n" + "="*60)
    print("🚀 完整模式：使用全部数据")
    print("="*60)
    USE_SUBSET = False
    SUBSET_SIZE = None
    NUM_CLIENTS = 20
    NUM_GLOBAL_ROUNDS = 150  # ⭐️ 全局训练轮数 = 150
    LOCAL_EPOCHS = 5         # ⭐️ 本地训练轮数 = 5
    BATCH_SIZE = 256
    print(f"客户端数: {NUM_CLIENTS}")
    print(f"全局训练轮数: {NUM_GLOBAL_ROUNDS}")
    print(f"本地训练轮数: {LOCAL_EPOCHS}")
    print("="*60 + "\n")

# ============================================================================
# 3. 全局超参数
# ============================================================================
HYPERPARAMETERS = {
    # --- 运行模式 ---
    'USE_SUBSET': USE_SUBSET,
    'SUBSET_SIZE': SUBSET_SIZE,
    
    # --- 联邦学习基础 ---
    'NUM_CLIENTS': NUM_CLIENTS,
    'CLIENT_RATIO': 1.0,
    'NUM_GLOBAL_ROUNDS': NUM_GLOBAL_ROUNDS,
    'LOCAL_EPOCHS': LOCAL_EPOCHS,
    'BATCH_SIZE': BATCH_SIZE,
    'ALPHA_DIRICHLET': [50000],
    
    # --- 模型参数 ---
    'INPUT_SIZE': 3 * 64 * 64,
    'OUTPUT_SIZE': 2,
    'num_classes': 2,
    'num_groups': 4,
    'DEVICE': DEVICE,
    
    # --- 学习率 ⭐️ 所有算法统一设置为 0.005 ---
    'LEARNING_RATES': {
        'FedAvg_RW_FairCosG': [5e-3],  # 0.005
        'FairFed_RW': [5e-3],          # 0.005
        'Medium_RW': [5e-3],           # 0.005
        'FedAvg': [5e-3],              # 0.005
        'FLTrust_RW': [5e-3],          # 0.005
        'FedAvg_RW_FairG': [5e-3],     # 0.005
        'FedAvg_RW': [5e-3],           # 0.005
    },
    
    # --- FLTrust 参数 ---
    'FLTRUST_ALPHA': 0.5,       # 全局聚合权重
    'FLTRUST_BETA': 1e-2,       # 服务器训练学习率（与 Adult 一致）
    'SERVER_EPOCHS': 1,         # 服务器训练轮数
    'SERVER_DATA_RATIO': 0.1,   # 服务器数据比例（10%，与 Adult 一致）
    
    # --- FairCosG (GuardFed) 参数 ⭐️ 基于 Adult 逻辑 ---
    'FAIRCOSG_LAMBDA_VALUES': [1.0],         # λ: EOD 惩罚系数（Adult 用 20，图像任务调整为 1.0）
    'FAIRCOSG_EOD_TOLERANCE': 0.0,           # EOD 容忍度：小于此值的 EOD 不被惩罚
    'FAIRCOSG_SCORE_THRESHOLD': 0.2,         # FairCos 分数阈值（与 Adult 一致）
    'FAIRCOSG_ALPHA': 0.2,                   # Alpha 参数
    'FAIRCOSG_BETA': 1e-2,                   # 服务器优化器学习率
    'FAIRCOSG_SERVER_EPOCHS': 1,             # 服务器训练轮数
    
    # --- FairG 参数 (已跳过，保留配置以防万一) ---
    'FairG_epoch': 1,           # 预热轮数（Adult 为 1）
    'R': 500,                   # 参考数据集大小（Adult 为 500）
    
    # --- K-Means 参数（FairG 使用）---
    'KMEANS_N_CLUSTERS': 2,
    'KMEANS_INIT': 'random',    # Adult 用 'random'
    'KMEANS_RANDOM_STATE': SEED,
    'KMEANS_MAX_ITER': 100,     # Adult 用 100
    'KMEANS_N_INIT': 10,
    'KMEANS_STANDARDIZE': False,  # Adult 用 False
    'KMEANS_TAU_RATIO': 0.005,    # Adult 用 0.005
    
    # --- 攻击参数 ---
    'W_attack': -1.0,           # 权重攻击系数（完全翻转）
    'W_attack_0_5': -0.5,       # FOE 攻击系数
    'SEX_FLIP_PROPORTION': 1.0, # 性别翻转比例
    'LABEL_FLIP_PROPORTION': 1.0,  # 标签翻转比例
    'LIE_Z': 2.0,               # Lie Z 参数
    
    # --- 其他 ---
    'BETA': 1,  # FairFed 的公平性预算参数
}

# ============================================================================
# 4. 实验配置
# ============================================================================
MALICIOUS_CLIENTS = [0, 1, 2, 3]  # 固定前 4 个客户端为恶意

# 算法列表（内部名称）
algorithms = [
    'FedAvg_RW',
    'FairFed_RW',
    'FLTrust_RW',
    'FedAvg_RW_FairCosG'
]

# 攻击形式
attack_forms = [
    "no_attack",           # Benign
    "attack_fair_1",       # Y Flip (标签翻转)
    "attack_fair_2",       # F Flip (属性翻转)
    "attack_acc_0.5",      # FOE (权重攻击)
    "attack_acc_LIE",      # LIE 攻击
    "attack_super_mixed",  # S-DFA (同步双面攻击)
]

# 攻击组合（用于实验表格）
ATTACK_COMBINATIONS = {
    "no_attack": ["no_attack", "no_attack", "no_attack", "no_attack"],
    "all_fair_2": ["attack_fair_2", "attack_fair_2", "attack_fair_2", "attack_fair_2"],
    "all_acc": ["attack_acc_0.5", "attack_acc_0.5", "attack_acc_0.5", "attack_acc_0.5"],
    "mixed": ["attack_fair_2", "attack_fair_2", "attack_acc_0.5", "attack_acc_0.5"],  # Sp-DFA
    "super_mixed": ["attack_super_mixed", "attack_super_mixed", "attack_super_mixed", "attack_super_mixed"]
}

# ============================================================================
# 5. 配置总结（用于验证）
# ============================================================================
print("\n" + "="*60)
print("📋 训练配置总结")
print("="*60)
print(f"学习率 (Learning Rate): {HYPERPARAMETERS['LEARNING_RATES']['FedAvg'][0]}")
print(f"全局训练轮数 (Global Rounds): {NUM_GLOBAL_ROUNDS}")
print(f"本地训练轮数 (Local Epochs): {LOCAL_EPOCHS}")
print(f"批量大小 (Batch Size): {BATCH_SIZE}")
print(f"客户端数量 (Num Clients): {NUM_CLIENTS}")
print(f"恶意客户端: {MALICIOUS_CLIENTS}")
print("="*60 + "\n")

# ============================================================================
# 6. FairCosG 配置总结
# ============================================================================
print("🛡️  FairCosG 配置:")
print(f"  λ (Lambda): {HYPERPARAMETERS['FAIRCOSG_LAMBDA_VALUES'][0]}")
print(f"  EOD 容忍度: {HYPERPARAMETERS['FAIRCOSG_EOD_TOLERANCE']}")
print(f"  分数阈值: {HYPERPARAMETERS['FAIRCOSG_SCORE_THRESHOLD']}")
print(f"  服务器学习率: {HYPERPARAMETERS['FAIRCOSG_BETA']}")
print(f"  服务器训练轮数: {HYPERPARAMETERS['FAIRCOSG_SERVER_EPOCHS']}")
print()

# ============================================================================
# 7. 实验概览
# ============================================================================
if DEBUG_MODE:
    print("📊 实验配置:")
    print(f"  - 算法数量: 4 (FedAvg, FairFed, FLTrust, GuardFed)")
    print(f"  - 攻击场景: 5 (Benign, F Flip, FOE, S-DFA, Sp-DFA)")
    print(f"  - 总实验数: 4 × 5 = 20")
    print(f"  - 每个实验轮数: {NUM_GLOBAL_ROUNDS}")
    print(f"  - 预计单个实验时间: ~3-4 分钟")
    print(f"  - 预计总时间: ~70-80 分钟 (1.2-1.3 小时)")
    print()
else:
    print("📊 实验配置:")
    print(f"  - 算法数量: 4 (FedAvg, FairFed, FLTrust, GuardFed)")
    print(f"  - 攻击场景: 5 (Benign, F Flip, FOE, S-DFA, Sp-DFA)")
    print(f"  - 总实验数: 4 × 5 = 20")
    print(f"  - 每个实验轮数: {NUM_GLOBAL_ROUNDS}")
    print(f"  - 预计单个实验时间: ~4-5 小时")
    print(f"  - 预计总时间: ~80-100 小时 (3.3-4.2 天)")
    print()