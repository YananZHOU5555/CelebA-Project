# FLTrust.py - CelebA 图像任务完整实现

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import copy

from HYPERPARAMETERS import DEVICE, HYPERPARAMETERS, SEED, MALICIOUS_CLIENTS
from data import (
    A_PRIVILEGED, A_UNPRIVILEGED, test_loader,
    X_test_tensor, y_test_tensor, sex_test_tensor
)
from function import test_inference_modified

class Client:
    def __init__(self, client_id, data, sensitive_features, batch_size, learning_rate, model_class, attack_form=None):
        """
        初始化客户端类（图像任务版本）
        ✅ 关键：不需要 input_size 参数
        """
        self.client_id = client_id
        # ⚡ 确保数据在 GPU 上
        self.X = data["X"].to(DEVICE) if not data["X"].is_cuda else data["X"]
        self.y = data["y"].to(DEVICE) if not data["y"].is_cuda else data["y"]
        self.sensitive_features = data["sensitive"]
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.attack_form = attack_form
        self.is_malicious = self.client_id in MALICIOUS_CLIENTS and self.attack_form != "no_attack"
        self.sample_weights = data.get("sample_weights", None)

        # 分割训练集和验证集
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

        # ✅ 图像模型初始化（ResNet）
        self.model = model_class(num_classes=HYPERPARAMETERS['OUTPUT_SIZE']).to(DEVICE)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.criterion = nn.CrossEntropyLoss(reduction='none')

        # 数据中毒
        if self.is_malicious:
            self.poison_data()

    def poison_data(self):
        """图像数据中毒"""
        if self.attack_form in ["attack_fair_1", "attack_super_mixed"]:
            # 翻转标签
            self.y = 1 - self.y
        
        if self.attack_form in ["attack_fair_2", "attack_super_mixed"]:
            # 翻转敏感属性
            self.sensitive_features = 1 - self.sensitive_features
        
        print(f"客户端 {self.client_id} 执行攻击 {self.attack_form}")

    def local_train_fltrust(self, global_model, global_model_state_dict, fltrust_alpha, fltrust_beta):
        """
        FLTrust 本地训练
        返回 delta_weights 和 loss
        """
        # 加载全局模型
        self.model.load_state_dict(global_model.state_dict())
        self.model.train()

        optimizer = optim.Adam(self.model.parameters(), lr=fltrust_beta)
        criterion = nn.CrossEntropyLoss(reduction='none')

        total_loss = 0.0
        total_batches = 0

        # 本地训练
        for epoch in range(HYPERPARAMETERS['LOCAL_EPOCHS']):
            for batch in self.train_loader:
                if self.sample_weights is not None:
                    X_batch, y_batch, _, sample_weights_batch = batch
                    X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                    sample_weights_batch = sample_weights_batch.to(DEVICE)
                    
                    optimizer.zero_grad()
                    logits = self.model(X_batch)
                    loss = criterion(logits, y_batch)
                    loss = loss * sample_weights_batch
                    loss = loss.sum() / sample_weights_batch.sum()
                else:
                    X_batch, y_batch, _ = batch
                    X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                    
                    optimizer.zero_grad()
                    logits = self.model(X_batch)
                    loss = criterion(logits, y_batch)
                    loss = loss.mean()

                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                total_batches += 1

        avg_loss = total_loss / total_batches if total_batches > 0 else 0.0
        new_weights = self.model.state_dict()

        # ⚡ 权重攻击（FOE、S-DFA、Sp-DFA）
        if self.is_malicious and self.attack_form in ["attack_acc_0.5", "attack_super_mixed"]:
            for key in new_weights:
                new_weights[key] = (new_weights[key] * HYPERPARAMETERS['W_attack_0_5']).to(new_weights[key].dtype)

        # ✅ 计算 delta = new_weights - global_weights
        delta_weights = {k: new_weights[k] - global_model_state_dict[k] for k in global_model_state_dict.keys()}
        
        return delta_weights, avg_loss


class Server:
    def __init__(self, global_model, clients, algorithm, hyperparams, server_data=None, fairg=None, faircosg=None):
        """
        FLTrust 服务器
        server_data: {'X': tensor, 'y': tensor, 'sensitive': array}
        """
        self.algorithm = algorithm
        self.hyperparams = hyperparams
        self.global_model = copy.deepcopy(global_model)
        self.clients = clients
        self.fairg = fairg
        self.faircosg = faircosg

        # ✅ FLTrust 需要服务器数据和模型
        if self.algorithm in ['FLTrust', 'FLTrust_RW']:
            if server_data is None:
                raise ValueError("FLTrust requires server_data!")
            
            self.server_data = server_data
            
            # 创建服务器模型（与全局模型结构相同）
            self.server_model = copy.deepcopy(global_model).to(DEVICE)
            self.server_optimizer = optim.Adam(
                self.server_model.parameters(),
                lr=hyperparams.get('FLTRUST_BETA', 5e-3)
            )
            self.server_criterion = nn.CrossEntropyLoss()
            
            # 创建服务器 DataLoader
            server_X = server_data['X'].to(DEVICE)
            server_y = server_data['y'].to(DEVICE)
            server_dataset = TensorDataset(server_X, server_y)
            self.server_loader = DataLoader(
                server_dataset,
                batch_size=HYPERPARAMETERS['BATCH_SIZE'],
                shuffle=True
            )
            
            print(f"✅ FLTrust 服务器初始化完成，服务器数据: {len(server_X)} 样本")

    def train_server_model(self):
        """
        服务器在自己的 IID 数据集上训练
        返回 root_delta = w_server - w_global
        """
        # 保存全局模型权重
        global_state_dict = copy.deepcopy(self.global_model.state_dict())
        
        # 加载全局模型权重到服务器模型
        self.server_model.load_state_dict(self.global_model.state_dict())
        self.server_model.train()
        
        # 训练服务器模型（1 个 epoch）
        total_loss = 0.0
        total_batches = 0
        
        for epoch in range(self.hyperparams.get('SERVER_EPOCHS', 1)):
            for X_batch, y_batch in self.server_loader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                
                self.server_optimizer.zero_grad()
                logits = self.server_model(X_batch)
                loss = self.server_criterion(logits, y_batch)
                loss.backward()
                self.server_optimizer.step()
                
                total_loss += loss.item()
                total_batches += 1
        
        avg_loss = total_loss / total_batches if total_batches > 0 else 0.0
        print(f"  服务器模型训练完成，平均损失: {avg_loss:.6f}")
        
        # ✅ 计算 root_delta = w_server - w_global
        server_state_dict = self.server_model.state_dict()
        root_delta = {k: server_state_dict[k] - global_state_dict[k] for k in global_state_dict.keys()}
        
        return root_delta

    def aggregate(self, deltas_norm, TS_ratio):
        """
        FLTrust 聚合：weighted sum of normalized deltas
        ✅ 修复：global_delta 使用 float 类型，最后转换回原类型
        """
        fltrust_alpha = self.hyperparams.get('FLTRUST_ALPHA', 0.5)

        # 计算 global_delta = sum(delta_norm_i * TS_ratio_i)
        global_delta = {}
        for key in self.global_model.state_dict().keys():
            # ✅ 使用 float 类型初始化（避免 Long + Float 错误）
            global_delta[key] = torch.zeros_like(self.global_model.state_dict()[key], dtype=torch.float32).to(DEVICE)
            
            for client_id, delta in deltas_norm.items():
                weight = TS_ratio.get(client_id, 0.0)
                # delta[key] 转为 float 后相加
                global_delta[key] += delta[key].float() * weight

        # 更新全局模型: w_global_new = w_global + alpha * global_delta
        new_global_state_dict = {}
        for key in self.global_model.state_dict().keys():
            original_dtype = self.global_model.state_dict()[key].dtype
            # ✅ 计算更新，然后转回原类型
            update = (fltrust_alpha * global_delta[key]).to(original_dtype)
            new_global_state_dict[key] = self.global_model.state_dict()[key] + update
        
        self.global_model.load_state_dict(new_global_state_dict)

    def run_round(self, round_num, test_df, y_test_values, model_class):
        """
        运行一轮 FLTrust 训练
        """
        client_deltas = {}
        local_losses = []

        # ========================================
        # 第 1 步：客户端本地训练
        # ========================================
        for client in self.clients:
            delta, loss = client.local_train_fltrust(
                self.global_model,
                self.global_model.state_dict(),
                self.hyperparams.get('FLTRUST_ALPHA', 0.5),
                self.hyperparams.get('FLTRUST_BETA', 5e-3)
            )
            client_deltas[client.client_id] = delta
            local_losses.append(loss)

        # ========================================
        # 第 2 步：服务器训练得到 root_delta
        # ========================================
        root_delta = self.train_server_model()

        # 将 root_delta 转换为扁平向量
        root_weight_flat = torch.cat([v.flatten() for v in root_delta.values()]).cpu().numpy()
        root_norm = np.linalg.norm(root_weight_flat) + 1e-10

        # ========================================
        # 第 3 步：归一化客户端 delta 并计算相似度
        # ========================================
        similarity_scores = {}
        deltas_norm = {}
        
        print(f"\n{'客户端':<8s} {'类型':<8s} {'Delta范数':<12s} {'归一化因子':<12s} {'余弦相似度':<12s}")
        print("-" * 60)
        
        for client_id, delta in client_deltas.items():
            # 将 delta 转换为扁平向量
            delta_flat = torch.cat([v.flatten() for v in delta.values()]).cpu().numpy()
            delta_norm = np.linalg.norm(delta_flat) + 1e-10

            # 归一化：delta_norm = delta * (root_norm / delta_norm)
            scaling_factor = root_norm / delta_norm
            deltas_norm[client_id] = {k: (v * scaling_factor) for k, v in delta.items()}

            # 计算归一化后的向量
            delta_norm_flat = delta_flat * scaling_factor
            delta_norm_norm = np.linalg.norm(delta_norm_flat) + 1e-10  # ✅ 计算归一化后的范数

            # 计算余弦相似度（✅ 修复：分母应该是两个向量的范数之积）
            cosine_sim = np.dot(delta_norm_flat, root_weight_flat) / (delta_norm_norm * root_norm)
            cosine_sim = max(cosine_sim, 0)  # ReLU
            similarity_scores[client_id] = cosine_sim
            
            client_type = "恶意" if client_id in MALICIOUS_CLIENTS else "正常"
            print(f"{client_id:<8d} {client_type:<8s} {delta_norm:<12.6f} {scaling_factor:<12.6f} {cosine_sim:<12.6f}")

        # ========================================
        # 第 4 步：计算 TS_ratio 并聚合
        # ========================================
        total_TS = sum(similarity_scores.values()) + 1e-10
        TS_ratio = {client_id: sim / total_TS for client_id, sim in similarity_scores.items()}

        print(f"\n相似度总和: {total_TS:.6f}")
        print("TS_ratio:", {k: f"{v:.4f}" for k, v in TS_ratio.items()})

        self.aggregate(deltas_norm, TS_ratio)

        # ========================================
        # 第 5 步：全局测试
        # ========================================
        loss_test, accuracy, fairness_metrics, per_category = test_inference_modified(
            self.global_model, test_loader, model_class
        )

        return accuracy, fairness_metrics['EOD'], fairness_metrics['SPD'], per_category, {}