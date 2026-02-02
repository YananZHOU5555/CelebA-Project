# FairCosG.py - CelebA 图像任务版本（基于 Adult 逻辑）

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import math

from HYPERPARAMETERS import HYPERPARAMETERS, SEED, DEVICE, MALICIOUS_CLIENTS
from function import compute_fairness_metrics

class FairCosG:
    """
    FairCosG (GuardFed) 防御框架 - 图像任务版本
    
    核心机制（基于 Adult 数据集的逻辑）：
    1. 服务器在 IID 数据上训练得到 m0（应用 RW 权重）
    2. 客户端训练得到 mi
    3. 计算 mi 和 m0 的余弦相似度
    4. 计算每个客户端在服务器数据上的 EOD
    5. 计算 FairCos 分数 = cos * exp(-λ * adjusted_eod)
    6. 筛选分数 > threshold 的客户端参与聚合
    """
    
    def __init__(self, server_data, lambda_param=1.0):
        """
        初始化 FairCosG
        
        参数:
            server_data: 服务器数据 {'X': tensor, 'y': tensor, 'sensitive': array}
            lambda_param: EOD 惩罚系数（λ）
        """
        self.server_data = server_data
        self.lambda_param = lambda_param
        self.eod_tolerance = HYPERPARAMETERS.get('FAIRCOSG_EOD_TOLERANCE', 0.0)
        self.score_threshold = HYPERPARAMETERS.get('FAIRCOSG_SCORE_THRESHOLD', 0.1)
        self.faircosg_alpha = HYPERPARAMETERS.get('FAIRCOSG_ALPHA', 0.2)
        self.faircosg_beta = HYPERPARAMETERS.get('FAIRCOSG_BETA', 1e-3)
        self.server_epochs = HYPERPARAMETERS.get('FAIRCOSG_SERVER_EPOCHS', 1)
        
        # 服务器模型（每轮重新训练）
        self.server_model = None
        
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        
        print(f"\n🛡️  初始化 FairCosG (λ={lambda_param})...")
        print(f"  服务器数据: {len(server_data['X'])} 样本")
        print(f"  EOD 容忍度: {self.eod_tolerance}")
        print(f"  分数阈值: {self.score_threshold}")
        
        # 服务器敏感属性
        self.server_sensitive = server_data['sensitive']
        if isinstance(self.server_sensitive, torch.Tensor):
            self.server_sensitive = self.server_sensitive.cpu().numpy()
        
        print(f"✅ FairCosG 初始化完成\n")
    
    def train_server_model(self, global_model, model_class, reweighing_weights):
        """
        服务器在 IID 数据上训练得到 m0（应用 RW 权重）
        
        参数:
            global_model: 全局模型
            model_class: 模型类
            reweighing_weights: 重加权权重字典
        """
        if self.server_data is None:
            raise ValueError("FairCosG requires server_data")
        
        # 创建服务器模型并加载全局模型权重
        self.server_model = model_class(num_classes=HYPERPARAMETERS['OUTPUT_SIZE']).to(DEVICE)
        self.server_model.load_state_dict(global_model.state_dict())
        self.server_model.train()
        
        server_optimizer = optim.Adam(self.server_model.parameters(), lr=self.faircosg_beta)
        server_criterion = nn.CrossEntropyLoss(reduction='none')  # 用于应用样本权重
        
        # 准备服务器数据
        server_X = self.server_data['X'].to(DEVICE)
        server_y = self.server_data['y'].to(DEVICE)
        server_sex = torch.tensor(self.server_sensitive, dtype=torch.long).to(DEVICE)
        
        # 计算服务器数据的 RW 权重
        server_sample_weights = []
        for i in range(len(server_X)):
            sex_val = server_sex[i].item()
            income_val = server_y[i].item()
            weight = reweighing_weights.get((sex_val, income_val), 1.0)
            server_sample_weights.append(weight)
        
        server_weights_tensor = torch.tensor(server_sample_weights, dtype=torch.float32).to(DEVICE)
        
        server_dataset = TensorDataset(server_X, server_y, server_sex, server_weights_tensor)
        server_loader = DataLoader(
            server_dataset,
            batch_size=HYPERPARAMETERS['BATCH_SIZE'],
            shuffle=True
        )
        
        # 服务器训练一轮得到 m0（应用 RW 权重）
        total_loss = 0.0
        total_batches = 0
        
        for epoch in range(self.server_epochs):
            for batch in server_loader:
                X_batch, y_batch, _, weights_batch = batch
                X_batch = X_batch.to(DEVICE)
                y_batch = y_batch.to(DEVICE)
                weights_batch = weights_batch.to(DEVICE)
                
                server_optimizer.zero_grad()
                logits = self.server_model(X_batch)
                loss = server_criterion(logits, y_batch)  # [batch_size]
                
                # 应用 RW 样本权重
                loss = loss * weights_batch
                loss = loss.sum() / weights_batch.sum()  # 加权平均
                
                loss.backward()
                server_optimizer.step()
                total_loss += loss.item()
                total_batches += 1
        
        avg_loss = total_loss / total_batches if total_batches > 0 else 0.0
        print(f"  服务器模型 m0 训练完成（应用 RW 权重），数据集大小: {len(self.server_data['X'])}, 平均损失: {avg_loss:.6f}")
    
    def compute_cosine_similarity(self, client_model):
        """
        计算客户端模型 mi 和服务器模型 m0 的余弦相似度
        直接比较模型权重（转化为向量并归一化）
        
        参数:
            client_model: 客户端模型
        
        返回:
            cosine_sim: 余弦相似度 [0, 1]
        """
        if self.server_model is None:
            raise ValueError("Server model not trained yet")
        
        # 将客户端模型权重转化为向量
        client_weights_flat = torch.cat([param.flatten().detach() for param in client_model.parameters()]).cpu().numpy()
        client_norm = np.linalg.norm(client_weights_flat) + 1e-10
        
        # 将服务器模型权重转化为向量
        server_weights_flat = torch.cat([param.flatten().detach() for param in self.server_model.parameters()]).cpu().numpy()
        server_norm = np.linalg.norm(server_weights_flat) + 1e-10
        
        # 计算余弦相似度
        cosine_sim = np.dot(client_weights_flat, server_weights_flat) / (client_norm * server_norm)
        cosine_sim = max(cosine_sim, 0)  # 若相似度小于 0，则设为 0（ReLU）
        
        return cosine_sim
    
    def compute_eod_on_server_data(self, client_model):
        """
        计算客户端模型在服务器数据上的 EOD
        
        参数:
            client_model: 客户端模型
        
        返回:
            eod: EOD 值（绝对值）
        """
        if self.server_data is None:
            return 0.0
        
        client_model.eval()
        
        # 准备服务器数据
        server_X = self.server_data['X'].to(DEVICE)
        server_y = self.server_data['y'].to(DEVICE)
        server_sex = torch.tensor(self.server_sensitive, dtype=torch.long).to(DEVICE)
        
        # 模型推理
        with torch.no_grad():
            logits = client_model(server_X)
            preds = torch.argmax(logits, dim=1)
            y_pred = preds.cpu().numpy()
            y_true = server_y.cpu().numpy()
            sex_values = server_sex.cpu().numpy()
        
        # 计算 EOD
        fairness_metrics = compute_fairness_metrics(y_true, y_pred, sex_values)
        return abs(fairness_metrics["EOD"])
    
    def compute_faircos_score(self, cosine_similarity, eod):
        """
        根据余弦相似度和 EOD 计算 FairCos 分数
        
        公式: score = cos * exp(-λ * adjusted_eod)
        
        参数:
            cosine_similarity: 余弦相似度
            eod: EOD 值
        
        返回:
            score: FairCos 分数
        """
        cos = max(0, cosine_similarity)  # ReLU 确保非负
        
        # 对小的 EOD 值提供容忍度，避免过度惩罚正常的训练波动
        adjusted_eod = max(0, abs(eod) - self.eod_tolerance)
        
        # FairCos 分数设计：余弦相似度 * exp(-λ * adjusted_eod)
        score = cos * math.exp(-self.lambda_param * adjusted_eod)
        
        return score
    
    def filter_clients_after_training(self, global_model, clients, model_class, reweighing_weights):
        """
        在客户端完成训练后，使用 FairCos 分数筛选客户端
        
        正确的流程：
        1. 服务器训练得到 m0（应用 RW 权重）
        2. 客户端已经完成训练得到 mi
        3. 计算 mi 和 m0 的余弦相似度
        4. 计算每个客户端在服务器数据上的 EOD
        5. 计算 FairCos 分数
        6. 筛选分数 > threshold 的参与聚合
        
        参数:
            global_model: 全局模型
            clients: 客户端列表
            model_class: 模型类
            reweighing_weights: 重加权权重
        
        返回:
            selected_client_ids: 通过筛选的客户端 ID 列表
            faircos_scores: FairCos 分数字典
        """
        
        # 1. 训练服务器模型 m0（应用 RW 权重）
        print("\n  训练服务器参考模型 m0...")
        self.train_server_model(global_model, model_class, reweighing_weights)
        
        # 2. 对每个客户端计算 FairCos 分数
        faircos_scores = {}
        cosine_similarities = {}
        eods = {}
        
        print(f"\nFairCosG 客户端筛选详情 (λ={self.lambda_param}, threshold={self.score_threshold}):")
        print(f"{'客户端':<8s} {'类型':<8s} {'Cosine':<8s} {'EOD':<10s} {'FairCos分数':<12s} {'状态':<8s}")
        print("-" * 70)
        
        for client in clients:
            # 计算余弦相似度
            cosine_sim = self.compute_cosine_similarity(client.model)
            cosine_similarities[client.client_id] = cosine_sim
            
            # 计算 EOD
            client_eod = self.compute_eod_on_server_data(client.model)
            eods[client.client_id] = client_eod
            
            # 计算 FairCos 分数
            faircos_score = self.compute_faircos_score(cosine_sim, client_eod)
            faircos_scores[client.client_id] = faircos_score
            
            # 判断是否参与聚合
            client_type = "恶意" if client.client_id in MALICIOUS_CLIENTS else "正常"
            status = "✅参与" if faircos_score > self.score_threshold else "❌过滤"
            
            print(f"{client.client_id:<8d} {client_type:<8s} {cosine_sim:<8.4f} {client_eod:<10.6f} {faircos_score:<12.6f} {status:<8s}")
        
        # 3. 筛选参与聚合的客户端
        selected_client_ids = [cid for cid, score in faircos_scores.items() if score > self.score_threshold]
        excluded_clients = [cid for cid, score in faircos_scores.items() if score <= self.score_threshold]
        
        # 统计筛选结果
        num_selected = len(selected_client_ids)
        total_clients = len(faircos_scores)
        print(f"\n筛选结果: {num_selected} / {total_clients} 个客户端参与聚合")
        
        if excluded_clients:
            excluded_malicious = [cid for cid in excluded_clients if cid in MALICIOUS_CLIENTS]
            excluded_normal = [cid for cid in excluded_clients if cid not in MALICIOUS_CLIENTS]
            excluded_str = ', '.join(map(str, excluded_clients))
            print(f"未参与聚合的客户端编号: {excluded_str}")
            if excluded_malicious:
                print(f"  ✅ 成功过滤 {len(excluded_malicious)} 个恶意客户端: {excluded_malicious}")
            if excluded_normal:
                print(f"  ⚠️  误过滤 {len(excluded_normal)} 个正常客户端: {excluded_normal}")
        else:
            print("所有客户端均参与聚合")
        
        return selected_client_ids, faircos_scores
    
    def get_faircos_scores_for_tracking(self, faircos_scores):
        """
        获取用于跟踪分析的详细 FairCos 分数信息
        
        参数:
            faircos_scores: FairCos 分数字典
        
        返回:
            stats: 统计信息
        """
        # 计算恶意客户端和正常客户端的平均分数
        malicious_scores = [faircos_scores[cid] for cid in MALICIOUS_CLIENTS if cid in faircos_scores]
        normal_scores = [faircos_scores[cid] for cid in faircos_scores.keys() if cid not in MALICIOUS_CLIENTS]
        
        avg_malicious = np.mean(malicious_scores) if malicious_scores else 0
        avg_normal = np.mean(normal_scores) if normal_scores else 0
        
        stats = {
            'faircos_scores': faircos_scores,
            'avg_malicious_score': avg_malicious,
            'avg_normal_score': avg_normal,
            'malicious_scores': malicious_scores,
            'normal_scores': normal_scores
        }
        
        return stats


# ============================================================================
# 使用示例
# ============================================================================
if __name__ == "__main__":
    print("="*70)
    print("🧪 FairCosG 单元测试")
    print("="*70)
    
    # 模拟服务器数据
    server_data = {
        'X': torch.randn(100, 3, 64, 64),
        'y': torch.randint(0, 2, (100,)),
        'sensitive': np.random.randint(0, 2, 100)
    }
    
    # 初始化 FairCosG
    faircosg = FairCosG(
        server_data=server_data,
        lambda_param=1.0
    )
    
    print("✅ FairCosG 初始化成功")
    print(f"  服务器数据: {len(server_data['X'])} 样本")
    print(f"  Lambda 参数: {faircosg.lambda_param}")
    
    print("\n" + "="*70)
    print("✅ FairCosG 测试完成！")
    print("="*70)