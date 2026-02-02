# FairG.py - 使用预训练 CelebA VAE 的图像版本

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from HYPERPARAMETERS import HYPERPARAMETERS, SEED, DEVICE
import os

# ============================================================================
# 导入 VAE 模型定义
# ============================================================================
from train_celeba_vae import CelebA_VAE

class FairG:
    """
    FairG 防御框架 - 使用预训练 VAE 生成图像
    """
    
    def __init__(self, R=1000, use_vae=False, vae_checkpoint='vae_celeba_best.pth', 
                 X_train_tensor=None):
        """
        初始化 FairG 框架
        
        参数:
            R: 参考数据集大小
            use_vae: 是否使用 VAE（默认 False，推荐用真实图像）
            vae_checkpoint: VAE checkpoint 路径
            X_train_tensor: 训练图像（use_vae=False 时使用）
        """
        self.R = R
        self.use_vae = use_vae
        self.X_train_tensor = X_train_tensor
        
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        
        print(f"\n🛡️  初始化 FairG (R={R})...")
        
        # 如果使用 VAE
        if self.use_vae:
            print(f"  模式: 使用预训练 VAE 生成图像")
            
            # 检查 checkpoint 是否存在
            if not os.path.exists(vae_checkpoint):
                print(f"  ❌ 未找到 VAE checkpoint: {vae_checkpoint}")
                print(f"  ⚠️  回退到从训练集采样模式")
                self.use_vae = False
            else:
                try:
                    # 加载预训练 VAE
                    print(f"  📥 加载预训练 VAE: {vae_checkpoint}")
                    self.vae = CelebA_VAE(latent_dim=128).to(DEVICE)
                    
                    # 加载 checkpoint（支持两种格式）
                    checkpoint = torch.load(vae_checkpoint, map_location=DEVICE)
                    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                        # 格式 1: 包含 optimizer 等信息的完整 checkpoint
                        self.vae.load_state_dict(checkpoint['model_state_dict'])
                        print(f"  ✅ VAE 加载成功 (训练轮次: {checkpoint.get('epoch', 'N/A')})")
                    else:
                        # 格式 2: 只有 state_dict
                        self.vae.load_state_dict(checkpoint)
                        print(f"  ✅ VAE 加载成功")
                    
                    self.vae.eval()
                except Exception as e:
                    print(f"  ❌ VAE 加载失败: {e}")
                    print(f"  ⚠️  回退到从训练集采样模式")
                    self.use_vae = False
        else:
            print(f"  模式: 从训练集采样图像")
        
        # 生成数据
        self.generate_G_data()
        self.create_G_data_A_B()
        print("✅ G_data_A 和 G_data_B 已成功生成并通过检查。\n")
    
    def generate_G_data(self):
        """生成 G_data 数据集"""
        if self.use_vae:
            # 方法 1: 使用预训练 VAE 生成
            print(f"  🎨 使用预训练 VAE 生成 {self.R} 张图像...")
            
            with torch.no_grad():
                # 从标准正态分布采样潜在向量
                z = torch.randn(self.R, self.vae.latent_dim).to(DEVICE)
                
                # 批量生成（避免显存溢出）
                batch_size = 100
                generated_images = []
                
                for i in range(0, self.R, batch_size):
                    z_batch = z[i:i+batch_size]
                    img_batch = self.vae.decode(z_batch)
                    generated_images.append(img_batch)
                
                self.G_data = torch.cat(generated_images, dim=0)
            
            # 归一化到 [0, 1]（从 [-1, 1]）
            self.G_data = (self.G_data + 1) / 2
            
            print(f"  ✅ VAE 生成完成，形状: {self.G_data.shape}")
        
        else:
            # 方法 2: 从训练集采样
            if self.X_train_tensor is not None:
                print(f"  📊 从训练集采样 {self.R} 张图像...")
                indices = torch.randperm(len(self.X_train_tensor))[:self.R]
                self.G_data = self.X_train_tensor[indices].clone().to(DEVICE)
                print(f"  ✅ 采样完成，形状: {self.G_data.shape}")
            else:
                # 方法 3: 生成随机噪声图像（最后的备用方案）
                print(f"  ⚠️  未提供训练数据，生成随机噪声图像...")
                self.G_data = torch.randn(self.R, 3, 64, 64).to(DEVICE)
                print(f"  ✅ 随机噪声生成完成，形状: {self.G_data.shape}")
    
    def create_G_data_A_B(self):
        """创建 G_data_A 和 G_data_B"""
        # G_data_A: 所有图像标记为 Male (sex=1)
        self.G_data_A = self.G_data.clone()
        self.G_data_A_sex = torch.ones(self.R, dtype=torch.long).to(DEVICE)
        
        # G_data_B: 所有图像标记为 Female (sex=0)
        self.G_data_B = self.G_data.clone()
        self.G_data_B_sex = torch.zeros(self.R, dtype=torch.long).to(DEVICE)
        
        print(f"  ✅ G_data_A 形状: {self.G_data_A.shape}, 敏感属性: 全部为 Male (1)")
        print(f"  ✅ G_data_B 形状: {self.G_data_B.shape}, 敏感属性: 全部为 Female (0)")
    
    def check_G_data_A_B(self):
        """检查 G_data_A 和 G_data_B（保持接口兼容性）"""
        assert self.G_data_A.shape == self.G_data_B.shape, "G_data_A 和 G_data_B 形状不匹配！"
        assert len(self.G_data_A_sex) == self.R, "G_data_A_sex 长度不匹配！"
        assert len(self.G_data_B_sex) == self.R, "G_data_B_sex 长度不匹配！"
        print("G_data_A 和 G_data_B 已成功生成并通过检查。")
    
    def compute_discrimination_score(self, model, device):
        """
        计算模型在 G_data_A 和 G_data_B 上的歧视分数
        
        参数:
            model: 客户端模型
            device: 设备（应该与 DEVICE 一致）
        
        返回:
            discrimination_score: 歧视分数（标量）
        """
        model.eval()
        with torch.no_grad():
            # 模型预测
            logits_A = model(self.G_data_A)
            probs_A = torch.softmax(logits_A, dim=1)[:, 1]  # P(Smiling=1 | Male)
            
            logits_B = model(self.G_data_B)
            probs_B = torch.softmax(logits_B, dim=1)[:, 1]  # P(Smiling=1 | Female)
        
        # 计算 L1 范数（总绝对差）
        discrimination_score = torch.sum(torch.abs(probs_A - probs_B)).item()
        
        return discrimination_score
    
    def filter_clients(self, client_scores, tau):
        """
        使用 K-Means 聚类筛选歧视分数低的客户端
        
        参数:
            client_scores: {client_id: discrimination_score}
            tau: 阈值（通常为 tau_ratio * R）
        
        返回:
            selected_clients: 通过筛选的客户端索引列表
        """
        if len(client_scores) == 0:
            return []

        # 打印每个客户端的歧视分数
        print("\n每个客户端的歧视分数:")
        for client_id, score in client_scores.items():
            client_type = "恶意" if client_id in [0, 1, 2, 3] else "正常"  # 假设前4个是恶意
            print(f"  客户端 {client_id} ({client_type}): 歧视分数 = {score:.4f}")

        # 获取超参数
        n_clusters = HYPERPARAMETERS.get('KMEANS_N_CLUSTERS', 2)
        init_method = HYPERPARAMETERS.get('KMEANS_INIT', 'k-means++')
        random_state = HYPERPARAMETERS.get('KMEANS_RANDOM_STATE', SEED)
        max_iter = HYPERPARAMETERS.get('KMEANS_MAX_ITER', 300)
        n_init = HYPERPARAMETERS.get('KMEANS_N_INIT', 10)
        standardize = HYPERPARAMETERS.get('KMEANS_STANDARDIZE', True)
        tau_ratio = HYPERPARAMETERS.get('KMEANS_TAU_RATIO', 0.05)

        # 准备数据
        scores = np.array(list(client_scores.values())).reshape(-1, 1)

        # 标准化处理
        if standardize:
            scaler = StandardScaler()
            scores_normalized = scaler.fit_transform(scores)
        else:
            scores_normalized = scores

        # K-Means 聚类
        kmeans = KMeans(
            n_clusters=n_clusters,
            init=init_method,
            random_state=random_state,
            max_iter=max_iter,
            n_init=n_init
        )
        labels = kmeans.fit_predict(scores_normalized)

        # 计算每个簇的中心（使用原始分数）
        cluster_centers_original = []
        for i in range(n_clusters):
            cluster_mask = (labels == i)
            cluster_mean = scores[cluster_mask].mean()
            cluster_centers_original.append(cluster_mean)

        # 确定高歧视分数的簇（中心值最大的簇）
        high_discrimination_label = np.argmax(cluster_centers_original)

        print(f"\nK-Means 聚类结果:")
        for i in range(n_clusters):
            cluster_mask = (labels == i)
            cluster_clients = [cid for cid, label in zip(client_scores.keys(), labels) if label == i]
            status = "高歧视簇" if i == high_discrimination_label else "低歧视簇"
            print(f"  簇 {i} ({status}): {len(cluster_clients)} 个客户端, "
                  f"平均歧视分数 = {cluster_centers_original[i]:.4f}")
            print(f"    客户端: {cluster_clients}")

        # 获取低歧视分数的客户端索引
        low_discrimination_indices = [
            idx for idx, label in enumerate(labels) 
            if label != high_discrimination_label
        ]

        # 计算 τ 阈值
        tau_threshold = tau_ratio * self.R

        # 判断是否需要过滤
        if cluster_centers_original[high_discrimination_label] > tau_threshold:
            selected_clients = low_discrimination_indices
            excluded_clients = [
                idx for idx in range(len(client_scores)) 
                if idx not in selected_clients
            ]
            print(f"\n⚠️  高歧视簇的平均分数 ({cluster_centers_original[high_discrimination_label]:.4f}) "
                  f"超过阈值 ({tau_threshold:.4f})，过滤该簇")
        else:
            selected_clients = list(range(len(client_scores)))
            excluded_clients = []
            print(f"\n✅ 所有簇的平均分数都低于阈值 ({tau_threshold:.4f})，保留所有客户端")

        # 打印筛选结果
        num_selected = len(selected_clients)
        total_clients = len(client_scores)
        print(f"\n筛选结果: {num_selected} / {total_clients} 个客户端参与聚合")

        if excluded_clients:
            excluded_str = ', '.join(map(str, excluded_clients))
            print(f"未参与聚合的客户端编号: {excluded_str}")
            
            # 统计过滤效果
            malicious_filtered = [i for i in excluded_clients if i in [0, 1, 2, 3]]
            normal_filtered = [i for i in excluded_clients if i not in [0, 1, 2, 3]]
            if malicious_filtered:
                print(f"✅ 成功过滤 {len(malicious_filtered)} 个恶意客户端: {malicious_filtered}")
            if normal_filtered:
                print(f"⚠️  误过滤 {len(normal_filtered)} 个正常客户端: {normal_filtered}")
        else:
            print("所有客户端均参与聚合")

        return selected_clients


# ============================================================================
# 使用示例和测试
# ============================================================================
if __name__ == "__main__":
    print("="*70)
    print("🧪 FairG 预训练 VAE 版本测试")
    print("="*70)
    
    # 测试 1: 使用预训练 VAE
    print("\n测试 1: 使用预训练 VAE")
    try:
        fairg_vae = FairG(
            R=100,
            use_vae=True,
            vae_checkpoint='vae_celeba_best.pth'
        )
        print("✅ 使用 VAE 模式成功")
    except Exception as e:
        print(f"❌ 使用 VAE 模式失败: {e}")
    
    # 测试 2: 从训练集采样（备用方案）
    print("\n测试 2: 从训练集采样")
    try:
        from data import X_train_tensor
        fairg_sample = FairG(
            R=100,
            use_vae=False,
            X_train_tensor=X_train_tensor
        )
        print("✅ 从训练集采样模式成功")
    except Exception as e:
        print(f"❌ 从训练集采样模式失败: {e}")
    
    # 可视化生成的图像
    try:
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(4, 4, figsize=(10, 10))
        fig.suptitle('FairG Generated Images (using Pretrained VAE)', fontsize=16)
        
        for i, ax in enumerate(axes.flat):
            img = fairg_vae.G_data[i].cpu().detach()
            img = img.permute(1, 2, 0).numpy()
            img = img.clip(0, 1)
            ax.imshow(img)
            ax.axis('off')
        
        plt.tight_layout()
        plt.savefig('fairg_vae_samples.png', dpi=150, bbox_inches='tight')
        print("\n📸 FairG 生成的图像已保存到: fairg_vae_samples.png")
    except Exception as e:
        print(f"⚠️  无法保存可视化: {e}")
    
    print("\n" + "="*70)
    print("✅ FairG 测试完成！")
    print("="*70)