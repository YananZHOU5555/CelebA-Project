# train_celeba_vae.py - 改进版 CelebA VAE 训练

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
import os

from data import X_train_tensor
from HYPERPARAMETERS import DEVICE, SEED

print("="*70)
print("🎨 训练 CelebA VAE (改进版)")
print("="*70)

# ============================================================================
# VAE 模型定义
# ============================================================================
class CelebA_VAE(nn.Module):
    """改进的 VAE 用于 CelebA 64×64 图像"""
    
    def __init__(self, latent_dim=128):
        super(CelebA_VAE, self).__init__()
        self.latent_dim = latent_dim
        
        # 编码器:图像 → 潜在向量
        self.encoder = nn.Sequential(
            # [3, 64, 64] → [64, 32, 32]
            nn.Conv2d(3, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            
            # [64, 32, 32] → [128, 16, 16]
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            
            # [128, 16, 16] → [256, 8, 8]
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            
            # [256, 8, 8] → [512, 4, 4]
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
            
            nn.Flatten()  # [512, 4, 4] → [8192]
        )
        
        # 潜在空间:均值和方差
        self.fc_mu = nn.Linear(512 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(512 * 4 * 4, latent_dim)
        
        # 解码器:潜在向量 → 图像
        self.decoder_input = nn.Linear(latent_dim, 512 * 4 * 4)
        
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (512, 4, 4)),  # [latent_dim] → [512, 4, 4]
            
            # [512, 4, 4] → [256, 8, 8]
            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            
            # [256, 8, 8] → [128, 16, 16]
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            
            # [128, 16, 16] → [64, 32, 32]
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            
            # [64, 32, 32] → [3, 64, 64]
            nn.ConvTranspose2d(64, 3, 4, 2, 1),
            nn.Tanh()  # 输出范围 [-1, 1]
        )
    
    def encode(self, x):
        """编码:图像 → (mu, logvar)"""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """重参数化技巧"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """解码:潜在向量 → 图像"""
        h = self.decoder_input(z)
        return self.decoder(h)
    
    def forward(self, x):
        """完整前向传播"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar
    
    def generate(self, num_samples, device):
        """生成随机图像"""
        z = torch.randn(num_samples, self.latent_dim).to(device)
        with torch.no_grad():
            samples = self.decode(z)
        return samples


# ============================================================================
# 改进的 VAE 损失函数
# ============================================================================
def vae_loss(recon_x, x, mu, logvar, beta=1.0):
    """
    VAE 损失 = 重构损失 + β × KL 散度
    返回: (总损失, 重构损失, KL散度) - 均已归一化到每个样本
    """
    batch_size = x.size(0)
    
    # 重构损失 (MSE, 平均到每个样本)
    recon_loss = nn.functional.mse_loss(recon_x, x, reduction='sum') / batch_size
    
    # KL 散度 (平均到每个样本)
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size
    
    # 总损失
    total_loss = recon_loss + beta * kld
    
    return total_loss, recon_loss, kld


# ============================================================================
# 改进的训练函数
# ============================================================================
def train_vae(vae, dataloader, epochs=20, lr=5e-4, beta_start=0.0, beta_end=1.0, 
              warmup_epochs=None):
    """
    改进的 VAE 训练函数
    
    Args:
        vae: VAE 模型
        dataloader: 数据加载器
        epochs: 训练轮数
        lr: 学习率
        beta_start: KL 散度权重起始值
        beta_end: KL 散度权重结束值
        warmup_epochs: Beta warm-up 的轮数 (默认为总轮数的一半)
    """
    optimizer = optim.Adam(vae.parameters(), lr=lr, betas=(0.9, 0.999))
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
    
    if warmup_epochs is None:
        warmup_epochs = max(1, epochs // 2)
    
    vae.train()
    
    print(f"\n开始训练 VAE...")
    print(f"  训练轮数: {epochs}")
    print(f"  初始学习率: {lr}")
    print(f"  Beta warm-up: {beta_start} → {beta_end} (over {warmup_epochs} epochs)")
    print(f"  批量大小: {dataloader.batch_size}")
    print(f"  总批次数: {len(dataloader)}")
    
    best_loss = float('inf')
    
    for epoch in range(epochs):
        # Beta warm-up 策略
        if epoch < warmup_epochs:
            beta = beta_start + (beta_end - beta_start) * (epoch / warmup_epochs)
        else:
            beta = beta_end
        
        total_loss = 0
        total_recon = 0
        total_kld = 0
        
        for batch_idx, (data,) in enumerate(dataloader):
            data = data.to(DEVICE)
            
            optimizer.zero_grad()
            recon_batch, mu, logvar = vae(data)
            loss, recon_loss, kld = vae_loss(recon_batch, data, mu, logvar, beta)
            loss.backward()
            
            # 梯度裁剪防止爆炸
            torch.nn.utils.clip_grad_norm_(vae.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kld += kld.item()
            
            # 每 100 批次打印一次
            if batch_idx % 100 == 0:
                print(f"  Epoch {epoch+1}/{epochs} | Batch {batch_idx}/{len(dataloader)} | "
                      f"Loss: {loss.item():.4f} | Recon: {recon_loss.item():.4f} | "
                      f"KLD: {kld.item():.4f} | Beta: {beta:.4f}")
        
        # 计算平均损失
        n_batches = len(dataloader)
        avg_loss = total_loss / n_batches
        avg_recon = total_recon / n_batches
        avg_kld = total_kld / n_batches
        
        # 检查 KL 散度是否塌陷
        if avg_kld < 0.01:
            print(f"⚠️  警告: KL 散度过小 ({avg_kld:.6f}), 可能发生 posterior collapse!")
        
        print(f"✅ Epoch {epoch+1}/{epochs} 完成 | "
              f"Loss: {avg_loss:.4f} | Recon: {avg_recon:.4f} | KLD: {avg_kld:.4f} | "
              f"Beta: {beta:.4f}\n")
        
        # 学习率调度
        scheduler.step(avg_loss)
        
        # 保存最佳模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': vae.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, 'vae_celeba_best.pth')
            print(f"💾 保存最佳模型 (loss: {avg_loss:.4f})")
    
    return vae


# ============================================================================
# 主函数
# ============================================================================
if __name__ == "__main__":
    torch.manual_seed(SEED)
    
    # 准备数据
    print("\n📊 准备训练数据...")
    
    # 归一化到 [-1, 1] (匹配 Tanh 输出)
    X_normalized = (X_train_tensor.float() - 0.5) * 2  # [0, 1] → [-1, 1]
    
    dataset = TensorDataset(X_normalized)
    dataloader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    print(f"✅ 数据准备完成: {len(dataset)} 张图像")
    
    # 创建 VAE
    print("\n🏗️  创建 VAE 模型...")
    vae = CelebA_VAE(latent_dim=128).to(DEVICE)
    
    # 统计参数量
    total_params = sum(p.numel() for p in vae.parameters())
    trainable_params = sum(p.numel() for p in vae.parameters() if p.requires_grad)
    print(f"✅ VAE 创建完成")
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")
    
    # 训练
    print("\n" + "="*70)
    vae = train_vae(
        vae,
        dataloader,
        epochs=100,           # 合理的训练轮数
        lr=5e-4,             # 降低学习率
        beta_start=0.0,      # Beta warm-up 从 0 开始
        beta_end=1.0,        # 逐渐增加到 1.0
        warmup_epochs=15     # 前 15 轮进行 warm-up
    )
    print("="*70)
    
    # 保存最终模型
    final_save_path = 'vae_celeba_final.pth'
    torch.save(vae.state_dict(), final_save_path)
    print(f"\n💾 最终模型已保存到: {final_save_path}")
    
    # 测试生成
    print("\n🎨 测试生成图像...")
    vae.eval()
    test_samples = vae.generate(16, DEVICE)
    print(f"✅ 成功生成 {len(test_samples)} 张图像")
    
    # 可视化生成结果
    try:
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(4, 4, figsize=(10, 10))
        for i, ax in enumerate(axes.flat):
            img = test_samples[i].cpu().detach()
            img = (img + 1) / 2  # [-1, 1] → [0, 1]
            img = img.permute(1, 2, 0).numpy()
            img = img.clip(0, 1)
            ax.imshow(img)
            ax.axis('off')
        plt.tight_layout()
        plt.savefig('vae_test_samples.png', dpi=150, bbox_inches='tight')
        print(f"📸 测试图像已保存到: vae_test_samples.png")
        plt.close()
    except Exception as e:
        print(f"⚠️  无法保存可视化图像: {e}")
    
    # 可视化重构效果
    try:
        print("\n🔄 测试重构效果...")
        # 取一些真实图像
        real_images = X_normalized[:16].to(DEVICE)
        with torch.no_grad():
            recon_images, _, _ = vae(real_images)
        
        fig, axes = plt.subplots(4, 8, figsize=(16, 8))
        for i in range(16):
            # 原图
            img_real = real_images[i].cpu()
            img_real = (img_real + 1) / 2
            img_real = img_real.permute(1, 2, 0).numpy().clip(0, 1)
            axes[i//4, (i%4)*2].imshow(img_real)
            axes[i//4, (i%4)*2].set_title('Original', fontsize=8)
            axes[i//4, (i%4)*2].axis('off')
            
            # 重构图
            img_recon = recon_images[i].cpu()
            img_recon = (img_recon + 1) / 2
            img_recon = img_recon.permute(1, 2, 0).numpy().clip(0, 1)
            axes[i//4, (i%4)*2+1].imshow(img_recon)
            axes[i//4, (i%4)*2+1].set_title('Reconstructed', fontsize=8)
            axes[i//4, (i%4)*2+1].axis('off')
        
        plt.tight_layout()
        plt.savefig('vae_reconstruction.png', dpi=150, bbox_inches='tight')
        print(f"📸 重构对比图已保存到: vae_reconstruction.png")
        plt.close()
    except Exception as e:
        print(f"⚠️  无法保存重构图像: {e}")
    
    print("\n" + "="*70)
    print("✅ VAE 训练完成!")
    print("="*70)
    print(f"\n📦 模型文件:")
    print(f"  最佳模型: vae_celeba_best.pth")
    print(f"  最终模型: vae_celeba_final.pth")
    print(f"\n🎯 使用方法:")
    print(f"  from train_celeba_vae import CelebA_VAE")
    print(f"  vae = CelebA_VAE(latent_dim=128).to(device)")
    print(f"  vae.load_state_dict(torch.load('vae_celeba_best.pth')['model_state_dict'])")
    print(f"  images = vae.generate(1000, device)")
    print()