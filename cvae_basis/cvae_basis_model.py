"""
CVAE 模型 - 用于晶胞参数生成（基于对称基分解）

输入: 118维元素编码 + 6维S坐标（sqrt(L^TL)在6个基上的系数）
输出: 6维重构坐标（已乘掩码）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionEncoder(nn.Module):
    """条件编码器: 118维 -> 32维"""

    def __init__(self, cond_dim=118, cond_embed_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(cond_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, cond_embed_dim)
        )

    def forward(self, c):
        return self.encoder(c)


class Encoder(nn.Module):
    """编码器: 输入(6) + 条件编码(32) -> 隐空间参数(16维)"""

    def __init__(self, input_dim=6, cond_embed_dim=32, latent_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim + cond_embed_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)

    def forward(self, x, c_embed):
        h = torch.cat([x, c_embed], dim=-1)
        h = self.net(h)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


class Decoder(nn.Module):
    """
    解码器: 隐变量(16) + 条件编码(32) -> 输出(6坐标 + 6掩码)
    - 坐标头: 线性输出，无约束
    - 掩码头: Sigmoid输出，范围[0,1]
    """

    def __init__(self, latent_dim=16, cond_embed_dim=32, output_dim=6):
        super().__init__()
        # 共享网络
        self.shared = nn.Sequential(
            nn.Linear(latent_dim + cond_embed_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        # 坐标头（无约束，线性输出）
        self.coord_head = nn.Sequential(
            nn.Linear(128, output_dim)
        )
        # 掩码头（sigmoid输出 [0,1]）
        self.mask_head = nn.Sequential(
            nn.Linear(128, output_dim),
            nn.Sigmoid()
        )

    def forward(self, z, c_embed):
        """
        Returns:
            coords: (batch, output_dim) 原始坐标（无约束）
            masks:  (batch, output_dim) 掩码值 [0,1]
        """
        h = torch.cat([z, c_embed], dim=-1)
        h = self.shared(h)
        coords = self.coord_head(h)
        masks = self.mask_head(h)
        return coords, masks


class CVAE(nn.Module):
    """
    条件变分自编码器 - 带掩码机制
    - 输入: 6维S坐标（真实值）
    - 输出: 6维重构坐标（已乘掩码）
    - 掩码: 模型自动学习哪些基应该被激活
    """

    def __init__(self, cond_dim=118, input_dim=6, latent_dim=16, cond_embed_dim=32):
        super().__init__()

        self.latent_dim = latent_dim
        self.cond_embed_dim = cond_embed_dim
        self.input_dim = input_dim

        self.cond_encoder = ConditionEncoder(cond_dim, cond_embed_dim)
        self.encoder = Encoder(input_dim, cond_embed_dim, latent_dim)
        self.decoder = Decoder(latent_dim, cond_embed_dim, input_dim)

    def reparameterize(self, mu, logvar):
        """重参数化技巧"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, c):
        """
        Args:
            x: (batch, input_dim) - 真实S坐标（目标值）
            c: (batch, cond_dim) - 118维元素编码

        Returns:
            x_recon: (batch, input_dim) - 重构坐标（已乘掩码）
            masks:   (batch, input_dim) - 掩码值 [0,1]
            mu:      (batch, latent_dim)
            logvar:  (batch, latent_dim)
        """
        c_embed = self.cond_encoder(c)
        mu, logvar = self.encoder(x, c_embed)
        z = self.reparameterize(mu, logvar)
        coords, masks = self.decoder(z, c_embed)
        x_recon = coords * masks  # 掩码乘到坐标上
        return x_recon, masks, mu, logvar

    def predict(self, c, num_samples=1, return_separate=False):
        """
        给定条件进行预测/生成

        Args:
            c: (batch, cond_dim) 条件
            num_samples: 每个条件生成的样本数
            return_separate: 是否返回原始坐标和掩码

        Returns:
            samples: (batch, num_samples, input_dim) 生成的S坐标（已乘掩码）
            (可选) coords_raw, masks: 原始坐标和掩码
        """
        self.eval()
        with torch.no_grad():
            c_embed = self.cond_encoder(c)
            batch_size = c.shape[0]

            # 采样隐变量
            z = torch.randn(batch_size, num_samples, self.latent_dim).to(c.device)
            c_embed_expanded = c_embed.unsqueeze(1).expand(-1, num_samples, -1)
            z = z.reshape(-1, self.latent_dim)
            c_embed_expanded = c_embed_expanded.reshape(-1, self.cond_embed_dim)

            coords, masks = self.decoder(z, c_embed_expanded)
            coords = coords.reshape(batch_size, num_samples, -1)
            masks = masks.reshape(batch_size, num_samples, -1)
            samples = coords * masks

        if return_separate:
            return samples, coords, masks
        return samples

    def get_mask_sparsity(self, c):
        """获取给定条件下的平均掩码稀疏度（用于监控）"""
        self.eval()
        with torch.no_grad():
            c_embed = self.cond_encoder(c)
            # 用零向量作为x输入，只为了过encoder得到z？不对，需要z
            # 简化：用随机z
            batch_size = c.shape[0]
            z = torch.randn(batch_size, self.latent_dim).to(c.device)
            _, masks = self.decoder(z, c_embed)
            return masks.mean().item()


def cvae_loss(x_recon, x_target, mu, logvar,
              coeff_weights=[1.0, 10.0, 10.0, 20.0, 20.0, 20.0],
              beta=0.01, mse_weight=0.5):
    weights = torch.tensor(coeff_weights, device=x_recon.device)
    weights = weights / weights.mean()

    mse_loss = torch.mean(weights * (x_recon - x_target) ** 2)
    mae_loss = torch.mean(weights * torch.abs(x_recon - x_target))
    recon_loss = mse_weight * mse_loss + (1 - mse_weight) * mae_loss

    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()

    return recon_loss + beta * kl_loss, recon_loss, kl_loss


def cvae_loss_with_sparsity(x_recon, x_target, mu, logvar, masks,
                            beta=0.01, mse_weight=0.5, sparsity_weight=0.001):
    """
    带稀疏正则化的损失函数

    Args:
        masks: 掩码值 (batch, 6)
        sparsity_weight: 稀疏正则化权重（L1惩罚，鼓励掩码接近0）
    """
    # 基础损失
    total_loss, recon_loss, kl_loss = cvae_loss(
        x_recon, x_target, mu, logvar, beta, mse_weight
    )

    # 稀疏正则化（L1）
    sparsity_loss = torch.mean(masks)
    total_loss = total_loss + sparsity_weight * sparsity_loss

    return total_loss, recon_loss, kl_loss, sparsity_loss


def count_parameters(model):
    """统计模型参数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    module_params = {}
    for name, module in model.named_children():
        module_params[name] = sum(p.numel() for p in module.parameters())

    return total_params, trainable_params, module_params


def print_model_summary(model):
    """打印详细的模型参数统计"""
    print("=" * 60)
    print("模型架构参数统计")
    print("=" * 60)

    total_params, trainable_params, module_params = count_parameters(model)

    print(f"\n{'模块':<20} {'参数量':<15} {'占比':<10}")
    print("-" * 60)
    for name, params in module_params.items():
        ratio = params / total_params * 100
        print(f"{name:<20} {params:<15,} {ratio:<10.2f}%")

    print("-" * 60)
    print(f"{'总计':<20} {total_params:<15,} {'100.00%':<10}")
    print(f"{'可训练参数':<20} {trainable_params:<15,}")
    print("=" * 60)

    print("\n各层详细参数:")
    print("-" * 60)
    for name, param in model.named_parameters():
        print(f"{name:<40} {param.numel():>12,} params | shape: {list(param.shape)}")


if __name__ == "__main__":
    # 创建模型
    model = CVAE(cond_dim=118, input_dim=6, latent_dim=16, cond_embed_dim=32)

    # 打印参数统计
    print_model_summary(model)

    # 测试前向传播
    batch_size = 32
    x = torch.randn(batch_size, 6)   # S坐标可以是任意实数
    c = torch.rand(batch_size, 118)

    x_recon, masks, mu, logvar = model(x, c)

    print(f"\n前向传播测试:")
    print(f"输入 x shape: {x.shape}")
    print(f"条件 c shape: {c.shape}")
    print(f"重构 x_recon shape: {x_recon.shape}")
    print(f"掩码 masks shape: {masks.shape}")
    print(f"掩码范围: [{masks.min().item():.4f}, {masks.max().item():.4f}]")
    print(f"mu shape: {mu.shape}")
    print(f"logvar shape: {logvar.shape}")

    # 计算损失
    loss, recon_loss, kl_loss = cvae_loss(x_recon, x, mu, logvar)
    print(f"\n损失值:")
    print(f"总损失: {loss.item():.4f}")
    print(f"重构损失: {recon_loss.item():.4f}")
    print(f"KL损失: {kl_loss.item():.4f}")

    # 测试预测
    samples = model.predict(c, num_samples=5)
    print(f"\n预测样本 shape: {samples.shape}")

    # 测试返回分离的坐标和掩码
    samples, coords_raw, masks_raw = model.predict(c, num_samples=5, return_separate=True)
    print(f"原始坐标 shape: {coords_raw.shape}")
    print(f"原始掩码 shape: {masks_raw.shape}")

    # 测试稀疏损失
    loss_sparse, recon_loss, kl_loss, sp_loss = cvae_loss_with_sparsity(
        x_recon, x, mu, logvar, masks, sparsity_weight=0.001
    )
    print(f"\n带稀疏正则化的损失:")
    print(f"总损失: {loss_sparse.item():.4f}")
    print(f"稀疏损失: {sp_loss.item():.4f}")