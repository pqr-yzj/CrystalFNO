"""
train_cvae_basis.py
训练 CVAE 模型：输入 118 维元素编码 + 6 维基系数，输出重构的基系数
"""

import os
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from glob import glob
from torch.utils.data import WeightedRandomSampler
import json

from cvae_basis_model import CVAE, cvae_loss


# =====================
# 设置设备
# =====================
# 设置可见的 GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '3'

if torch.cuda.is_available():
    device = torch.device("cuda:3")
    print(f"可用GPU数量: {torch.cuda.device_count()}")
    print(f"使用设备: {device}")
    print(f"实际使用的GPU: {os.environ['CUDA_VISIBLE_DEVICES']}")
else:
    device = torch.device("cpu")
    print("使用CPU")


# ==================== 数据集 ====================
class CrystalBasisDataset(torch.utils.data.Dataset):
    def __init__(self, basis_dir, element_dir, split='train'):
        self.basis_dir = os.path.join(basis_dir, split)
        self.element_dir = os.path.join(element_dir, split)
        self.files = glob(os.path.join(self.basis_dir, "*_basis.npy"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        basis_path = self.files[idx]
        name = os.path.basename(basis_path).replace('_basis.npy', '')

        coeffs = np.load(basis_path).astype(np.float32)  # (6,)
        element_path = os.path.join(self.element_dir, f"{name}.npy")
        element_vec = np.load(element_path).astype(np.float32)  # (118,)

        return {
            'input': torch.from_numpy(np.concatenate([element_vec, coeffs])),  # 124
            'target': torch.from_numpy(coeffs),                                # 6
            'name': name
        }


def get_dataloaders(data_root, batch_size=128, num_workers=4, oversample_ratio=10.0):
    """
    oversample_ratio: 非90°样本的采样权重倍数
    """
    basis_dir = os.path.join(data_root, "cvae_basis", "lattice_basis")
    element_dir = os.path.join(data_root, "data_process", "element_encoder")

    loaders = {}

    for split in ['train', 'val', 'test']:
        if not os.path.exists(os.path.join(basis_dir, split)):
            loaders[split] = None
            print(f"{split}: not found")
            continue

        dataset = CrystalBasisDataset(basis_dir, element_dir, split)
        print(f"{split}: {len(dataset)} samples")

        if split == 'train' and oversample_ratio > 1.0:
            # 计算每个样本的权重
            sample_weights = []
            nonorthogonal_count = 0

            for i in range(len(dataset)):
                # 获取文件名，读取对应的 json 判断角度
                basis_path = dataset.files[i]
                name = os.path.basename(basis_path).replace('_basis.npy', '')
                json_path = os.path.join(data_root, "data", split, f"{name}.json")

                try:
                    with open(json_path, 'r') as f:
                        data = json.load(f)
                        p = data['cell_parameters']
                        # 判断是否非 90°
                        if p['alpha'] != 90 or p['beta'] != 90 or p['gamma'] != 90:
                            weight = oversample_ratio
                            nonorthogonal_count += 1
                        else:
                            weight = 1.0
                except:
                    weight = 1.0

                sample_weights.append(weight)

            print(f"  非90°样本: {nonorthogonal_count}, 采样权重: {oversample_ratio}")

            sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
            loader = torch.utils.data.DataLoader(
                dataset, batch_size=batch_size, sampler=sampler,
                num_workers=num_workers, pin_memory=True
            )
        else:
            loader = torch.utils.data.DataLoader(
                dataset, batch_size=batch_size, shuffle=(split == 'train'),
                num_workers=num_workers, pin_memory=True
            )

        loaders[split] = loader

    return loaders['train'], loaders['val'], loaders['test']


# ==================== 反求晶胞参数 ====================
def get_basis_matrices():
    B1 = np.eye(3)
    B2 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]])
    B3 = np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]])
    B4 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    B5 = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]])
    B6 = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
    return [B1/2, B2/5, B3/5, B4/100, B5/100, B6/100]


def coeffs_to_lattice_params(coeffs, length_norm=30.0):
    """6 维系数 -> 晶胞参数 (a,b,c,alpha,beta,gamma)"""
    B = get_basis_matrices()
    S = np.zeros((3, 3))
    for i in range(6):
        S += coeffs[i] * B[i]

    G = S @ S
    a_norm = np.sqrt(G[0, 0])
    b_norm = np.sqrt(G[1, 1])
    c_norm = np.sqrt(G[2, 2])

    a = a_norm * length_norm
    b = b_norm * length_norm
    c = c_norm * length_norm

    cos_alpha = np.clip(G[1, 2] / (b_norm * c_norm + 1e-8), -1, 1)
    cos_beta = np.clip(G[0, 2] / (a_norm * c_norm + 1e-8), -1, 1)
    cos_gamma = np.clip(G[0, 1] / (a_norm * b_norm + 1e-8), -1, 1)

    alpha = np.degrees(np.arccos(cos_alpha))
    beta = np.degrees(np.arccos(cos_beta))
    gamma = np.degrees(np.arccos(cos_gamma))

    return np.array([a, b, c, alpha, beta, gamma])


# ==================== 可视化 ====================
def plot_predictions(targets, preds, save_path, epoch=None):
    """画 2x3 散点图：a,b,c,α,β,γ"""
    params = ['a (Å)', 'b (Å)', 'c (Å)', 'α (°)', 'β (°)', 'γ (°)']
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, (ax, name) in enumerate(zip(axes, params)):
        ax.scatter(targets[:, i], preds[:, i], alpha=0.3, s=5, c='steelblue')
        ax.plot([targets[:, i].min(), targets[:, i].max()],
                [targets[:, i].min(), targets[:, i].max()], 'r--', lw=2)

        mae = np.mean(np.abs(targets[:, i] - preds[:, i]))
        ax.set_xlabel('True')
        ax.set_ylabel('Pred')
        ax.set_title(f'{name}\nMAE={mae:.4f}')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_masks(masks, save_path, epoch=None):
    """
    绘制掩码分布
    masks: (N, 6) 掩码值
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    mask_names = ['x1_mask', 'x2_mask', 'x3_mask', 'x4_mask', 'x5_mask', 'x6_mask']

    for i, (ax, name) in enumerate(zip(axes, mask_names)):
        ax.hist(masks[:, i], bins=50, alpha=0.7, color='steelblue', edgecolor='black')
        ax.axvline(masks[:, i].mean(), color='r', linestyle='--', label=f'mean={masks[:, i].mean():.3f}')
        ax.set_xlabel('Mask value')
        ax.set_ylabel('Frequency')
        ax.set_title(f'{name}')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle(f'Mask Distribution (Epoch {epoch})' if epoch else 'Mask Distribution')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_loss_curves(train_losses, val_losses, save_path, title):
    """绘制损失曲线"""
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, 'b-', label='Train', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Validation', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ==================== 训练 ====================
def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, total_recon, total_kl = 0, 0, 0

    for batch in loader:
        x = batch['target'].to(device)  # 基系数
        c = batch['input'][:, :118].to(device)

        optimizer.zero_grad()
        x_recon, masks, mu, logvar = model(x, c)

        loss, recon_loss, kl_loss = cvae_loss(
            x_recon, x, mu, logvar,
            coeff_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            beta=0.01, mse_weight=0.5
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        total_recon += recon_loss.item()
        total_kl += kl_loss.item()

    n = len(loader)
    return total_loss/n, total_recon/n, total_kl/n


def validate(model, loader, device, epoch=None, save_plot_dir=None):
    model.eval()
    total_loss, total_recon, total_kl = 0, 0, 0

    all_targets = []  # 基系数
    all_preds = []    # 基系数
    all_masks = []    # 掩码

    with torch.no_grad():
        for batch in loader:
            x = batch['target'].to(device)
            c = batch['input'][:, :118].to(device)

            x_recon, masks, mu, logvar = model(x, c)
            loss, recon_loss, kl_loss = cvae_loss(
                x_recon, x, mu, logvar,
                coeff_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                beta=0.01, mse_weight=0.5
            )

            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()

            all_targets.append(x.cpu().numpy())
            all_preds.append(x_recon.cpu().numpy())
            all_masks.append(masks.cpu().numpy())

    all_targets = np.concatenate(all_targets, axis=0)
    all_preds = np.concatenate(all_preds, axis=0)
    all_masks = np.concatenate(all_masks, axis=0)

    # 反求晶胞参数并画图
    if save_plot_dir:
        # 对比图目录
        compare_dir = os.path.join(save_plot_dir, "compare_plots")
        os.makedirs(compare_dir, exist_ok=True)
        # mask 图目录
        mask_dir = os.path.join(save_plot_dir, "mask_plots")
        os.makedirs(mask_dir, exist_ok=True)

        targets_lattice = np.array([coeffs_to_lattice_params(c) for c in all_targets])
        preds_lattice = np.array([coeffs_to_lattice_params(c) for c in all_preds])

        plot_predictions(targets_lattice, preds_lattice,
                        os.path.join(compare_dir, f"predictions_epoch_{epoch:04d}.png"), epoch)

        # 绘制掩码分布图
        plot_masks(all_masks, os.path.join(mask_dir, f"masks_epoch_{epoch:04d}.png"), epoch)

    n = len(loader)
    return total_loss/n, total_recon/n, total_kl/n, all_targets, all_preds


def main():
    data_root = "/data5/store1/yzj/CrystalFNO"
    save_dir = os.path.join(data_root, "cvae_basis", "training_output")
    os.makedirs(save_dir, exist_ok=True)
    model_dir = os.path.join(save_dir, "models")
    plot_dir = os.path.join(save_dir, "plots")
    loss_curve_dir = os.path.join(save_dir, "loss_curves")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)
    os.makedirs(loss_curve_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 加载数据
    print("\nLoading data...")
    train_loader, val_loader, test_loader = get_dataloaders(
        data_root, batch_size=128, oversample_ratio=30.0  # 非90°样本权重提高
    )

    # 模型
    model = CVAE(cond_dim=118, input_dim=6, latent_dim=16, cond_embed_dim=32).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.8, patience=10)

    print(f"\nModel params: {sum(p.numel() for p in model.parameters()):,}")

    # 训练
    best_val_loss = float('inf')
    patience = 50
    patience_counter = 0

    train_total_losses, val_total_losses = [], []
    train_recon_losses, val_recon_losses = [], []
    train_kl_losses, val_kl_losses = [], []

    for epoch in range(1, 10001):
        train_loss, train_recon, train_kl = train_epoch(model, train_loader, optimizer, device)
        train_total_losses.append(train_loss)
        train_recon_losses.append(train_recon)
        train_kl_losses.append(train_kl)

        val_loss, val_recon, val_kl, _, _ = validate(model, val_loader, device, epoch, plot_dir)
        val_total_losses.append(val_loss)
        val_recon_losses.append(val_recon)
        val_kl_losses.append(val_kl)

        scheduler.step(val_loss)

        print(f"Epoch {epoch:4d} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

        # 每 10 个 epoch 保存损失曲线
        if epoch % 10 == 0:
            plot_loss_curves(train_total_losses, val_total_losses,
                            os.path.join(loss_curve_dir, f"total_loss_epoch_{epoch:04d}.png"),
                            "Total Loss")
            plot_loss_curves(train_recon_losses, val_recon_losses,
                            os.path.join(loss_curve_dir, f"recon_loss_epoch_{epoch:04d}.png"),
                            "Reconstruction Loss")
            plot_loss_curves(train_kl_losses, val_kl_losses,
                            os.path.join(loss_curve_dir, f"kl_loss_epoch_{epoch:04d}.png"),
                            "KL Loss")

        # 早停
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(model_dir, "best_model.pth"))
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break

    # 测试
    print("\nLoading best model for test...")
    model.load_state_dict(torch.load(os.path.join(model_dir, "best_model.pth")))
    test_loss, test_recon, test_kl, test_targets, test_preds = validate(model, test_loader, device)

    # 测试集反求晶胞参数并画图
    test_targets_lattice = np.array([coeffs_to_lattice_params(c) for c in test_targets])
    test_preds_lattice = np.array([coeffs_to_lattice_params(c) for c in test_preds])

    compare_dir = os.path.join(plot_dir, "compare_plots")
    os.makedirs(compare_dir, exist_ok=True)
    plot_predictions(test_targets_lattice, test_preds_lattice, os.path.join(compare_dir, "predictions_test.png"))

    print(f"\nTest Loss: {test_loss:.6f}")
    print(f"Test Recon: {test_recon:.6f}")
    print(f"Test KL: {test_kl:.6f}")

    # 保存最终模型
    torch.save(model.state_dict(), os.path.join(model_dir, "final_model.pth"))
    print(f"\nSaved to {save_dir}")


if __name__ == "__main__":
    main()