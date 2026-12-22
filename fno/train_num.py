# 数密度矩阵训练

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
import random
from fno_model import FNO3d  # 导入 32³ 模型


# =====================
# 设置设备
# =====================
# 设置可见的 GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'

if torch.cuda.is_available():
    device = torch.device("cuda:2")
    print(f"可用GPU数量: {torch.cuda.device_count()}")
    print(f"使用设备: {device}")
    print(f"实际使用的GPU: {os.environ['CUDA_VISIBLE_DEVICES']}")
else:
    device = torch.device("cpu")
    print("使用CPU")


# =====================
# 路径设置（正确使用 train/val）
# =====================
base_dir = "/data5/store1/yzj/CrystalFNO"

# 训练数据路径
train_lattice_dir = f"{base_dir}/data_process/lattice_encoder/train"
train_element_dir = f"{base_dir}/data_process/element_encoder/train"
train_density_dir = f"{base_dir}/data_process/num_density_matrices/train"

# 验证数据路径
val_lattice_dir = f"{base_dir}/data_process/lattice_encoder/val"
val_element_dir = f"{base_dir}/data_process/element_encoder/val"
val_density_dir = f"{base_dir}/data_process/num_density_matrices/val"

# 输出目录
output_dir = f"{base_dir}/fno/training_output_num"
train_png_dir = f"{output_dir}/train_png"
val_png_dir = f"{output_dir}/val_png"
loss_png_dir = f"{output_dir}/loss_png"
model_save_dir = f"{output_dir}/model"

for d in [train_png_dir, val_png_dir, loss_png_dir, model_save_dir]:
    os.makedirs(d, exist_ok=True)


# =====================
# 数据集
# =====================
class CrystalDataset(Dataset):
    def __init__(self, lattice_dir, element_dir, density_dir, split="train"):
        self.lattice_dir = lattice_dir
        self.element_dir = element_dir
        self.density_dir = density_dir
        self.split = split

        lattice_files = [f for f in os.listdir(lattice_dir) if f.endswith('.npy')]
        self.material_ids = [f.replace('.npy', '') for f in lattice_files]

        self.valid_ids = []
        for material_id in self.material_ids:
            lattice_path = os.path.join(lattice_dir, f"{material_id}.npy")
            element_path = os.path.join(element_dir, f"{material_id}.npy")
            density_path = os.path.join(density_dir, f"{material_id}.npy")

            if os.path.exists(element_path) and os.path.exists(density_path):
                self.valid_ids.append(material_id)

        print(f"{split}数据集: 共 {len(self.valid_ids)} 个有效样本")

    def __len__(self):
        return len(self.valid_ids)

    def __getitem__(self, idx):
        material_id = self.valid_ids[idx]

        try:
            lattice = np.load(os.path.join(self.lattice_dir, f"{material_id}.npy")).astype(np.float32)
            element = np.load(os.path.join(self.element_dir, f"{material_id}.npy")).astype(np.float32)
            density = np.load(os.path.join(self.density_dir, f"{material_id}.npy")).astype(np.float32)

            # 验证形状
            assert lattice.shape == (6, 30), f"晶格参数形状错误: {lattice.shape}"
            assert element.shape == (118,), f"元素编码形状错误: {element.shape}"
            assert density.shape == (32, 32, 32), f"密度矩阵形状错误: {density.shape}"

            lattice_tensor = torch.from_numpy(lattice)
            element_tensor = torch.from_numpy(element)
            density_tensor = torch.from_numpy(density)

            return lattice_tensor, element_tensor, density_tensor, material_id

        except Exception as e:
            print(f"加载样本 {material_id} 失败: {e}")
            # 返回虚拟样本
            dummy_lattice = torch.zeros(6, 30)
            dummy_element = torch.zeros(118)
            dummy_element[0] = 1.0
            dummy_density = torch.zeros(32, 32, 32)
            return dummy_lattice, dummy_element, dummy_density, material_id


# =====================
# 数据加载器
# =====================
print("加载训练数据集...")
train_dataset = CrystalDataset(train_lattice_dir, train_element_dir, train_density_dir, "train")
print("加载验证数据集...")
val_dataset = CrystalDataset(val_lattice_dir, val_element_dir, val_density_dir, "val")

# 32³ 模型内存较大，适当减小 batch_size
batch_size = 120
val_batch_size = 20

train_loader = DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True,
    num_workers=4, pin_memory=True
)
val_loader = DataLoader(
    val_dataset, batch_size=val_batch_size, shuffle=False,
    num_workers=4, pin_memory=True
)

print(f"训练集大小: {len(train_dataset)}")
print(f"验证集大小: {len(val_dataset)}")


# =====================
# 模型和优化器
# =====================
print("初始化 32³ 模型...")
model = FNO3d(
    modes1=16,   # 32/2 = 16
    modes2=16,   # 32/2 = 16
    modes3=16,   # 32/2 + 1 = 17，但通常取小一点的值
    width=16,    # 增加宽度以保持表达能力
    grid_size=32
).to(device)

print(f"模型参数量: {model.count_parameters():,}")


# L1 损失函数
def compute_l1_loss(pred, target):
    l1_loss = torch.abs(pred - target)
    l1_loss = l1_loss.sum(dim=(1, 2, 3))
    return l1_loss.mean()


optimizer = optim.Adam(model.parameters(), lr=8e-4, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', patience=5, factor=0.8, min_lr=1e-8
)


# =====================
# 训练和验证函数
# =====================
def train_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0

    pbar = tqdm(loader, desc="训练")
    for lattices, elements, densities, _ in pbar:
        lattices = lattices.to(device)
        elements = elements.to(device)
        densities = densities.to(device)

        optimizer.zero_grad()

        output = model(lattices, elements)
        loss = compute_l1_loss(output, densities)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        batch_loss = loss.item()
        total_loss += batch_loss
        pbar.set_postfix({'loss': f'{batch_loss:.10f}'})

    return total_loss / len(loader)


def validate_epoch(model, loader):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        pbar = tqdm(loader, desc="验证")
        for lattices, elements, densities, _ in pbar:
            lattices = lattices.to(device)
            elements = elements.to(device)
            densities = densities.to(device)

            output = model(lattices, elements)
            loss = compute_l1_loss(output, densities)

            batch_loss = loss.item()
            total_loss += batch_loss
            pbar.set_postfix({'loss': f'{batch_loss:.10f}'})

    return total_loss / len(loader)


# =====================
# 可视化函数
# =====================
def plot_density_projections(real_density, pred_density, material_id, save_path, title_suffix=""):
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'Material: {material_id} {title_suffix}', fontsize=16)

    # 计算投影
    real_proj_x = real_density.sum(axis=0).cpu().numpy()
    real_proj_y = real_density.sum(axis=1).cpu().numpy()
    real_proj_z = real_density.sum(axis=2).cpu().numpy()

    pred_proj_x = pred_density.sum(axis=0).cpu().numpy()
    pred_proj_y = pred_density.sum(axis=1).cpu().numpy()
    pred_proj_z = pred_density.sum(axis=2).cpu().numpy()

    # 计算统一的颜色范围
    all_real = np.concatenate([real_proj_x.ravel(), real_proj_y.ravel(), real_proj_z.ravel()])
    all_pred = np.concatenate([pred_proj_x.ravel(), pred_proj_y.ravel(), pred_proj_z.ravel()])

    vmin_combined = min(np.percentile(all_real, 1), np.percentile(all_pred, 1))
    vmax_combined = max(np.percentile(all_real, 99), np.percentile(all_pred, 99))

    # 绘制真实投影
    for ax, proj, name in zip(axes[0], [real_proj_x, real_proj_y, real_proj_z], ['X', 'Y', 'Z']):
        im = ax.imshow(proj, cmap='viridis', vmin=vmin_combined, vmax=vmax_combined)
        ax.set_title(f"Real {name} Projection\nMin: {proj.min():.3e}, Max: {proj.max():.3e}")
        ax.set_xlabel(f'{name}2')
        ax.set_ylabel(f'{name}3')
        plt.colorbar(im, ax=ax)

    # 绘制预测投影
    for ax, proj, name in zip(axes[1], [pred_proj_x, pred_proj_y, pred_proj_z], ['X', 'Y', 'Z']):
        im = ax.imshow(proj, cmap='viridis', vmin=vmin_combined, vmax=vmax_combined)
        ax.set_title(f"Predicted {name} Projection\nMin: {proj.min():.3e}, Max: {proj.max():.3e}")
        ax.set_xlabel(f'{name}2')
        ax.set_ylabel(f'{name}3')
        plt.colorbar(im, ax=ax)

    # 计算 L1 损失
    if isinstance(real_density, torch.Tensor):
        real_tensor = real_density.unsqueeze(0) if real_density.dim() == 3 else real_density
        pred_tensor = pred_density.unsqueeze(0) if pred_density.dim() == 3 else pred_density
    else:
        real_tensor = torch.from_numpy(real_density).unsqueeze(0)
        pred_tensor = torch.from_numpy(pred_density).unsqueeze(0)

    l1_loss = torch.mean(torch.abs(pred_tensor - real_tensor)).item()

    # 统计信息
    real_sum = real_density.sum().item()
    pred_sum = pred_density.sum().item()
    real_min = real_density.min().item()
    pred_min = pred_density.min().item()
    real_max = real_density.max().item()
    pred_max = pred_density.max().item()

    info_text = f"Density Statistics:\n"
    info_text += f"Real: sum={real_sum:.6f}, min={real_min:.3e}, max={real_max:.3e}\n"
    info_text += f"Pred: sum={pred_sum:.6f}, min={pred_min:.3e}, max={pred_max:.3e}\n\n"
    info_text += f"Loss Metrics:\n"
    info_text += f"L1 Distance: {l1_loss:.6f}"

    plt.figtext(0.5, 0.01, info_text, ha='center', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_loss_curve(train_losses, val_losses, save_path):
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss', linewidth=2)
    plt.plot(val_losses, label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('L1 Loss')
    plt.title('Training and Validation Loss (32³ Model)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# =====================
# 训练循环
# =====================
num_epochs = 500
train_losses, val_losses = [], []
best_val_loss = float('inf')
patience_counter = 0
patience = 30

best_train_sample_ids = []
best_val_sample_ids = []

print("开始训练 32³ 模型...")
for epoch in range(num_epochs):
    print(f"\nEpoch {epoch+1}/{num_epochs}")
    print("-" * 50)

    train_loss = train_epoch(model, train_loader, optimizer)
    val_loss = validate_epoch(model, val_loader)

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    scheduler.step(val_loss)

    current_lr = optimizer.param_groups[0]['lr']
    print(f"训练损失: {train_loss:.10f} | 验证损失: {val_loss:.10f} | 学习率: {current_lr:.2e}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'best_val_loss': best_val_loss
        }

        torch.save(checkpoint, os.path.join(model_save_dir, 'best_model.pth'))
        print(f"✅ 保存最佳模型，验证损失: {val_loss:.10f}")

        # 可视化最佳模型
        model.eval()
        with torch.no_grad():
            # 随机选择训练样本
            train_batch_idx = random.randint(0, len(train_loader) - 1)
            for i, batch in enumerate(train_loader):
                if i == train_batch_idx:
                    lattices_train, elements_train, densities_train, material_ids_train = batch
                    break

            sample_idx = random.randint(0, len(material_ids_train) - 1)
            lattice_train = lattices_train[sample_idx:sample_idx+1].to(device)
            element_train = elements_train[sample_idx:sample_idx+1].to(device)
            output_train = model(lattice_train, element_train)

            best_train_sample_ids.append(material_ids_train[sample_idx])

            plot_density_projections(
                densities_train[sample_idx].cpu(), output_train[0].cpu(),
                f"{material_ids_train[sample_idx]}_best",
                os.path.join(train_png_dir, f'train_best_epoch_{epoch+1:03d}.png'),
                f'(Best Model - Epoch {epoch+1})'
            )

            # 随机选择验证样本
            val_batch_idx = random.randint(0, len(val_loader) - 1)
            for i, batch in enumerate(val_loader):
                if i == val_batch_idx:
                    lattices_val, elements_val, densities_val, material_ids_val = batch
                    break

            sample_idx = random.randint(0, len(material_ids_val) - 1)
            lattice_val = lattices_val[sample_idx:sample_idx+1].to(device)
            element_val = elements_val[sample_idx:sample_idx+1].to(device)
            output_val = model(lattice_val, element_val)

            best_val_sample_ids.append(material_ids_val[sample_idx])

            plot_density_projections(
                densities_val[sample_idx].cpu(), output_val[0].cpu(),
                f"{material_ids_val[sample_idx]}_best",
                os.path.join(val_png_dir, f'val_best_epoch_{epoch+1:03d}.png'),
                f'(Best Model - Epoch {epoch+1})'
            )
    else:
        patience_counter += 1
        print(f"🔄 未改进，耐心计数: {patience_counter}/{patience}")

    if patience_counter >= patience:
        print(f"\n⏹️  早停触发：{patience} 个 epoch 未改进")
        break

    # 定期保存检查点（每 10 个 epoch）
    if (epoch + 1) % 10 == 0:
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'best_val_loss': best_val_loss
        }

        checkpoint_path = os.path.join(model_save_dir, f'checkpoint_epoch_{epoch+1:03d}.pth')
        torch.save(checkpoint, checkpoint_path)
        print(f"📁 保存检查点: {checkpoint_path}")

        plot_loss_curve(train_losses, val_losses,
                        os.path.join(loss_png_dir, f'loss_curve_epoch_{epoch+1:03d}.png'))

        # 定期可视化训练样本
        model.eval()
        with torch.no_grad():
            # 可视化训练样本
            train_batch_idx = random.randint(0, len(train_loader) - 1)
            for i, batch in enumerate(train_loader):
                if i == train_batch_idx:
                    lattices_train, elements_train, densities_train, material_ids_train = batch
                    break

            sample_indices = random.sample(range(len(material_ids_train)), min(2, len(material_ids_train)))
            for j, sample_idx in enumerate(sample_indices):
                lattice_train = lattices_train[sample_idx:sample_idx+1].to(device)
                element_train = elements_train[sample_idx:sample_idx+1].to(device)
                output_train = model(lattice_train, element_train)

                plot_density_projections(
                    densities_train[sample_idx].cpu(), output_train[0].cpu(),
                    material_ids_train[sample_idx],
                    os.path.join(train_png_dir, f'train_epoch_{epoch+1:03d}_sample{j}.png'),
                    f'(Epoch {epoch+1})'
                )

            # 可视化验证样本
            val_batch_idx = random.randint(0, len(val_loader) - 1)
            for i, batch in enumerate(val_loader):
                if i == val_batch_idx:
                    lattices_val, elements_val, densities_val, material_ids_val = batch
                    break

            sample_indices = random.sample(range(len(material_ids_val)), min(2, len(material_ids_val)))
            for j, sample_idx in enumerate(sample_indices):
                lattice_val = lattices_val[sample_idx:sample_idx+1].to(device)
                element_val = elements_val[sample_idx:sample_idx+1].to(device)
                output_val = model(lattice_val, element_val)

                plot_density_projections(
                    densities_val[sample_idx].cpu(), output_val[0].cpu(),
                    material_ids_val[sample_idx],
                    os.path.join(val_png_dir, f'val_epoch_{epoch+1:03d}_sample{j}.png'),
                    f'(Epoch {epoch+1})'
                )

print("\n" + "=" * 60)
print("32³ 模型训练完成!")
print(f"最佳验证损失: {best_val_loss:.10f}")
print(f"总训练轮数: {len(train_losses)}")

# 打印最佳模型的可视化样本统计
print("\n最佳模型可视化样本统计:")
print(f"训练集样本ID: {list(set(best_train_sample_ids))}")
print(f"验证集样本ID: {list(set(best_val_sample_ids))}")
print(f"总不同训练样本数: {len(set(best_train_sample_ids))}")
print(f"总不同验证样本数: {len(set(best_val_sample_ids))}")

# 保存最终模型
final_checkpoint = {
    'epoch': len(train_losses),
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'scheduler_state_dict': scheduler.state_dict(),
    'train_loss': train_losses[-1] if train_losses else 0,
    'val_loss': val_losses[-1] if val_losses else 0,
    'train_losses': train_losses,
    'val_losses': val_losses,
    'best_val_loss': best_val_loss,
    'best_train_sample_ids': best_train_sample_ids,
    'best_val_sample_ids': best_val_sample_ids
}

torch.save(final_checkpoint, os.path.join(model_save_dir, 'final_model.pth'))
print("✅ 最终模型已保存")

# 最终验证
print("\n=== 最终验证 ===")
final_val_loss = validate_epoch(model, val_loader)
print(f"最终验证损失: {final_val_loss:.10f}")

# 绘制最终损失曲线
plot_loss_curve(train_losses, val_losses,
                os.path.join(loss_png_dir, 'final_loss_curve.png'))

print("\n=== 训练统计 ===")
if train_losses:
    print(f"最小训练损失: {min(train_losses):.10f}")
    print(f"最终训练损失: {train_losses[-1]:.10f}")
if val_losses:
    print(f"最小验证损失: {min(val_losses):.10f}")
    print(f"最终验证损失: {val_losses[-1]:.10f}")
print("=" * 60)
