#!/usr/bin/env python3
"""
批量晶体结构精修工具（筛选版 + 断点续跑 v2 + 批量FNO推理加速）
- 通过检查输出文件夹中已存在的化学式子文件夹来判断进度
- 批量FNO推理加速（核心优化：10-20x加速）
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import shutil
import json
import warnings
warnings.filterwarnings('ignore')

# ===================== 路径配置 =====================
PROJECT_ROOT = '/data5/store1/yzj/CrystalFNO'
FNO_DIR = os.path.join(PROJECT_ROOT, 'fno')
DATA_PROCESS_DIR = os.path.join(PROJECT_ROOT, 'data_process')

# 添加项目路径
sys.path.append(FNO_DIR)
sys.path.append(PROJECT_ROOT)
sys.path.append(DATA_PROCESS_DIR)

# 导入FNO模型
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from fno.fno_model import FNO3d


# =====================
# 设置设备
# =====================
os.environ['CUDA_VISIBLE_DEVICES'] = '3'

if torch.cuda.is_available():
    device = torch.device("cuda:3")
    print(f"可用GPU数量: {torch.cuda.device_count()}")
    print(f"使用设备: {device}")
    print(f"实际使用的GPU: {os.environ['CUDA_VISIBLE_DEVICES']}")
else:
    device = torch.device("cpu")
    print("使用CPU")


# ===================== 模型路径配置 =====================
MODEL_PATHS = {
    'num': os.path.join(FNO_DIR, 'training_output_num/model/best_model.pth'),
    'density': os.path.join(FNO_DIR, 'training_output_Z/model/best_model.pth'),
}


# ===================== 元素编码 =====================
def encode_formula_to_vector(formula):
    """根据化学式生成 118 维元素编码"""
    ELEMENT_ORDER = {
        'H': 0, 'He': 1, 'Li': 2, 'Be': 3, 'B': 4, 'C': 5, 'N': 6, 'O': 7,
        'F': 8, 'Ne': 9, 'Na': 10, 'Mg': 11, 'Al': 12, 'Si': 13, 'P': 14,
        'S': 15, 'Cl': 16, 'Ar': 17, 'K': 18, 'Ca': 19, 'Sc': 20, 'Ti': 21,
        'V': 22, 'Cr': 23, 'Mn': 24, 'Fe': 25, 'Co': 26, 'Ni': 27, 'Cu': 28,
        'Zn': 29, 'Ga': 30, 'Ge': 31, 'As': 32, 'Se': 33, 'Br': 34, 'Kr': 35,
        'Rb': 36, 'Sr': 37, 'Y': 38, 'Zr': 39, 'Nb': 40, 'Mo': 41, 'Tc': 42,
        'Ru': 43, 'Rh': 44, 'Pd': 45, 'Ag': 46, 'Cd': 47, 'In': 48, 'Sn': 49,
        'Sb': 50, 'Te': 51, 'I': 52, 'Xe': 53, 'Cs': 54, 'Ba': 55, 'La': 56,
        'Ce': 57, 'Pr': 58, 'Nd': 59, 'Pm': 60, 'Sm': 61, 'Eu': 62, 'Gd': 63,
        'Tb': 64, 'Dy': 65, 'Ho': 66, 'Er': 67, 'Tm': 68, 'Yb': 69, 'Lu': 70,
        'Hf': 71, 'Ta': 72, 'W': 73, 'Re': 74, 'Os': 75, 'Ir': 76, 'Pt': 77,
        'Au': 78, 'Hg': 79, 'Tl': 80, 'Pb': 81, 'Bi': 82, 'Po': 83, 'At': 84,
        'Rn': 85, 'Fr': 86, 'Ra': 87, 'Ac': 88, 'Th': 89, 'Pa': 90, 'U': 91,
        'Np': 92, 'Pu': 93, 'Am': 94, 'Cm': 95, 'Bk': 96, 'Cf': 97, 'Es': 98,
        'Fm': 99, 'Md': 100, 'No': 101, 'Lr': 102, 'Rf': 103, 'Db': 104,
        'Sg': 105, 'Bh': 106, 'Hs': 107, 'Mt': 108, 'Ds': 109, 'Rg': 110,
        'Cn': 111, 'Nh': 112, 'Fl': 113, 'Mc': 114, 'Lv': 115, 'Ts': 116,
        'Og': 117
    }

    import re
    pattern = r'([A-Z][a-z]?)(\d*\.?\d*)'
    matches = re.findall(pattern, formula.replace(' ', ''))

    element_counts = {}
    for element, count in matches:
        cnt = int(float(count)) if count else 1
        element_counts[element] = element_counts.get(element, 0) + cnt

    vector = np.zeros(118, dtype=np.float32)
    for element, count in element_counts.items():
        if element in ELEMENT_ORDER:
            idx = ELEMENT_ORDER[element]
            vector[idx] = count

    return vector


# ===================== 周期性距离工具 =====================
def periodic_distance_squared(p1_frac, p2_frac, lattice_vectors):
    """周期性距离平方（标量版本）"""
    G = lattice_vectors.T @ lattice_vectors
    min_dist_sq = float('inf')

    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            for dz in [-1, 0, 1]:
                p2_mirror = p2_frac + np.array([dx, dy, dz])
                delta = p1_frac - p2_mirror
                dist_sq = delta @ G @ delta
                if dist_sq < min_dist_sq:
                    min_dist_sq = dist_sq
    return min_dist_sq


def compute_periodic_distance_matrix(positions_frac, grid_points_frac, lattice_vectors):
    """向量化计算所有原子到所有网格点的周期性距离平方"""
    delta_frac = positions_frac[:, None, :] - grid_points_frac[None, :, :]
    delta_frac = delta_frac - np.round(delta_frac)
    delta_cart = delta_frac @ lattice_vectors.T
    dist_sq = np.sum(delta_cart ** 2, axis=2)
    return dist_sq


# ===================== 峰值检测 =====================
def get_periodic_3x3_neighborhood(density, i, j, k):
    """获取 3×3×3 周期性邻域"""
    gs = density.shape[0]
    idx_i = [(i-1) % gs, i % gs, (i+1) % gs]
    idx_j = [(j-1) % gs, j % gs, (j+1) % gs]
    idx_k = [(k-1) % gs, k % gs, (k+1) % gs]
    return density[np.ix_(idx_i, idx_j, idx_k)]


def find_cubic_peaks(density_field: np.ndarray):
    """立方体邻域峰值检测"""
    gs = density_field.shape[0]
    peaks = []

    for i in range(gs):
        for j in range(gs):
            for k in range(gs):
                center = density_field[i, j, k]
                neighbor = get_periodic_3x3_neighborhood(density_field, i, j, k)
                neighbor_flat = neighbor.flatten()
                neighbor_values = np.delete(neighbor_flat, 13)

                if np.all(center > neighbor_values):
                    frac_coords = np.array([(i+0.5)/gs, (j+0.5)/gs, (k+0.5)/gs])
                    peaks.append({
                        'frac_coords': frac_coords,
                        'density_value': center,
                        'voxel_idx': (i, j, k)
                    })
    return peaks


def build_ellipsoid_candidate_set(peaks, lattice_vectors, num_needed,
                                   initial_c, sigma, c_step, min_c):
    """椭球邻域候选集构建"""
    sorted_peaks = sorted(peaks, key=lambda x: x['density_value'], reverse=True)
    c_current = initial_c

    while c_current >= min_c:
        candidates = []
        exclusion_radius_sq = (2 * c_current * sigma) ** 2

        for peak in sorted_peaks:
            if len(candidates) >= num_needed:
                break

            too_close = False
            for cand in candidates:
                dist_sq = periodic_distance_squared(peak['frac_coords'],
                                                   cand['frac_coords'],
                                                   lattice_vectors)
                if dist_sq < exclusion_radius_sq:
                    too_close = True
                    break

            if not too_close:
                candidates.append(peak)

        if len(candidates) >= num_needed:
            return candidates[:num_needed], c_current

        c_current -= c_step

    return [], c_current


def get_quad_values(peaks, pred_num, pred_density):
    """查询密度值"""
    quad_list = []
    for peak in peaks:
        i, j, k = peak['voxel_idx']
        quad_list.append({
            'num': pred_num[i, j, k],
            'density': pred_density[i, j, k],
        })
    return quad_list


# ===================== 元素分配 =====================
def parse_formula(formula: str):
    """解析化学式，返回元素列表"""
    import re
    pattern = r'([A-Z][a-z]?)(\d*\.?\d*)'
    matches = re.findall(pattern, formula.replace(' ', ''))

    elements = []
    for element, count in matches:
        cnt = int(float(count)) if count else 1
        elements.extend([element] * cnt)

    return elements


def assign_elements_by_density(candidates, quad_values, formula):
    """按 density 值降序分配元素"""
    elements = parse_formula(formula)
    sorted_indices = np.argsort([q['density'] for q in quad_values])[::-1]

    pred_atoms = []
    for idx in sorted_indices:
        if isinstance(candidates, np.ndarray):
            frac_coords = candidates[idx]
        else:
            frac_coords = candidates[idx]['frac_coords']

        pred_atoms.append({
            'element': elements[len(pred_atoms)],
            'frac_coords': frac_coords,
        })
    return pred_atoms


def assign_elements_by_weights(positions, weights, formula):
    """按权重降序分配元素"""
    elements = parse_formula(formula)
    sorted_indices = np.argsort(weights)[::-1]

    atoms = []
    for idx in sorted_indices:
        atoms.append({
            'element': elements[len(atoms)],
            'frac_coords': positions[idx].copy()
        })
    return atoms


# ===================== 密度重建（向量化） =====================
def compute_gaussian_kernel_matrix(positions, grid_points, lattice_vectors, sigma=0.5):
    """向量化计算高斯核矩阵"""
    sigma_sq = sigma * sigma
    norm = (2 * np.pi * sigma_sq) ** 1.5

    dist_sq = compute_periodic_distance_matrix(positions, grid_points, lattice_vectors)
    K = np.exp(-dist_sq / (2 * sigma_sq)) / norm

    return K


def reconstruct_density_from_kernel(K, weights=None):
    """从核矩阵重建密度场（直接除以总和归一化）"""
    if weights is None:
        density_flat = np.sum(K, axis=0)
    else:
        density_flat = weights @ K

    total = np.sum(density_flat)
    if total > 0:
        density_flat = density_flat / total

    grid_size = int(round(K.shape[1] ** (1/3)))
    return density_flat.reshape(grid_size, grid_size, grid_size)


# ===================== 位置优化器 =====================
class PositionOptimizer:
    def __init__(self, lattice_vectors, grid_size=32, sigma=0.5, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.grid_size = grid_size
        self.sigma = sigma
        self.sigma_sq = sigma ** 2
        self.norm = (2 * np.pi * self.sigma_sq) ** 1.5

        self.lattice_vectors = torch.tensor(lattice_vectors, dtype=torch.float32, device=self.device)
        self.grid_points_frac = self._generate_grid_points()

    def _generate_grid_points(self):
        centers = torch.linspace(0.5/self.grid_size, 1-0.5/self.grid_size,
                                 self.grid_size, device=self.device)
        x, y, z = torch.meshgrid(centers, centers, centers, indexing='ij')
        return torch.stack([x.flatten(), y.flatten(), z.flatten()], dim=1)

    def _periodic_distance_sq(self, atom_positions):
        delta_frac = atom_positions[:, None, :] - self.grid_points_frac[None, :, :]
        delta_frac = delta_frac - torch.round(delta_frac)
        delta_cart = torch.matmul(delta_frac, self.lattice_vectors)
        dist_sq = torch.sum(delta_cart ** 2, dim=2)
        return dist_sq

    def compute_density(self, atom_positions):
        dist_sq = self._periodic_distance_sq(atom_positions)
        K = torch.exp(-dist_sq / (2 * self.sigma_sq)) / self.norm
        density_flat = torch.sum(K, dim=0)
        total = torch.sum(density_flat)
        if total > 0:
            density_flat = density_flat / total
        return density_flat.reshape(self.grid_size, self.grid_size, self.grid_size)

    def compute_loss(self, atom_positions, target_density):
        pred_density = self.compute_density(atom_positions)
        loss = torch.mean(torch.abs(pred_density - target_density))
        return loss, pred_density

    def optimize(self, initial_positions, target_density, lr=0.01, max_iter=300, patience=30):
        positions = torch.tensor(initial_positions, dtype=torch.float32,
                                 device=self.device, requires_grad=True)
        target = torch.tensor(target_density, dtype=torch.float32, device=self.device)

        optimizer = optim.Adam([positions], lr=lr)
        loss_history = []
        best_loss = float('inf')
        patience_counter = 0
        best_positions = positions.clone()

        for iteration in range(max_iter):
            optimizer.zero_grad()
            loss, _ = self.compute_loss(positions, target)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                positions.data = torch.fmod(positions.data, 1.0)
                positions.data[positions.data < 0] += 1.0

            loss_value = loss.item()
            loss_history.append(loss_value)

            if loss_value < best_loss - 1e-8:
                best_loss = loss_value
                best_positions = positions.clone()
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                break

        return best_positions.detach().cpu().numpy(), best_loss, loss_history


# ===================== 权重优化器 =====================
class WeightOptimizer:
    def __init__(self, lattice_vectors, positions, grid_size=32, sigma=0.5, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.grid_size = grid_size
        self.sigma = sigma
        self.sigma_sq = sigma ** 2
        self.norm = (2 * np.pi * self.sigma_sq) ** 1.5
        self.N_atoms = len(positions)

        self.lattice_vectors = torch.tensor(lattice_vectors, dtype=torch.float32, device=self.device)
        self.positions = torch.tensor(positions, dtype=torch.float32, device=self.device)
        self.grid_points_frac = self._generate_grid_points()
        self.dist_sq = self._precompute_dist_sq()

    def _generate_grid_points(self):
        centers = torch.linspace(0.5/self.grid_size, 1-0.5/self.grid_size,
                                 self.grid_size, device=self.device)
        x, y, z = torch.meshgrid(centers, centers, centers, indexing='ij')
        return torch.stack([x.flatten(), y.flatten(), z.flatten()], dim=1)

    def _precompute_dist_sq(self):
        delta_frac = self.positions[:, None, :] - self.grid_points_frac[None, :, :]
        delta_frac = delta_frac - torch.round(delta_frac)
        delta_cart = torch.matmul(delta_frac, self.lattice_vectors)
        dist_sq = torch.sum(delta_cart ** 2, dim=2)
        return dist_sq

    def compute_density(self, weights):
        K = torch.exp(-self.dist_sq / (2 * self.sigma_sq)) / self.norm
        density_flat = weights @ K
        total = torch.sum(density_flat)
        if total > 0:
            density_flat = density_flat / total
        return density_flat.reshape(self.grid_size, self.grid_size, self.grid_size)

    def compute_loss(self, weights, target_density):
        pred_density = self.compute_density(weights)
        loss = torch.mean(torch.abs(pred_density - target_density))
        return loss, pred_density

    def optimize(self, initial_weights, target_density, lr=0.0001, max_iter=300, patience=30):
        weights = torch.tensor(initial_weights, dtype=torch.float32, device=self.device, requires_grad=True)
        target = torch.tensor(target_density, dtype=torch.float32, device=self.device)

        optimizer = optim.Adam([weights], lr=lr)
        loss_history = []
        best_loss = float('inf')
        best_weights = weights.clone()
        patience_counter = 0

        for iteration in range(max_iter):
            optimizer.zero_grad()
            loss, _ = self.compute_loss(weights, target)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                weights.data = torch.clamp(weights.data, min=0)

            loss_value = loss.item()
            loss_history.append(loss_value)

            if loss_value < best_loss - 1e-8:
                best_loss = loss_value
                best_weights = weights.clone()
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                break

        return best_weights.detach().cpu().numpy(), best_loss, loss_history


# ===================== 晶格向量计算 =====================
def get_lattice_vectors_from_params(a, b, c, alpha, beta, gamma):
    alpha_rad = np.radians(alpha)
    beta_rad = np.radians(beta)
    gamma_rad = np.radians(gamma)

    a_vec = np.array([a, 0.0, 0.0])
    b_vec = np.array([b * np.cos(gamma_rad), b * np.sin(gamma_rad), 0.0])

    c_x = c * np.cos(beta_rad)
    c_y = c * (np.cos(alpha_rad) - np.cos(beta_rad) * np.cos(gamma_rad)) / np.sin(gamma_rad)
    c_z = np.sqrt(c**2 - c_x**2 - c_y**2)

    c_vec = np.array([c_x, c_y, c_z])

    return np.vstack([a_vec, b_vec, c_vec])


# ===================== 模型加载 =====================
def load_models(device):
    models = {}
    for name, path in MODEL_PATHS.items():
        model = FNO3d(modes1=16, modes2=16, modes3=16, width=16, grid_size=32).to(device)
        checkpoint = torch.load(path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        models[name] = model
        print(f"  加载 {name} 模型: {path}")
    return models


# ===================== 批量FNO推理 =====================
def batch_predict_density_fields(models, lattice_encodings, element_encoding, device):
    """
    批量预测多个样本的密度场

    Args:
        models: 字典，包含 'num' 和 'density' 模型
        lattice_encodings: list of (118,) arrays 或 (B, 118) array
        element_encoding: (118,) array（所有样本共用）
        device: torch device

    Returns:
        pred_nums: (B, 32, 32, 32) numpy array
        pred_densities: (B, 32, 32, 32) numpy array
    """
    # 转换为numpy数组
    if isinstance(lattice_encodings, list):
        lattice_encodings = np.stack(lattice_encodings)

    batch_size = lattice_encodings.shape[0]
    lattice_tensor = torch.from_numpy(lattice_encodings).float().to(device)  # (B, 118)
    element_tensor = torch.from_numpy(np.stack([element_encoding] * batch_size)).float().to(device)  # (B, 118)

    with torch.no_grad():
        pred_num_batch = models['num'](lattice_tensor, element_tensor)         # (B, 1, 32, 32, 32)
        pred_density_batch = models['density'](lattice_tensor, element_tensor) # (B, 1, 32, 32, 32)

    # 移除channel维度并转换为numpy
    pred_nums = pred_num_batch.squeeze(1).cpu().numpy()           # (B, 32, 32, 32)
    pred_densities = pred_density_batch.squeeze(1).cpu().numpy()  # (B, 32, 32, 32)

    return pred_nums, pred_densities


# ===================== 可视化 =====================
def plot_density_comparison(pred_density, initial_density, optimized_density,
                             formula, sample_idx, l1_initial, l1_optimized, save_path):
    def compute_projections(d):
        return [d.sum(axis=0), d.sum(axis=1), d.sum(axis=2)]

    pred_proj = compute_projections(pred_density)
    initial_proj = compute_projections(initial_density)
    optimized_proj = compute_projections(optimized_density)

    fig, axes = plt.subplots(3, 3, figsize=(14, 12))
    fig.suptitle(f'{formula} (Sample {sample_idx})\nDensity Field Comparison', fontsize=14)

    row_titles = ['Predicted Density', 'Initial Fit', 'After Position Optimization']
    col_titles = ['X Projection', 'Y Projection', 'Z Projection']
    l1_values = [0, l1_initial, l1_optimized]
    row_projs = [pred_proj, initial_proj, optimized_proj]

    for row in range(3):
        current = row_projs[row]
        vmin = min(p.min() for p in current)
        vmax = max(p.max() for p in current)
        for col in range(3):
            ax = axes[row, col]
            im = ax.imshow(current[col], cmap='viridis', vmin=vmin, vmax=vmax)
            if row == 0:
                ax.set_title(col_titles[col], fontsize=11)
            if col == 0:
                ax.set_ylabel(f'{row_titles[row]}\nL1={l1_values[row]:.3e}', fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        cbar_ax = fig.add_axes([0.92, 0.74 - row*0.28, 0.02, 0.12])
        fig.colorbar(im, cax=cbar_ax, label='Density')

    plt.tight_layout(rect=[0, 0, 0.88, 0.95])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_loss_curve(loss_history, title, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(loss_history, 'b-', linewidth=1.5)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('L1 Loss')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.text(0.02, 0.95, f'Final Loss: {loss_history[-1]:.3e}',
            transform=ax.transAxes, fontsize=10,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_atoms_txt(save_path, formula, sample_idx, lattice_params, positions, weights, atoms):
    a, b, c, alpha, beta, gamma = lattice_params

    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write(f"Formula: {formula}\n")
        f.write(f"Sample: {sample_idx}\n")
        f.write("=" * 80 + "\n\n")

        f.write("LATTICE PARAMETERS:\n")
        f.write("-" * 80 + "\n")
        f.write(f"  a = {a:.6f} Å\n")
        f.write(f"  b = {b:.6f} Å\n")
        f.write(f"  c = {c:.6f} Å\n")
        f.write(f"  α = {alpha:.4f}°\n")
        f.write(f"  β = {beta:.4f}°\n")
        f.write(f"  γ = {gamma:.4f}°\n\n")

        f.write("FINAL ATOM POSITIONS (after position optimization)\n")
        f.write("=" * 80 + "\n")
        f.write("ID  Element  Weight     X         Y         Z\n")
        f.write("-" * 80 + "\n")

        for i, (atom, pos, w) in enumerate(zip(atoms, positions, weights)):
            f.write(f"{i+1:3d}  {atom['element']:6s}  {w:8.6f}  {pos[0]:8.5f}  {pos[1]:8.5f}  {pos[2]:8.5f}\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write(f"Optimized Weights (sum={np.sum(weights):.6f}):\n")
        f.write(f"  {[f'{w:.6f}' for w in weights]}\n")
        f.write("=" * 80 + "\n")


# ===================== 获取已处理的化学式（基于输出文件夹） =====================
def get_processed_formulas(output_root):
    """通过检查输出文件夹中已存在的化学式子文件夹来判断哪些已经处理过"""
    if not os.path.exists(output_root):
        return set()

    processed = set()
    for item in os.listdir(output_root):
        item_path = os.path.join(output_root, item)
        if os.path.isdir(item_path):
            # 检查是否至少有一个 sample 子文件夹（表示处理过）
            has_sample = False
            try:
                for sub in os.listdir(item_path):
                    if sub.startswith('sample') and os.path.isdir(os.path.join(item_path, sub)):
                        has_sample = True
                        break
            except:
                pass
            if has_sample:
                processed.add(item)
    return processed


# ===================== 主处理函数 =====================
def process_formula(formula, formula_dir, models, args, device, output_root, keep_top_k=10):
    """处理一个化学式的所有样本，只保留最优的 keep_top_k 个"""

    # 收集所有样本
    sample_files = {}
    for file in os.listdir(formula_dir):
        if file.startswith('sample') and file.endswith('.npy'):
            if 'params' in file:
                sample_idx = int(file.replace('sample', '').replace('_params.npy', ''))
            else:
                sample_idx = int(file.replace('sample', '').replace('.npy', ''))
            sample_files[sample_idx] = sample_files.get(sample_idx, {})
            if 'params' in file:
                sample_files[sample_idx]['params'] = os.path.join(formula_dir, file)
            else:
                sample_files[sample_idx]['fourier'] = os.path.join(formula_dir, file)

    # 筛选完整样本
    valid_samples = []
    for idx, files in sample_files.items():
        if 'fourier' in files and 'params' in files:
            valid_samples.append({
                'sample_idx': idx,
                'fourier_path': files['fourier'],
                'params_path': files['params']
            })

    if len(valid_samples) == 0:
        print(f"  ⚠️ {formula}: 没有有效样本")
        return None

    print(f"\n  📊 {formula}: 共 {len(valid_samples)} 个样本，开始位置优化...")

    # ========== 批量FNO推理（核心优化） ==========
    # 1. 收集所有晶格编码和晶格参数
    all_lattice_encodings = []
    all_params = []
    for sample_info in valid_samples:
        all_lattice_encodings.append(np.load(sample_info['fourier_path']))
        all_params.append(np.load(sample_info['params_path']))

    # 2. 元素编码（所有样本共用）
    element_encoding = encode_formula_to_vector(formula)

    # 3. 批量推理（一次GPU调用替代N次）
    print(f"  🚀 批量FNO推理: {len(all_lattice_encodings)} 个样本...")
    pred_nums, pred_densities = batch_predict_density_fields(
        models, all_lattice_encodings, element_encoding, device
    )
    print(f"  ✅ 批量推理完成 ({(len(all_lattice_encodings))} 个样本)")

    # 预先生成网格点（所有样本共用）
    grid_points_frac = []
    for i in range(args.grid_size):
        for j in range(args.grid_size):
            for k in range(args.grid_size):
                frac = np.array([(i+0.5)/args.grid_size, (j+0.5)/args.grid_size, (k+0.5)/args.grid_size])
                grid_points_frac.append(frac)
    grid_points_frac = np.array(grid_points_frac)

    # 存储每个样本的 L1_opt
    sample_results = []

    # 遍历所有样本进行位置优化
    for i, sample_info in enumerate(tqdm(valid_samples, desc=f"  位置优化", leave=False)):
        sample_idx = sample_info['sample_idx']

        # 使用批量推理的结果（而不是每次单独推理）
        pred_num = pred_nums[i]
        pred_density = pred_densities[i]
        lattice_params = all_params[i]

        # 获取晶格向量
        a, b, c, alpha, beta, gamma = lattice_params
        lattice_vectors = get_lattice_vectors_from_params(a, b, c, alpha, beta, gamma)

        # 获取原子数量
        elements = parse_formula(formula)
        num_atoms = len(elements)

        # 峰值检测
        cubic_peaks = find_cubic_peaks(pred_num)
        if len(cubic_peaks) < num_atoms:
            continue

        candidates, _ = build_ellipsoid_candidate_set(
            cubic_peaks, lattice_vectors, num_atoms,
            args.initial_c, args.sigma, args.c_step, args.min_c
        )

        if len(candidates) < num_atoms:
            continue

        quad_values = get_quad_values(candidates, pred_num, pred_density)
        initial_atoms = assign_elements_by_density(candidates, quad_values, formula)
        initial_positions = np.array([a['frac_coords'] for a in initial_atoms])

        # 位置优化
        pos_optimizer = PositionOptimizer(lattice_vectors, args.grid_size, args.sigma, device)
        optimized_positions, l1_opt, pos_loss_history = pos_optimizer.optimize(
            initial_positions, pred_num,
            lr=args.pos_lr, max_iter=args.pos_max_iter, patience=args.pos_patience
        )

        sample_results.append({
            'sample_idx': sample_idx,
            'l1_opt': l1_opt,
            'optimized_positions': optimized_positions,
            'lattice_params': lattice_params,
            'lattice_vectors': lattice_vectors,
            'pred_num': pred_num,
            'pred_density': pred_density,
            'initial_positions': initial_positions,
            'pos_loss_history': pos_loss_history,
            'fourier_encoding': all_lattice_encodings[i],
            'element_encoding': element_encoding
        })

    if len(sample_results) == 0:
        print(f"  ❌ {formula}: 没有样本通过峰值检测")
        return None

    # 按 L1_opt 排序，取前 keep_top_k 个
    sample_results.sort(key=lambda x: x['l1_opt'])
    top_samples = sample_results[:keep_top_k]

    print(f"  ✅ {formula}: 保留 {len(top_samples)}/{len(sample_results)} 个最优样本 (L1范围: {top_samples[0]['l1_opt']:.4e} ~ {top_samples[-1]['l1_opt']:.4e})")

    # 创建输出目录
    formula_output_dir = os.path.join(output_root, sanitize_formula_for_folder(formula))
    os.makedirs(formula_output_dir, exist_ok=True)

    # 对保留的样本进行权重优化并保存
    for rank, sample in enumerate(top_samples):
        sample_idx = sample['sample_idx']

        # 构建输出目录
        temp_output_dir = os.path.join(formula_output_dir, f"sample{sample_idx}")
        os.makedirs(temp_output_dir, exist_ok=True)

        # 计算初始密度场
        K_init = compute_gaussian_kernel_matrix(sample['initial_positions'], grid_points_frac,
                                                 sample['lattice_vectors'], args.sigma)
        initial_density = reconstruct_density_from_kernel(K_init, weights=None)

        # 重建优化后密度场（不带权重）
        K_opt = compute_gaussian_kernel_matrix(sample['optimized_positions'], grid_points_frac,
                                                sample['lattice_vectors'], args.sigma)
        optimized_density = reconstruct_density_from_kernel(K_opt, weights=None)

        l1_initial = np.mean(np.abs(sample['pred_num'] - initial_density))

        # 查询初始权重
        initial_weights = []
        for pos in sample['optimized_positions']:
            i = int(pos[0] * args.grid_size)
            j = int(pos[1] * args.grid_size)
            k = int(pos[2] * args.grid_size)
            i = min(max(i, 0), args.grid_size - 1)
            j = min(max(j, 0), args.grid_size - 1)
            k = min(max(k, 0), args.grid_size - 1)
            initial_weights.append(sample['pred_density'][i, j, k])
        initial_weights = np.array(initial_weights)

        # 权重优化
        weight_optimizer = WeightOptimizer(sample['lattice_vectors'], sample['optimized_positions'],
                                            args.grid_size, args.sigma, device)
        optimized_weights, weight_loss, weight_loss_history = weight_optimizer.optimize(
            initial_weights, sample['pred_density'],
            lr=args.weight_lr, max_iter=args.weight_max_iter, patience=args.weight_patience
        )

        # 分配元素
        final_atoms = assign_elements_by_weights(sample['optimized_positions'], optimized_weights, formula)

        # 可视化
        comparison_path = os.path.join(temp_output_dir, "density_comparison.png")
        plot_density_comparison(
            sample['pred_num'], initial_density, optimized_density,
            formula, sample_idx, l1_initial, sample['l1_opt'], comparison_path
        )

        pos_loss_path = os.path.join(temp_output_dir, "loss_position.png")
        plot_loss_curve(sample['pos_loss_history'],
                        f'Position Optimization - {formula} Sample{sample_idx}', pos_loss_path)

        weight_loss_path = os.path.join(temp_output_dir, "loss_weight.png")
        plot_loss_curve(weight_loss_history,
                        f'Weight Optimization - {formula} Sample{sample_idx}', weight_loss_path)

        txt_path = os.path.join(temp_output_dir, "atoms.txt")
        save_atoms_txt(txt_path, formula, sample_idx, sample['lattice_params'],
                       sample['optimized_positions'], optimized_weights, final_atoms)

        # 复制原始生成文件到输出目录
        src_fourier = os.path.join(formula_dir, f"sample{sample_idx}.npy")
        src_params = os.path.join(formula_dir, f"sample{sample_idx}_params.npy")
        dst_fourier = os.path.join(temp_output_dir, f"sample{sample_idx}.npy")
        dst_params = os.path.join(temp_output_dir, f"sample{sample_idx}_params.npy")

        if os.path.exists(src_fourier):
            shutil.copy2(src_fourier, dst_fourier)
        if os.path.exists(src_params):
            shutil.copy2(src_params, dst_params)

    # 删除原始生成文件夹中未被保留的样本（节省空间）
    for sample in sample_results:
        if sample not in top_samples:
            sample_idx = sample['sample_idx']
            for ext in ['', '_params']:
                file_path = os.path.join(formula_dir, f"sample{sample_idx}{ext}.npy")
                if os.path.exists(file_path):
                    os.remove(file_path)

    return {
        'formula': formula,
        'total_samples': len(sample_results),
        'kept_samples': len(top_samples),
        'best_l1': top_samples[0]['l1_opt']
    }


def sanitize_formula_for_folder(formula):
    return formula.replace(' ', '_').replace('/', '_')


# ===================== 主函数 =====================
def main():
    import argparse

    parser = argparse.ArgumentParser(description='批量晶体结构精修（筛选版 + 断点续跑 v2 + 批量FNO推理加速）')

    parser.add_argument('--generated_dir', type=str,
                       default='/data5/store1/yzj/CrystalFNO/cvae_basis/generated_lattice',
                       help='CVAE生成结果目录')
    parser.add_argument('--output_root', type=str,
                       default='/data5/store1/yzj/CrystalFNO/postprocessor/generated_structure',
                       help='精修结果输出目录')
    parser.add_argument('--keep_top_k', type=int, default=10,
                       help='每个化学式保留的最优样本数')
    parser.add_argument('--max_formulas', type=int, default=None,
                       help='最大处理化学式数量（用于测试）')

    # 精修参数
    parser.add_argument('--initial_c', type=float, default=1.5)
    parser.add_argument('--c_step', type=float, default=0.1)
    parser.add_argument('--min_c', type=float, default=0.1)
    parser.add_argument('--sigma', type=float, default=0.5)
    parser.add_argument('--grid_size', type=int, default=32)
    parser.add_argument('--pos_lr', type=float, default=0.01)
    parser.add_argument('--pos_max_iter', type=int, default=300)
    parser.add_argument('--pos_patience', type=int, default=30)
    parser.add_argument('--weight_lr', type=float, default=0.0001)
    parser.add_argument('--weight_max_iter', type=int, default=300)
    parser.add_argument('--weight_patience', type=int, default=30)
    parser.add_argument('--device', type=str, default='cuda')

    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    os.makedirs(args.output_root, exist_ok=True)

    print("=" * 80)
    print("批量晶体结构精修（筛选版 + 断点续跑 v2 + 批量FNO推理加速）")
    print("=" * 80)
    print(f"生成数据目录: {args.generated_dir}")
    print(f"输出目录: {args.output_root}")
    print(f"每个化学式保留最优: {args.keep_top_k} 个样本")
    print("=" * 80)

    # 获取已处理的化学式（通过检查输出文件夹）
    processed_formulas = get_processed_formulas(args.output_root)
    if processed_formulas:
        print(f"\n📌 发现已处理的化学式: {len(processed_formulas)} 个，将跳过它们")
        for f in list(processed_formulas)[:10]:
            print(f"    - {f}")

    # 加载FNO模型
    print("\n加载FNO模型...")
    models = load_models(device)

    # 扫描所有化学式
    formulas = []
    for item in os.listdir(args.generated_dir):
        item_path = os.path.join(args.generated_dir, item)
        if os.path.isdir(item_path):
            formulas.append(item)

    print(f"\n找到 {len(formulas)} 个化学式")

    # 过滤已处理的
    remaining_formulas = [f for f in formulas if f not in processed_formulas]
    print(f"已处理: {len(processed_formulas)}，剩余: {len(remaining_formulas)}")

    if args.max_formulas:
        remaining_formulas = remaining_formulas[:args.max_formulas]
        print(f"限制处理前 {args.max_formulas} 个化学式")

    if len(remaining_formulas) == 0:
        print("\n✅ 所有化学式都已处理完成！")
        return

    print("\n开始精修...")
    print("-" * 80)

    # 统计
    success_count = 0
    fail_count = 0
    results_summary = []

    for idx, formula in enumerate(tqdm(remaining_formulas, desc="处理化学式")):
        formula_dir = os.path.join(args.generated_dir, formula)
        try:
            result = process_formula(formula, formula_dir, models, args, device, args.output_root, args.keep_top_k)
            if result:
                success_count += 1
                results_summary.append(result)
            else:
                fail_count += 1

            if (idx + 1) % 10 == 0:
                print(f"\n  📈 进度: 已完成 {idx+1}/{len(remaining_formulas)}，成功 {success_count}，失败 {fail_count}")

        except Exception as e:
            print(f"\n❌ 处理失败 {formula}: {e}")
            fail_count += 1
            import traceback
            traceback.print_exc()

    # 最终统计
    print("\n" + "=" * 80)
    print("精修完成！")
    print("=" * 80)
    print(f"本次处理: {len(remaining_formulas)} 个化学式")
    print(f"成功: {success_count}")
    print(f"失败: {fail_count}")
    print(f"输出目录: {args.output_root}")

    if results_summary:
        stats_path = os.path.join(args.output_root, "refinement_summary.json")
        with open(stats_path, 'w') as f:
            json.dump(results_summary, f, indent=2)
        print(f"\n详细统计保存至: {stats_path}")

        avg_l1 = np.mean([r['best_l1'] for r in results_summary])
        print(f"平均最佳 L1 损失: {avg_l1:.4e}")

    print("\n✅ 完成!")


if __name__ == "__main__":
    main()