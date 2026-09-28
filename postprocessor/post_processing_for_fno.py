#!/usr/bin/env python3
"""
晶体结构梯度优化精修工具 - 完整版（修改版）
修改点：
1. 权重优化：去掉求和为1的约束，只保留非负约束
2. 初始权重：不再进行归一化

流程：
1. 初步定位（峰值检测 + 椭球筛选）
2. 位置优化（梯度下降优化原子坐标，拟合 num 密度场）
3. 权重优化（梯度下降优化原子权重，拟合 Z 密度场，只加非负约束）
4. 评估与可视化（4×3对比图 + 损失曲线 + TXT结果）

输出（每个材料）：
- {id}_comparison.png       # 4×3 num密度场投影对比图
- {id}_loss_position.png    # 位置优化损失曲线
- {id}_loss_weight.png      # 权重优化损失曲线
- {id}_result.txt           # 详细结果（包含三阶段评估）
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import os
import re
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.optimize import linear_sum_assignment
from typing import List, Tuple, Dict, Optional
import argparse
import sys
import warnings
warnings.filterwarnings('ignore')

# ===================== 路径配置 =====================
# 项目根目录
PROJECT_ROOT = '/data5/store1/yzj/CrystalFNO'

# 数据路径
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
DATA_PROCESS_DIR = os.path.join(PROJECT_ROOT, 'data_process')
FNO_DIR = os.path.join(PROJECT_ROOT, 'fno')
OUT_DIR = os.path.join(PROJECT_ROOT, 'postprocessor')

# 添加必要的路径到 sys.path
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, DATA_PROCESS_DIR)
sys.path.insert(0, FNO_DIR)

# 导入依赖模块
from data_process.num_density import load_json_crystal
from data_process.atomic_data import atomic_features
from fno.fno_model import FNO3d


# ===================== 参数解析 =====================
def parse_args():
    parser = argparse.ArgumentParser(description='晶体结构梯度优化精修工具（位置+权重双优化）')

    # 数据参数
    parser.add_argument('--dataset', type=str, default='test',
                       choices=['train', 'test', 'val'], help='数据集')
    parser.add_argument('--max_samples', type=int, default=None, help='最大处理样本数')

    # 初步定位参数
    parser.add_argument('--initial_c', type=float, default=1.5, help='椭球筛选初始c参数')
    parser.add_argument('--c_step', type=float, default=0.1, help='c值调整步长')
    parser.add_argument('--min_c', type=float, default=0.1, help='最小c值')

    # 高斯参数
    parser.add_argument('--sigma', type=float, default=0.5, help='高斯标准差（Å）')
    parser.add_argument('--grid_size', type=int, default=32, help='网格大小')

    # 位置优化参数
    parser.add_argument('--pos_lr', type=float, default=0.01, help='位置优化学习率')
    parser.add_argument('--pos_max_iter', type=int, default=500, help='位置优化最大迭代次数')
    parser.add_argument('--pos_patience', type=int, default=50, help='位置优化早停耐心值')

    # 权重优化参数
    parser.add_argument('--weight_lr', type=float, default=0.0001, help='权重优化学习率')
    parser.add_argument('--weight_max_iter', type=int, default=500, help='权重优化最大迭代次数')
    parser.add_argument('--weight_patience', type=int, default=50, help='权重优化早停耐心值')

    # 其他
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='计算设备')

    return parser.parse_args()


# ===================== 模型路径配置 =====================
MODEL_PATHS = {
    'num': os.path.join(FNO_DIR, 'training_output_num/model/best_model.pth'),
    'density': os.path.join(FNO_DIR, 'training_output_Z/model/best_model.pth')
}


# ===================== 周期性距离工具 =====================
def periodic_distance(p1_frac: np.ndarray, p2_frac: np.ndarray,
                      lattice_vectors: np.ndarray) -> float:
    """计算周期边界条件下的最小距离（笛卡尔坐标）"""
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
    return np.sqrt(min_dist_sq)


def periodic_distance_squared(p1_frac, p2_frac, lattice_vectors):
    """周期性距离平方（用于椭球筛选）"""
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


# ===================== 初步定位函数（复用原有逻辑） =====================
def get_periodic_3x3_neighborhood(density, i, j, k):
    """获取3×3×3周期性邻域"""
    gs = density.shape[0]
    idx_i = [(i-1) % gs, i % gs, (i+1) % gs]
    idx_j = [(j-1) % gs, j % gs, (j+1) % gs]
    idx_k = [(k-1) % gs, k % gs, (k+1) % gs]
    return density[np.ix_(idx_i, idx_j, idx_k)]


def find_cubic_peaks(density_field: np.ndarray) -> List[Dict]:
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
    """椭球邻域候选集构建（自适应c）"""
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


def parse_formula(formula: str) -> List[str]:
    """解析化学式，返回按原子序数降序排列的元素列表"""
    pattern = r'([A-Z][a-z]?)(\d*\.?\d*)'
    matches = re.findall(pattern, formula.replace(' ', ''))

    elements = []
    for element, count in matches:
        if element in atomic_features:
            cnt = int(float(count)) if count else 1
            elements.extend([element] * cnt)

    elements.sort(key=lambda e: atomic_features[e][0], reverse=True)
    return elements


def get_quad_values(peaks, pred_num, pred_density, pred_row, pred_column):
    """查询四元组值"""
    quad_list = []
    for peak in peaks:
        i, j, k = peak['voxel_idx']
        quad_list.append({
            'num': pred_num[i, j, k],
            'density': pred_density[i, j, k],
            'row': pred_row[i, j, k],
            'column': pred_column[i, j, k]
        })
    return quad_list


def assign_elements_by_density(candidates, quad_values, formula):
    """按 density 值降序分配元素（体素查询方法）

    Args:
        candidates: 可以是以下两种格式之一：
            - 字典列表，包含 'frac_coords' 和可选的 'voxel_idx'
            - numpy 数组，形状 (N, 3)，表示分数坐标
        quad_values: 四元组值列表
        formula: 化学式
    """
    elements = parse_formula(formula)
    sorted_indices = np.argsort([q['density'] for q in quad_values])[::-1]

    pred_atoms = []
    for idx in sorted_indices:
        # 获取坐标：支持字典或数组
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
    """按权重降序分配元素（权重优化方法）"""
    elements = parse_formula(formula)
    sorted_indices = np.argsort(weights)[::-1]

    atoms = []
    for idx in sorted_indices:
        atoms.append({
            'element': elements[len(atoms)],
            'frac_coords': positions[idx].copy()
        })
    return atoms


def hungarian_matching(true_atoms, pred_atoms, lattice_vectors):
    """匈牙利算法全局最优匹配"""
    n_true = len(true_atoms)
    n_pred = len(pred_atoms)

    dist_matrix = np.zeros((n_true, n_pred))
    for i, true in enumerate(true_atoms):
        true_coords = true['frac_coords']
        for j, pred in enumerate(pred_atoms):
            pred_coords = pred['frac_coords']
            dist_matrix[i, j] = periodic_distance(true_coords, pred_coords, lattice_vectors)

    if n_true <= n_pred:
        true_indices, pred_indices = linear_sum_assignment(dist_matrix)
    else:
        cost_matrix = dist_matrix.T
        pred_indices, true_indices = linear_sum_assignment(cost_matrix)
        true_indices, pred_indices = pred_indices, true_indices

    matches = []
    distances = []
    for t_idx, p_idx in zip(true_indices, pred_indices):
        dist = dist_matrix[t_idx, p_idx]
        distances.append(dist)
        matches.append({
            'true_idx': t_idx,
            'pred_idx': p_idx,
            'distance': dist,
            'match': true_atoms[t_idx]['element'] == pred_atoms[p_idx]['element']
        })

    avg_dist = np.mean(distances) if distances else 0
    max_dist = np.max(distances) if distances else 0
    rmse = np.sqrt(np.mean(np.square(distances))) if distances else 0

    return matches, avg_dist, max_dist, rmse


def reconstruct_gaussian_density(positions, lattice_vectors, grid_size=32, sigma=0.5, weights=None):
    """重建高斯密度场（支持权重）"""
    grid_points = []
    for i in range(grid_size):
        for j in range(grid_size):
            for k in range(grid_size):
                frac = np.array([(i+0.5)/grid_size, (j+0.5)/grid_size, (k+0.5)/grid_size])
                grid_points.append(frac)
    grid_points = np.array(grid_points)

    density = np.zeros(grid_size**3)
    sigma_sq = sigma * sigma
    norm = (2 * np.pi * sigma_sq) ** 1.5

    for idx, pos in enumerate(positions):
        w = weights[idx] if weights is not None else 1.0
        delta = grid_points - pos
        delta = delta - np.round(delta)
        delta_cart = delta @ lattice_vectors
        dist_sq = np.sum(delta_cart**2, axis=1)
        density += w * np.exp(-dist_sq / (2 * sigma_sq)) / norm

    density = density.reshape(grid_size, grid_size, grid_size)
    total = density.sum()
    if total > 0:
        density = density / total
    return density


# ===================== 梯度优化器（位置优化） =====================
class PositionOptimizer:
    """位置优化器：优化原子坐标，固定权重=1，拟合 num 密度场"""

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

    def _frac_to_cart(self, frac_coords):
        return torch.matmul(frac_coords, self.lattice_vectors)

    def _periodic_distance_sq(self, atom_positions, grid_points):
        N_atoms = atom_positions.shape[0]
        N_grid = grid_points.shape[0]

        delta_frac = atom_positions[:, None, :] - grid_points[None, :, :]
        delta_frac = delta_frac - torch.round(delta_frac)
        delta_cart = self._frac_to_cart(delta_frac)
        dist_sq = torch.sum(delta_cart ** 2, dim=2)
        return dist_sq

    def compute_density(self, atom_positions, weights=None):
        N_atoms = atom_positions.shape[0]
        if weights is None:
            weights = torch.ones(N_atoms, device=self.device)

        dist_sq = self._periodic_distance_sq(atom_positions, self.grid_points_frac)
        contributions = weights[:, None] * torch.exp(-dist_sq / (2 * self.sigma_sq)) / self.norm
        density_flat = torch.sum(contributions, dim=0)
        density_flat = density_flat / torch.sum(density_flat)
        return density_flat.reshape(self.grid_size, self.grid_size, self.grid_size)

    def compute_loss(self, atom_positions, target_density, weights=None):
        pred_density = self.compute_density(atom_positions, weights)
        loss = torch.mean(torch.abs(pred_density - target_density))
        return loss, pred_density

    def optimize(self, initial_positions, target_density, lr=0.01, max_iter=200, patience=20, verbose=True):
        positions = torch.tensor(initial_positions, dtype=torch.float32,
                                 device=self.device, requires_grad=True)
        target = torch.tensor(target_density, dtype=torch.float32, device=self.device)

        optimizer = optim.Adam([positions], lr=lr)
        loss_history = []
        best_loss = float('inf')
        patience_counter = 0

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
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                if verbose:
                    print(f"    位置优化早停于迭代 {iteration+1}, loss={loss_value:.6f}")
                break

            if verbose and (iteration+1) % 50 == 0:
                print(f"    位置优化迭代 {iteration+1}/{max_iter}, loss={loss_value:.6f}")

        return positions.detach().cpu().numpy(), loss_history


# ===================== 权重优化器（修改版：去掉求和为1约束） =====================
class WeightOptimizer:
    """
    权重优化器：固定原子坐标，优化权重，拟合 Z 密度场
    修改：只加非负约束，不加求和为1约束
    """

    def __init__(self, lattice_vectors, positions, grid_size=32, sigma=0.5, device='cuda'):
        """
        Args:
            positions: 固定原子位置 [N_atoms, 3]（分数坐标）
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.grid_size = grid_size
        self.sigma = sigma
        self.sigma_sq = sigma ** 2
        self.norm = (2 * np.pi * self.sigma_sq) ** 1.5
        self.N_atoms = len(positions)

        self.lattice_vectors = torch.tensor(lattice_vectors, dtype=torch.float32, device=self.device)
        self.positions = torch.tensor(positions, dtype=torch.float32, device=self.device)
        self.grid_points_frac = self._generate_grid_points()

        # 预计算距离平方（位置固定，可预计算）
        self.dist_sq = self._precompute_dist_sq()

    def _generate_grid_points(self):
        centers = torch.linspace(0.5/self.grid_size, 1-0.5/self.grid_size,
                                 self.grid_size, device=self.device)
        x, y, z = torch.meshgrid(centers, centers, centers, indexing='ij')
        return torch.stack([x.flatten(), y.flatten(), z.flatten()], dim=1)

    def _frac_to_cart(self, frac_coords):
        return torch.matmul(frac_coords, self.lattice_vectors)

    def _precompute_dist_sq(self):
        """预计算每个原子到每个网格点的距离平方（位置固定）"""
        N_grid = self.grid_points_frac.shape[0]
        delta_frac = self.positions[:, None, :] - self.grid_points_frac[None, :, :]
        delta_frac = delta_frac - torch.round(delta_frac)
        delta_cart = self._frac_to_cart(delta_frac)
        dist_sq = torch.sum(delta_cart ** 2, dim=2)
        return dist_sq  # [N_atoms, N_grid]

    def compute_density(self, weights):
        """从权重计算密度场"""
        contributions = weights[:, None] * torch.exp(-self.dist_sq / (2 * self.sigma_sq)) / self.norm
        density_flat = torch.sum(contributions, dim=0)
        density_flat = density_flat / torch.sum(density_flat)
        return density_flat.reshape(self.grid_size, self.grid_size, self.grid_size)

    def compute_loss(self, weights, target_density):
        pred_density = self.compute_density(weights)
        loss = torch.mean(torch.abs(pred_density - target_density))
        return loss, pred_density

    def optimize(self, initial_weights, target_density, lr=0.01, max_iter=200, patience=20, verbose=True):
        """
        优化权重
        修改：只加非负约束，不加求和为1约束

        Args:
            initial_weights: 初始权重 [N_atoms]
            target_density: 目标密度场（Z密度场）
        """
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

            # 约束：只加非负约束（去掉求和为1的归一化）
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
                if verbose:
                    print(f"    权重优化早停于迭代 {iteration+1}, loss={loss_value:.6f}")
                break

            if verbose and (iteration+1) % 50 == 0:
                print(f"    权重优化迭代 {iteration+1}/{max_iter}, loss={loss_value:.6f}")

        # 返回最优权重（不是最后一步的权重）
        final_weights = best_weights.detach().cpu().numpy()

        if verbose:
            print(f"    权重优化完成: 最终权重和 = {np.sum(final_weights):.6f}")

        return final_weights, loss_history


# ===================== 加载模型和数据 =====================
def load_models(device):
    models = {}
    for name, path in MODEL_PATHS.items():
        model = FNO3d(modes1=16, modes2=16, modes3=16, width=16).to(device)
        checkpoint = torch.load(path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        models[name] = model
        print(f"  加载 {name} 模型: {path}")
    return models


def load_material_data(material_id, dataset):
    json_path = os.path.join(DATA_DIR, dataset, f"{material_id}.json")
    with open(json_path, 'r') as f:
        data = json.load(f)

    lattice_vectors, _, _ = load_json_crystal(json_path)

    true_atoms = []
    for atom in data['atoms']:
        true_atoms.append({
            'element': atom['element'],
            'frac_coords': np.array(atom['fractional_coords'])
        })

    return {
        'material_id': material_id,
        'formula': data['formula'],
        'lattice_vectors': lattice_vectors,
        'true_atoms': true_atoms,
        'num_atoms': len(true_atoms)
    }


def load_model_predictions(material_id, dataset, models, device):
    lattice_path = os.path.join(DATA_PROCESS_DIR, 'lattice_encoder', dataset, f"{material_id}.npy")
    element_path = os.path.join(DATA_PROCESS_DIR, 'element_encoder', dataset, f"{material_id}.npy")
    lattice_input = np.load(lattice_path).astype(np.float32)
    element_input = np.load(element_path).astype(np.float32)

    lattice_tensor = torch.from_numpy(lattice_input).unsqueeze(0).to(device)
    element_tensor = torch.from_numpy(element_input).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_num = models['num'](lattice_tensor, element_tensor).squeeze(0).cpu().numpy()
        pred_density = models['density'](lattice_tensor, element_tensor).squeeze(0).cpu().numpy()
        # 注意：row和column模型已移除，这里用占位符
        pred_row = np.zeros_like(pred_num)
        pred_column = np.zeros_like(pred_num)

    return {
        'pred_num': pred_num,
        'pred_density': pred_density,
        'pred_row': pred_row,
        'pred_column': pred_column
    }


# ===================== 可视化 =====================
def plot_comparison_4x3(real_density, pred_density, initial_density, optimized_density,
                        material_id, formula, l1_pred, l1_initial, l1_optimized, save_path):
    """绘制4×3对比图"""
    def compute_projections(d):
        return [d.sum(axis=0), d.sum(axis=1), d.sum(axis=2)]

    real_proj = compute_projections(real_density)
    pred_proj = compute_projections(pred_density)
    initial_proj = compute_projections(initial_density)
    optimized_proj = compute_projections(optimized_density)

    all_proj = real_proj + pred_proj + initial_proj + optimized_proj
    vmin = min(p.min() for p in all_proj)
    vmax = max(p.max() for p in all_proj)

    fig, axes = plt.subplots(4, 3, figsize=(15, 16))
    fig.suptitle(f'{material_id} - {formula}\nNum Density Field Comparison', fontsize=14)

    row_titles = ['Real Density', 'Predicted Density', 'Initial Fit', 'Optimized']
    col_titles = ['X Projection', 'Y Projection', 'Z Projection']

    l1_values = [0, l1_pred, l1_initial, l1_optimized]

    for row in range(4):
        for col in range(3):
            ax = axes[row, col]
            data = [real_proj, pred_proj, initial_proj, optimized_proj][row][col]
            im = ax.imshow(data, cmap='viridis', vmin=vmin, vmax=vmax)

            if row == 0:
                ax.set_title(col_titles[col], fontsize=11)
            if col == 0:
                ax.set_ylabel(f'{row_titles[row]}\nL1={l1_values[row]:.3e}', fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cbar_ax, label='Density')

    plt.tight_layout(rect=[0, 0, 0.9, 0.95])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_loss_curve(loss_history, title, save_path):
    """绘制损失曲线"""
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


# ===================== TXT结果保存 =====================
def save_results_txt(material_id, formula, true_atoms,
                     initial_atoms, initial_matches, initial_avg, initial_max, initial_rmse,
                     pos_opt_atoms, pos_opt_matches, pos_opt_avg, pos_opt_max, pos_opt_rmse,
                     weight_opt_atoms, weight_opt_matches, weight_opt_avg, weight_opt_max, weight_opt_rmse,
                     optimized_positions, optimized_weights,
                     l1_pred, l1_initial, l1_optimized,
                     pos_loss_history, weight_loss_history,
                     save_path):
    """保存详细结果TXT文件"""
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write(f"Material ID: {material_id}\n")
        f.write(f"Formula: {formula}\n")
        f.write(f"Number of atoms: {len(true_atoms)}\n")
        f.write("=" * 80 + "\n\n")

        # ========== 最终优化后的坐标（最重要！） ==========
        f.write("=" * 80 + "\n")
        f.write("FINAL OPTIMIZED ATOM POSITIONS (Weight Optimization)\n")
        f.write("=" * 80 + "\n")
        f.write("ID  Element  Weight     X         Y         Z\n")
        f.write("-" * 80 + "\n")

        # 按权重降序排序输出（与元素分配一致）
        sorted_indices = np.argsort(optimized_weights)[::-1]
        for rank, idx in enumerate(sorted_indices):
            elem = weight_opt_atoms[rank]['element']
            w = optimized_weights[idx]
            pos = optimized_positions[idx]
            f.write(f"{rank+1:3d}  {elem:6s}  {w:8.6f}  {pos[0]:8.5f}  {pos[1]:8.5f}  {pos[2]:8.5f}\n")
        f.write("\n")

        # 按原始顺序输出（带权重）
        f.write("FINAL OPTIMIZED POSITIONS (Original Order with Weights):\n")
        f.write("-" * 80 + "\n")
        f.write("ID  Element  Weight     X         Y         Z\n")
        for i, (pos, w) in enumerate(zip(optimized_positions, optimized_weights)):
            elem = weight_opt_atoms[i]['element']
            f.write(f"{i+1:3d}  {elem:6s}  {w:8.6f}  {pos[0]:8.5f}  {pos[1]:8.5f}  {pos[2]:8.5f}\n")
        f.write("\n")

        # ========== 权重信息 ==========
        f.write("=" * 80 + "\n")
        f.write("OPTIMIZED WEIGHTS (only non-negative constraint, not normalized to sum=1)\n")
        f.write("=" * 80 + "\n")
        f.write(f"Weights: {[f'{w:.6f}' for w in optimized_weights]}\n")
        f.write(f"Sum of weights: {np.sum(optimized_weights):.6f}\n\n")

        # ========== 密度场L1损失 ==========
        f.write("DENSITY FIELD L1 LOSS (vs Real Num Density):\n")
        f.write("-" * 80 + "\n")
        f.write(f"  Predicted density: {l1_pred:.3e}\n")
        f.write(f"  Initial fit density: {l1_initial:.3e}\n")
        f.write(f"  Optimized density: {l1_optimized:.3e}\n\n")

        # ========== 阶段1：初步定位结果 ==========
        f.write("=" * 80 + "\n")
        f.write("STAGE 1: INITIAL FITTING (体素查询元素分配)\n")
        f.write("=" * 80 + "\n")
        f.write(f"Average distance: {initial_avg:.3f} Å\n")
        f.write(f"Maximum distance: {initial_max:.3f} Å\n")
        f.write(f"RMSE: {initial_rmse:.3f} Å\n")
        f.write(f"Element match rate: {np.mean([m['match'] for m in initial_matches])*100:.1f}%\n")

        # 初步定位的坐标
        f.write("\nINITIAL POSITIONS (体素查询元素分配):\n")
        f.write("-" * 80 + "\n")
        f.write("ID  Element  X         Y         Z\n")
        for i, atom in enumerate(initial_atoms):
            c = atom['frac_coords']
            f.write(f"{i+1:3d}  {atom['element']:6s}  {c[0]:8.5f}  {c[1]:8.5f}  {c[2]:8.5f}\n")
        f.write("\n")

        # ========== 阶段2：位置优化结果 ==========
        f.write("=" * 80 + "\n")
        f.write("STAGE 2: POSITION OPTIMIZATION (拟合num密度场, 固定权重=1)\n")
        f.write("=" * 80 + "\n")
        f.write(f"Final loss: {pos_loss_history[-1]:.6f}\n")
        f.write(f"Iterations: {len(pos_loss_history)}\n")
        f.write(f"Average distance: {pos_opt_avg:.3f} Å\n")
        f.write(f"Maximum distance: {pos_opt_max:.3f} Å\n")
        f.write(f"RMSE: {pos_opt_rmse:.3f} Å\n")
        f.write(f"Element match rate: {np.mean([m['match'] for m in pos_opt_matches])*100:.1f}%\n")

        # 位置优化后的坐标
        f.write("\nPOSITION OPTIMIZED POSITIONS (固定权重=1):\n")
        f.write("-" * 80 + "\n")
        f.write("ID  Element  X         Y         Z\n")
        for i, atom in enumerate(pos_opt_atoms):
            c = atom['frac_coords']
            f.write(f"{i+1:3d}  {atom['element']:6s}  {c[0]:8.5f}  {c[1]:8.5f}  {c[2]:8.5f}\n")
        f.write("\n")

        # ========== 阶段3：权重优化结果 ==========
        f.write("=" * 80 + "\n")
        f.write("STAGE 3: WEIGHT OPTIMIZATION (拟合Z密度场, 按权重分配元素, 只加非负约束)\n")
        f.write("=" * 80 + "\n")
        f.write(f"Final loss: {weight_loss_history[-1]:.6f}\n")
        f.write(f"Iterations: {len(weight_loss_history)}\n")
        f.write(f"Average distance: {weight_opt_avg:.3f} Å\n")
        f.write(f"Maximum distance: {weight_opt_max:.3f} Å\n")
        f.write(f"RMSE: {weight_opt_rmse:.3f} Å\n")
        f.write(f"Element match rate: {np.mean([m['match'] for m in weight_opt_matches])*100:.1f}%\n\n")

        # ========== 详细匹配表 ==========
        f.write("-" * 80 + "\n")
        f.write("DETAILED MATCHING - WEIGHT OPTIMIZATION (True → Pred):\n")
        f.write("-" * 80 + "\n")
        f.write("TrueID  TrueElem  PredID  PredElem  Distance(Å)  Match\n")
        for m in weight_opt_matches:
            true_elem = true_atoms[m['true_idx']]['element']
            pred_elem = weight_opt_atoms[m['pred_idx']]['element']
            f.write(f"{m['true_idx']+1:6d}  {true_elem:7s}  {m['pred_idx']+1:6d}  {pred_elem:7s}  "
                   f"{m['distance']:10.3f}  {'✓' if m['match'] else '✗'}\n")

        # ========== 真实原子位置（参考） ==========
        f.write("\n" + "=" * 80 + "\n")
        f.write("TRUE ATOM POSITIONS (from JSON, 用于参考):\n")
        f.write("=" * 80 + "\n")
        f.write("ID  Element  X         Y         Z\n")
        for i, atom in enumerate(true_atoms):
            c = atom['frac_coords']
            f.write(f"{i+1:3d}  {atom['element']:6s}  {c[0]:8.5f}  {c[1]:8.5f}  {c[2]:8.5f}\n")

        f.write("\n" + "=" * 80 + "\n")


# ===================== 主处理函数 =====================
def process_material(material_id, dataset, models, args, device, output_dir) -> Optional[Dict]:
    """处理单个材料（完整三阶段）"""
    print(f"\n{'='*60}")
    print(f"处理材料: {material_id}")
    print(f"{'='*60}")

    try:
        # ========== 1. 加载数据 ==========
        material_data = load_material_data(material_id, dataset)
        formula = material_data['formula']
        lattice_vectors = material_data['lattice_vectors']
        true_atoms = material_data['true_atoms']
        num_atoms = material_data['num_atoms']
        print(f"  化学式: {formula}, 原子数: {num_atoms}")

        # ========== 2. 模型预测 ==========
        predictions = load_model_predictions(material_id, dataset, models, device)
        pred_num = predictions['pred_num']
        pred_density = predictions['pred_density']
        pred_row = predictions['pred_row']
        pred_column = predictions['pred_column']

        # 真实num密度场（用于可视化对比）
        real_density_path = os.path.join(DATA_PROCESS_DIR, 'num_density_matrices', dataset, f"{material_id}.npy")
        real_density = np.load(real_density_path).astype(np.float32)

        # ========== 3. 初步定位 ==========
        print(f"\n  [阶段1] 初步定位...")

        cubic_peaks = find_cubic_peaks(pred_num)
        print(f"    峰值检测: {len(cubic_peaks)} 个候选点")

        if len(cubic_peaks) < num_atoms:
            print(f"    ⚠️ 跳过：峰值不足")
            return None

        candidates, final_c = build_ellipsoid_candidate_set(
            cubic_peaks, lattice_vectors, num_atoms,
            args.initial_c, args.sigma, args.c_step, args.min_c
        )

        if len(candidates) < num_atoms:
            print(f"    ⚠️ 跳过：椭球筛选后不足")
            return None

        print(f"    椭球筛选: {len(candidates)} 个候选点, c={final_c:.2f}")

        quad_values = get_quad_values(candidates, pred_num, pred_density, pred_row, pred_column)
        initial_atoms = assign_elements_by_density(candidates, quad_values, formula)
        initial_positions = np.array([a['frac_coords'] for a in initial_atoms])

        # 初步定位密度场重建
        initial_density = reconstruct_gaussian_density(initial_positions, lattice_vectors, args.grid_size, args.sigma)

        # 初步定位评估
        initial_matches, initial_avg, initial_max, initial_rmse = hungarian_matching(
            true_atoms, initial_atoms, lattice_vectors
        )

        # ========== 4. 位置优化 ==========
        print(f"\n  [阶段2] 位置优化...")

        pos_optimizer = PositionOptimizer(lattice_vectors, args.grid_size, args.sigma, args.device)
        optimized_positions, pos_loss_history = pos_optimizer.optimize(
            initial_positions, pred_num,
            lr=args.pos_lr, max_iter=args.pos_max_iter, patience=args.pos_patience,
            verbose=True
        )

        # ========== 2.5 重建优化后的密度场 ==========
        print(f"\n  [阶段2.5] 重建优化后的密度场...")

        # 重建优化后的密度场（用于可视化对比）
        optimized_density = reconstruct_gaussian_density(
            optimized_positions, lattice_vectors, args.grid_size, args.sigma
        )

        # ========== 2.6 重新查询优化后位置的体素值 ==========
        print(f"\n  [阶段2.6] 重新查询优化后位置的体素值...")

        new_quad_values = []
        for pos in optimized_positions:
            i = int(pos[0] * args.grid_size)
            j = int(pos[1] * args.grid_size)
            k = int(pos[2] * args.grid_size)
            i = min(max(i, 0), args.grid_size - 1)
            j = min(max(j, 0), args.grid_size - 1)
            k = min(max(k, 0), args.grid_size - 1)
            new_quad_values.append({
                'num': pred_num[i, j, k],
                'density': pred_density[i, j, k],
                'row': pred_row[i, j, k],
                'column': pred_column[i, j, k]
            })

        # 用新 quad_values 重新分配元素（用于 STAGE 2 评估）
        pos_opt_atoms = assign_elements_by_density(
            optimized_positions, new_quad_values, formula
        )

        # 重新评估位置优化后的匹配率
        pos_opt_matches, pos_opt_avg, pos_opt_max, pos_opt_rmse = hungarian_matching(
            true_atoms, pos_opt_atoms, lattice_vectors
        )
        print(f"    位置优化后: RMSE={pos_opt_rmse:.3f}Å, Match={np.mean([m['match'] for m in pos_opt_matches])*100:.1f}%")

        # ========== 3. 权重优化（修改版） ==========
        print(f"\n  [阶段3] 权重优化 (只加非负约束)...")

        # 初始化权重：用新位置的 density 值（不再归一化）
        initial_weights = np.array([q['density'] for q in new_quad_values])
        # 注意：不再进行归一化 initial_weights = initial_weights / np.sum(initial_weights)

        weight_optimizer = WeightOptimizer(lattice_vectors, optimized_positions, args.grid_size, args.sigma, args.device)
        optimized_weights, weight_loss_history = weight_optimizer.optimize(
            initial_weights, pred_density,
            lr=args.weight_lr, max_iter=args.weight_max_iter, patience=args.weight_patience,
            verbose=True
        )

        # 按权重分配元素
        weight_opt_atoms = assign_elements_by_weights(optimized_positions, optimized_weights, formula)
        weight_opt_matches, weight_opt_avg, weight_opt_max, weight_opt_rmse = hungarian_matching(
            true_atoms, weight_opt_atoms, lattice_vectors
        )
        print(f"    权重优化后: RMSE={weight_opt_rmse:.3f}Å, Match={np.mean([m['match'] for m in weight_opt_matches])*100:.1f}%")
        print(f"    权重和: {np.sum(optimized_weights):.6f}")

        # ========== 4. 计算L1损失（用于可视化） ==========
        l1_pred = np.mean(np.abs(real_density - pred_num))
        l1_initial = np.mean(np.abs(real_density - initial_density))
        l1_optimized = np.mean(np.abs(real_density - optimized_density))

        # ========== 7. 可视化 ==========
        print(f"\n  [阶段4] 可视化...")

        material_dir = os.path.join(output_dir, dataset, material_id)
        os.makedirs(material_dir, exist_ok=True)

        # 4×3对比图
        comparison_path = os.path.join(material_dir, f"{material_id}_comparison.png")
        plot_comparison_4x3(real_density, pred_num, initial_density, optimized_density,
                           material_id, formula, l1_pred, l1_initial, l1_optimized, comparison_path)

        # 位置优化损失曲线
        pos_loss_path = os.path.join(material_dir, f"{material_id}_loss_position.png")
        plot_loss_curve(pos_loss_history, f'Position Optimization Loss - {material_id}', pos_loss_path)

        # 权重优化损失曲线
        weight_loss_path = os.path.join(material_dir, f"{material_id}_loss_weight.png")
        plot_loss_curve(weight_loss_history, f'Weight Optimization Loss - {material_id}', weight_loss_path)

        # ========== 8. 保存TXT结果 ==========
        txt_path = os.path.join(material_dir, f"{material_id}_result.txt")
        save_results_txt(
            material_id, formula, true_atoms,
            initial_atoms, initial_matches, initial_avg, initial_max, initial_rmse,
            pos_opt_atoms, pos_opt_matches, pos_opt_avg, pos_opt_max, pos_opt_rmse,
            weight_opt_atoms, weight_opt_matches, weight_opt_avg, weight_opt_max, weight_opt_rmse,
            optimized_positions, optimized_weights,
            l1_pred, l1_initial, l1_optimized,
            pos_loss_history, weight_loss_history,
            txt_path
        )

        # 打印结果摘要
        print(f"\n  📊 结果摘要:")
        print(f"    初始拟合:    RMSE={initial_rmse:.3f}Å, Match={np.mean([m['match'] for m in initial_matches])*100:.1f}%")
        print(f"    位置优化后:  RMSE={pos_opt_rmse:.3f}Å, Match={np.mean([m['match'] for m in pos_opt_matches])*100:.1f}%")
        print(f"    权重优化后:  RMSE={weight_opt_rmse:.3f}Å, Match={np.mean([m['match'] for m in weight_opt_matches])*100:.1f}%")
        print(f"    权重和:      {np.sum(optimized_weights):.6f}")

        return {
            'material_id': material_id,
            'formula': formula,
            'initial_rmse': initial_rmse,
            'pos_opt_rmse': pos_opt_rmse,
            'weight_opt_rmse': weight_opt_rmse,
            'weight_sum': np.sum(optimized_weights),
            'success': True
        }

    except Exception as e:
        print(f"  ❌ 处理失败: {e}")
        import traceback
        traceback.print_exc()
        return None


# ===================== 主函数 =====================
def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 输出目录（在 fno 目录下）
    output_dir = os.path.join(OUT_DIR, 'fno_post_processing_results')
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 80)
    print("晶体结构梯度优化精修工具 - 位置优化 + 权重优化")
    print("修改版：权重优化只加非负约束，不加求和为1约束")
    print("=" * 80)
    print(f"数据集: {args.dataset}")
    print(f"输出目录: {output_dir}")
    print(f"位置优化: lr={args.pos_lr}, max_iter={args.pos_max_iter}, patience={args.pos_patience}")
    print(f"权重优化: lr={args.weight_lr}, max_iter={args.weight_max_iter}, patience={args.weight_patience}")
    print(f"权重约束: 只加非负约束 (w_i >= 0)")
    print("=" * 80)

    # 加载模型
    print("\n加载模型...")
    models = load_models(device)

    # 获取材料列表
    lattice_dir = os.path.join(DATA_PROCESS_DIR, 'lattice_encoder', args.dataset)
    if not os.path.exists(lattice_dir):
        print(f"错误：目录不存在 {lattice_dir}")
        return

    material_ids = [f.replace('.npy', '') for f in os.listdir(lattice_dir) if f.endswith('.npy')]
    material_ids.sort()

    if args.max_samples:
        material_ids = material_ids[:args.max_samples]

    print(f"\n找到 {len(material_ids)} 个材料")
    print("=" * 80)

    # 处理所有材料
    results = []
    for material_id in tqdm(material_ids, desc="处理材料"):
        result = process_material(material_id, args.dataset, models, args, device, output_dir)
        if result:
            results.append(result)

    # 统计汇总
    print("\n" + "=" * 80)
    print("处理完成！")
    print(f"成功处理: {len(results)}/{len(material_ids)} 个材料")

    if results:
        initial_rmses = [r['initial_rmse'] for r in results]
        pos_rmses = [r['pos_opt_rmse'] for r in results]
        weight_rmses = [r['weight_opt_rmse'] for r in results]
        weight_sums = [r['weight_sum'] for r in results]

        print(f"\nRMSE统计:")
        print(f"  初始拟合:    {np.mean(initial_rmses):.4f} ± {np.std(initial_rmses):.4f} Å")
        print(f"  位置优化后:  {np.mean(pos_rmses):.4f} ± {np.std(pos_rmses):.4f} Å")
        print(f"  权重优化后:  {np.mean(weight_rmses):.4f} ± {np.std(weight_rmses):.4f} Å")
        print(f"\n权重和统计 (去掉求和=1约束后):")
        print(f"  权重和均值: {np.mean(weight_sums):.4f} ± {np.std(weight_sums):.4f}")

        # 保存汇总
        stats_path = os.path.join(output_dir, "overall_statistics.txt")
        with open(stats_path, 'w') as f:
            f.write("Overall Statistics\n")
            f.write("=" * 80 + "\n")
            f.write(f"Total: {len(material_ids)}\n")
            f.write(f"Success: {len(results)}\n\n")
            f.write("RMSE Statistics:\n")
            f.write(f"  Initial fit:   {np.mean(initial_rmses):.4f} ± {np.std(initial_rmses):.4f} Å\n")
            f.write(f"  Position opt:  {np.mean(pos_rmses):.4f} ± {np.std(pos_rmses):.4f} Å\n")
            f.write(f"  Weight opt:    {np.mean(weight_rmses):.4f} ± {np.std(weight_rmses):.4f} Å\n\n")
            f.write("Weight Statistics (without sum=1 constraint):\n")
            f.write(f"  Weight sum mean: {np.mean(weight_sums):.4f} ± {np.std(weight_sums):.4f}\n")

    print(f"\n输出目录: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()