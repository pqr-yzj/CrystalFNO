"""
preprocess_to_basis.py
将晶胞参数转换为 S 矩阵在 6 个基上的坐标（正确归一化版本）

输入: data/{split}/*.json
输出: cvae_basis/{split}/*_basis.npy (6维系数)
"""

import os
import json
import numpy as np
from glob import glob
from tqdm import tqdm
from scipy.linalg import sqrtm
import argparse


# ==================== 基矩阵定义 ====================
def get_basis_matrices():
    """
    返回 6 个基矩阵（3x3）
    这些基在 Frobenius 内积下正交
    """
    B1 = np.eye(3)  # 单位矩阵

    B2 = np.array([[1, 0, 0],
                   [0, -1, 0],
                   [0, 0, 0]])

    B3 = np.array([[1, 0, 0],
                   [0, 1, 0],
                   [0, 0, -2]])

    B4 = np.array([[0, 1, 0],
                   [1, 0, 0],
                   [0, 0, 0]])

    B5 = np.array([[0, 0, 1],
                   [0, 0, 0],
                   [1, 0, 0]])

    B6 = np.array([[0, 0, 0],
                   [0, 0, 1],
                   [0, 1, 0]])

    return [B1/2, B2/5, B3/5, B4/100, B5/100, B6/100]


def get_basis_norms():
    """
    返回每个基的 Frobenius 范数平方 trace(B_i^T B_i)
    因为基是对称的，所以 trace(B_i @ B_i)
    """
    return [3/4, 2/25, 6/25, 2/10000, 2/10000, 2/10000]


def matrix_to_coefficients(S, basis_matrices, basis_norms):
    """
    将对称矩阵 S 投影到正交基上，得到 6 个系数
    S: (3,3) 对称矩阵
    返回: (6,) 系数数组
    """
    coeffs = []
    for i, B in enumerate(basis_matrices):
        # 内积 ⟨S, B⟩ = trace(S^T B) = trace(S B)
        inner_prod = np.trace(S @ B)
        coeff = inner_prod / basis_norms[i]
        coeffs.append(coeff)
    return np.array(coeffs)


def coefficients_to_matrix(coeffs, basis_matrices):
    """
    从系数重构对称矩阵（用于验证）
    """
    S = np.zeros((3, 3))
    for i, B in enumerate(basis_matrices):
        S += coeffs[i] * B
    return S


# ==================== 晶格计算 ====================
def compute_S_from_lattice_params(a_norm, b_norm, c_norm, alpha_deg, beta_deg, gamma_deg):
    """
    从晶胞参数计算 S = sqrt(L^T L)

    Args:
        a_norm, b_norm, c_norm: 归一化后的边长 (除以30后的值)
        alpha_deg, beta_deg, gamma_deg: 原始角度（度数），未归一化

    Returns:
        S: (3, 3) 对称正定矩阵
    """
    # 角度转弧度
    alpha = np.radians(alpha_deg)
    beta = np.radians(beta_deg)
    gamma = np.radians(gamma_deg)

    cos_alpha, cos_beta, cos_gamma = np.cos(alpha), np.cos(beta), np.cos(gamma)
    sin_alpha, sin_beta, sin_gamma = np.sin(alpha), np.sin(beta), np.sin(gamma)

    # 避免除以 0
    sin_gamma_inv = 1.0 / sin_gamma if sin_gamma > 1e-10 else 0.0

    # 体积相关项
    volume_factor = 1 + 2*cos_alpha*cos_beta*cos_gamma - cos_alpha**2 - cos_beta**2 - cos_gamma**2
    volume_factor = max(0, volume_factor)  # 处理数值误差

    # 构建晶格矩阵 L (列向量为基矢)
    L = np.array([
        [a_norm, b_norm * cos_gamma, c_norm * cos_beta],
        [0, b_norm * sin_gamma, c_norm * (cos_alpha - cos_beta * cos_gamma) * sin_gamma_inv],
        [0, 0, c_norm * np.sqrt(volume_factor) * sin_gamma_inv]
    ])

    # 计算 G = L^T L
    G = L.T @ L

    # 确保对称性（数值误差）
    G = (G + G.T) / 2

    # 计算 S = sqrt(G) (对称正定平方根)
    S = sqrtm(G).real

    # 确保对称
    S = (S + S.T) / 2

    return S


# ==================== 主处理函数 ====================
def process_split(json_dir, output_dir, split_name, length_norm=30.0):
    """
    处理单个 split 的数据
    """
    json_files = glob(os.path.join(json_dir, "*.json"))

    if not json_files:
        print(f"⚠️ No JSON files found in {json_dir}")
        return 0

    # 创建输出目录
    split_output_dir = os.path.join(output_dir, split_name)
    os.makedirs(split_output_dir, exist_ok=True)

    # 获取基矩阵和范数
    basis_matrices = get_basis_matrices()
    basis_norms = get_basis_norms()

    success_count = 0
    error_count = 0
    error_list = []

    for json_path in tqdm(json_files, desc=f"Processing {split_name}"):
        base_name = os.path.splitext(os.path.basename(json_path))[0]

        try:
            with open(json_path, 'r') as f:
                data = json.load(f)

            cell_params = data['cell_parameters']
            a = cell_params['a']
            b = cell_params['b']
            c = cell_params['c']
            alpha = cell_params['alpha']
            beta = cell_params['beta']
            gamma = cell_params['gamma']

            # 归一化边长
            a_norm = a / length_norm
            b_norm = b / length_norm
            c_norm = c / length_norm

            # 计算 S
            S = compute_S_from_lattice_params(a_norm, b_norm, c_norm, alpha, beta, gamma)

            # 分解得到系数（正确归一化）
            coeffs = matrix_to_coefficients(S, basis_matrices, basis_norms)

            # 验证重构（可选，用于调试）
            # S_recon = coefficients_to_matrix(coeffs, basis_matrices)
            # error = np.linalg.norm(S - S_recon, 'fro')
            # if error > 1e-6:
            #     print(f"Warning: {base_name} reconstruction error: {error}")

            # 保存为 npy 文件
            npy_path = os.path.join(split_output_dir, f"{base_name}_basis.npy")
            np.save(npy_path, coeffs.astype(np.float32))

            success_count += 1

        except Exception as e:
            error_count += 1
            error_list.append((base_name, str(e)))
            if error_count <= 10:
                print(f"Error processing {base_name}: {e}")

    print(f"   {split_name}: {success_count} success, {error_count} errors")

    if error_list:
        # 保存错误列表
        error_path = os.path.join(split_output_dir, f"{split_name}_errors.txt")
        with open(error_path, 'w') as f:
            for name, err in error_list:
                f.write(f"{name}: {err}\n")
        print(f"   Errors saved to: {error_path}")

    return success_count


def main():
    parser = argparse.ArgumentParser(description='Preprocess lattice parameters to basis coefficients')
    parser.add_argument('--data_root', type=str,
                        default='/data5/store1/yzj/CrystalFNO',
                        help='Root directory of the dataset')
    parser.add_argument('--output_dir', type=str,
                        default=None,
                        help='Output directory for basis coefficients (default: {data_root}/cvae_basis)')
    parser.add_argument('--length_norm', type=float, default=30.0,
                        help='Length normalization factor')

    args = parser.parse_args()

    # 设置输出目录
    if args.output_dir is None:
        output_dir = os.path.join(args.data_root, 'cvae_basis', 'lattice_basis')
    else:
        output_dir = args.output_dir

    # 路径
    data_dir = os.path.join(args.data_root, 'data')

    print("=" * 60)
    print("Preprocessing: Lattice Parameters -> Basis Coefficients")
    print("=" * 60)
    print(f"Data root: {args.data_root}")
    print(f"Output dir: {output_dir}")
    print(f"Length norm: {args.length_norm}")
    print("=" * 60)

    splits = ['train', 'val', 'test']
    total = 0

    for split in splits:
        json_dir = os.path.join(data_dir, split)
        if os.path.exists(json_dir):
            print(f"\n📁 Processing {split}...")
            count = process_split(json_dir, output_dir, split, args.length_norm)
            total += count
        else:
            print(f"\n⚠️ {split} directory not found: {json_dir}")

    print("\n" + "=" * 60)
    print(f"✅ Done! Processed {total} samples total")
    print(f"Output saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()