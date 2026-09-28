"""
validate_reconstruction.py
从 6 个基系数重构晶胞参数，验证分解-重构的精度
"""

import os
import json
import numpy as np
import pandas as pd
from glob import glob
from scipy.linalg import sqrtm
from tqdm import tqdm


# ==================== 基矩阵定义 ====================
def get_basis_matrices():
    """返回 6 个基矩阵（3x3）"""
    B1 = np.eye(3)
    B2 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]])
    B3 = np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]])
    B4 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    B5 = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]])
    B6 = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
    return [B1/2, B2/5, B3/5, B4/100, B5/100, B6/100]


def coefficients_to_matrix(coeffs, basis_matrices):
    """从 6 个系数重构对称矩阵 S"""
    S = np.zeros((3, 3))
    for i, B in enumerate(basis_matrices):
        S += coeffs[i] * B
    return S


def matrix_to_coefficients(S, basis_matrices, basis_norms):
    """将对称矩阵 S 投影到基上（用于验证一致性）"""
    coeffs = []
    for i, B in enumerate(basis_matrices):
        inner_prod = np.trace(S @ B)
        coeff = inner_prod / basis_norms[i]
        coeffs.append(coeff)
    return np.array(coeffs)


def get_basis_norms():
    return [3/4, 2/25, 6/25, 2/10000, 2/10000, 2/10000]


# ==================== 从 G 提取晶胞参数 ====================
def G_to_lattice_params(G, length_norm=30.0):
    """
    从度量张量 G 提取晶胞参数
    """
    # 提取归一化后的边长
    a_norm = np.sqrt(G[0, 0])
    b_norm = np.sqrt(G[1, 1])
    c_norm = np.sqrt(G[2, 2])

    # 反归一化得到原始边长
    a = a_norm * length_norm
    b = b_norm * length_norm
    c = c_norm * length_norm

    # 提取角度
    eps = 1e-10
    cos_alpha = G[1, 2] / (b_norm * c_norm + eps)
    cos_beta = G[0, 2] / (a_norm * c_norm + eps)
    cos_gamma = G[0, 1] / (a_norm * b_norm + eps)

    # 裁剪数值误差
    cos_alpha = np.clip(cos_alpha, -1, 1)
    cos_beta = np.clip(cos_beta, -1, 1)
    cos_gamma = np.clip(cos_gamma, -1, 1)

    # 转换为度数
    alpha = np.degrees(np.arccos(cos_alpha))
    beta = np.degrees(np.arccos(cos_beta))
    gamma = np.degrees(np.arccos(cos_gamma))

    return a, b, c, alpha, beta, gamma


def lattice_params_to_G(a, b, c, alpha_deg, beta_deg, gamma_deg, length_norm=30.0):
    """从原始晶胞参数直接计算 G（用于对比）"""
    a_norm = a / length_norm
    b_norm = b / length_norm
    c_norm = c / length_norm

    alpha = np.radians(alpha_deg)
    beta = np.radians(beta_deg)
    gamma = np.radians(gamma_deg)

    cos_alpha, cos_beta, cos_gamma = np.cos(alpha), np.cos(beta), np.cos(gamma)

    G = np.array([
        [a_norm**2, a_norm * b_norm * cos_gamma, a_norm * c_norm * cos_beta],
        [a_norm * b_norm * cos_gamma, b_norm**2, b_norm * c_norm * cos_alpha],
        [a_norm * c_norm * cos_beta, b_norm * c_norm * cos_alpha, c_norm**2]
    ])

    return G


# ==================== 验证单个样本 ====================
def validate_single_sample(json_path, coeffs, length_norm=30.0, verbose=False):
    """验证单个样本的重构精度"""

    # 读取原始数据
    with open(json_path, 'r') as f:
        data = json.load(f)

    orig = data['cell_parameters']
    a_orig = orig['a']
    b_orig = orig['b']
    c_orig = orig['c']
    alpha_orig = orig['alpha']
    beta_orig = orig['beta']
    gamma_orig = orig['gamma']

    # 从系数重构
    basis_matrices = get_basis_matrices()
    S_recon = coefficients_to_matrix(coeffs, basis_matrices)
    G_recon = S_recon @ S_recon
    a_rec, b_rec, c_rec, alpha_rec, beta_rec, gamma_rec = G_to_lattice_params(G_recon, length_norm)

    # 计算误差
    errors = {
        'a_abs': abs(a_rec - a_orig),
        'b_abs': abs(b_rec - b_orig),
        'c_abs': abs(c_rec - c_orig),
        'alpha_abs': abs(alpha_rec - alpha_orig),
        'beta_abs': abs(beta_rec - beta_orig),
        'gamma_abs': abs(gamma_rec - gamma_orig),
        'a_rel': abs(a_rec - a_orig) / a_orig * 100 if a_orig > 0 else 0,
        'b_rel': abs(b_rec - b_orig) / b_orig * 100 if b_orig > 0 else 0,
        'c_rel': abs(c_rec - c_orig) / c_orig * 100 if c_orig > 0 else 0,
    }

    # 也检查 G 的重构误差
    G_orig = lattice_params_to_G(a_orig, b_orig, c_orig, alpha_orig, beta_orig, gamma_orig, length_norm)
    G_error = np.linalg.norm(G_recon - G_orig, 'fro')
    errors['G_frobenius'] = G_error
    errors['G_rel'] = G_error / np.linalg.norm(G_orig, 'fro') * 100 if np.linalg.norm(G_orig) > 0 else 0

    if verbose:
        print(f"\n{'='*50}")
        print(f"Sample: {os.path.basename(json_path)}")
        print(f"{'='*50}")
        print(f"Parameter  | Original     | Reconstructed | Abs Error | Rel Error")
        print(f"{'-'*50}")
        print(f"a (Å)      | {a_orig:10.4f} | {a_rec:10.4f} | {errors['a_abs']:10.6f} | {errors['a_rel']:8.6f}%")
        print(f"b (Å)      | {b_orig:10.4f} | {b_rec:10.4f} | {errors['b_abs']:10.6f} | {errors['b_rel']:8.6f}%")
        print(f"c (Å)      | {c_orig:10.4f} | {c_rec:10.4f} | {errors['c_abs']:10.6f} | {errors['c_rel']:8.6f}%")
        print(f"α (°)      | {alpha_orig:10.4f} | {alpha_rec:10.4f} | {errors['alpha_abs']:10.6f} | -")
        print(f"β (°)      | {beta_orig:10.4f} | {beta_rec:10.4f} | {errors['beta_abs']:10.6f} | -")
        print(f"γ (°)      | {gamma_orig:10.4f} | {gamma_rec:10.4f} | {errors['gamma_abs']:10.6f} | -")
        print(f"{'-'*50}")
        print(f"G Frobenius error: {errors['G_frobenius']:.8f} ({errors['G_rel']:.6f}%)")

    return {
        'name': os.path.basename(json_path).replace('.json', ''),
        'a_orig': a_orig, 'a_rec': a_rec, 'a_error': errors['a_abs'], 'a_rel': errors['a_rel'],
        'b_orig': b_orig, 'b_rec': b_rec, 'b_error': errors['b_abs'], 'b_rel': errors['b_rel'],
        'c_orig': c_orig, 'c_rec': c_rec, 'c_error': errors['c_abs'], 'c_rel': errors['c_rel'],
        'alpha_orig': alpha_orig, 'alpha_rec': alpha_rec, 'alpha_error': errors['alpha_abs'],
        'beta_orig': beta_orig, 'beta_rec': beta_rec, 'beta_error': errors['beta_abs'],
        'gamma_orig': gamma_orig, 'gamma_rec': gamma_rec, 'gamma_error': errors['gamma_abs'],
        'G_error': errors['G_frobenius'], 'G_rel': errors['G_rel']
    }


def validate_split(split_name, basis_dir, data_dir, length_norm=30.0, max_samples=None):
    """验证整个 split 的数据"""

    split_basis_dir = os.path.join(basis_dir, split_name)
    split_json_dir = os.path.join(data_dir, split_name)

    if not os.path.exists(split_basis_dir):
        print(f"❌ Basis directory not found: {split_basis_dir}")
        return None

    if not os.path.exists(split_json_dir):
        print(f"❌ JSON directory not found: {split_json_dir}")
        return None

    npy_files = glob(os.path.join(split_basis_dir, "*_basis.npy"))

    if max_samples:
        npy_files = npy_files[:max_samples]

    print(f"\n📁 Validating {split_name} set: {len(npy_files)} samples")

    results = []

    for npy_path in tqdm(npy_files, desc=f"Validating {split_name}"):
        base_name = os.path.basename(npy_path).replace('_basis.npy', '')
        json_path = os.path.join(split_json_dir, f"{base_name}.json")

        if not os.path.exists(json_path):
            continue

        coeffs = np.load(npy_path)

        try:
            result = validate_single_sample(json_path, coeffs, length_norm, verbose=False)
            results.append(result)
        except Exception as e:
            print(f"❌ Error processing {base_name}: {e}")

    if not results:
        print(f"   No valid results for {split_name}")
        return None

    df = pd.DataFrame(results)

    print(f"\n{'='*60}")
    print(f"📊 Validation Results for {split_name}")
    print(f"{'='*60}")
    print(f"\n📏 Length Errors (Å):")
    print(f"   a: mean={df['a_error'].mean():.8f}, std={df['a_error'].std():.8f}, max={df['a_error'].max():.8f}")
    print(f"   b: mean={df['b_error'].mean():.8f}, std={df['b_error'].std():.8f}, max={df['b_error'].max():.8f}")
    print(f"   c: mean={df['c_error'].mean():.8f}, std={df['c_error'].std():.8f}, max={df['c_error'].max():.8f}")

    print(f"\n📏 Length Relative Errors (%):")
    print(f"   a: mean={df['a_rel'].mean():.8f}, std={df['a_rel'].std():.8f}, max={df['a_rel'].max():.8f}")
    print(f"   b: mean={df['b_rel'].mean():.8f}, std={df['b_rel'].std():.8f}, max={df['b_rel'].max():.8f}")
    print(f"   c: mean={df['c_rel'].mean():.8f}, std={df['c_rel'].std():.8f}, max={df['c_rel'].max():.8f}")

    print(f"\n📐 Angle Errors (°):")
    print(f"   α: mean={df['alpha_error'].mean():.8f}, std={df['alpha_error'].std():.8f}, max={df['alpha_error'].max():.8f}")
    print(f"   β: mean={df['beta_error'].mean():.8f}, std={df['beta_error'].std():.8f}, max={df['beta_error'].max():.8f}")
    print(f"   γ: mean={df['gamma_error'].mean():.8f}, std={df['gamma_error'].std():.8f}, max={df['gamma_error'].max():.8f}")

    print(f"\n🔢 G Matrix Errors:")
    print(f"   Frobenius: mean={df['G_error'].mean():.10f}, std={df['G_error'].std():.10f}")
    print(f"   Relative:  mean={df['G_rel'].mean():.8f}%, max={df['G_rel'].max():.8f}%")

    # 检查是否所有误差都很小
    max_rel_error = df['a_rel'].max()
    if max_rel_error < 0.001:  # 0.001% 相对误差
        print(f"\n🎉 All errors within numerical precision!")
    else:
        print(f"\n⚠️ Some errors are larger than expected (max rel error: {max_rel_error:.6f}%)")

    # 保存结果
    output_csv = os.path.join(split_basis_dir, f"{split_name}_validation_results.csv")
    df.to_csv(output_csv, index=False)
    print(f"\n💾 Results saved to: {output_csv}")

    return df


def main():
    data_root = "/data5/store1/yzj/CrystalFNO"
    basis_dir = os.path.join(data_root, "cvae_basis", "lattice_basis")
    data_dir = os.path.join(data_root, "data")

    print("=" * 60)
    print("🔍 Basis Decomposition Validation")
    print("=" * 60)
    print(f"Data root: {data_root}")
    print(f"Basis dir: {basis_dir}")
    print(f"Data dir:  {data_dir}")
    print("=" * 60)

    all_results = {}
    for split in ['train', 'val', 'test']:
        df = validate_split(split, basis_dir, data_dir, max_samples=100)  # 先测 100 个
        if df is not None:
            all_results[split] = df

    # 汇总
    print("\n" + "=" * 60)
    print("📊 OVERALL SUMMARY")
    print("=" * 60)

    summary_data = []
    for split, df in all_results.items():
        summary_data.append({
            'split': split,
            'samples': len(df),
            'a_rel_mean': df['a_rel'].mean(),
            'b_rel_mean': df['b_rel'].mean(),
            'c_rel_mean': df['c_rel'].mean(),
            'alpha_error_mean': df['alpha_error'].mean(),
            'beta_error_mean': df['beta_error'].mean(),
            'gamma_error_mean': df['gamma_error'].mean(),
            'G_rel_mean': df['G_rel'].mean()
        })

    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))

    summary_path = os.path.join(basis_dir, "validation_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\n💾 Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()