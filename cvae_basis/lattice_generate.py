# generate_all_unique_formulas.py
# 使用 cvae_basis 模型生成晶胞参数
# 遍历测试集所有唯一化学式，每个化学式生成 100 个样本（无有效性检查）

import os
import sys
import torch
import numpy as np
import json
import random
from tqdm import tqdm
from collections import defaultdict

# 添加模型路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cvae_basis_model import CVAE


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


# ==================== 基矩阵相关函数 ====================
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


def G_to_lattice_params(G, length_norm=30.0):
    """
    从度量张量 G 提取晶胞参数（真实值）
    """
    a_norm = np.sqrt(max(G[0, 0], 0))
    b_norm = np.sqrt(max(G[1, 1], 0))
    c_norm = np.sqrt(max(G[2, 2], 0))

    a = a_norm * length_norm
    b = b_norm * length_norm
    c = c_norm * length_norm

    eps = 1e-10
    cos_alpha = G[1, 2] / (b_norm * c_norm + eps)
    cos_beta = G[0, 2] / (a_norm * c_norm + eps)
    cos_gamma = G[0, 1] / (a_norm * b_norm + eps)

    cos_alpha = np.clip(cos_alpha, -1, 1)
    cos_beta = np.clip(cos_beta, -1, 1)
    cos_gamma = np.clip(cos_gamma, -1, 1)

    alpha = np.degrees(np.arccos(cos_alpha))
    beta = np.degrees(np.arccos(cos_beta))
    gamma = np.degrees(np.arccos(cos_gamma))

    return a, b, c, alpha, beta, gamma


def coeffs_to_lattice_params(coeffs, basis_matrices, length_norm=30.0):
    """
    将 6 维系数转换为晶胞参数
    """
    S = coefficients_to_matrix(coeffs, basis_matrices)
    G = S.T @ S
    G = (G + G.T) / 2
    return G_to_lattice_params(G, length_norm)


# ==================== 傅里叶编码函数 ====================
def fourier_encode(value, max_freq, normalization_factor):
    """对晶胞参数进行傅里叶编码"""
    freqs = np.arange(1, max_freq + 1)
    normalized_value = value / normalization_factor

    cos_vals = np.cos(2 * np.pi * freqs * normalized_value)
    sin_vals = np.sin(2 * np.pi * freqs * normalized_value)

    return np.concatenate([cos_vals, sin_vals], axis=0)


def encode_lattice_params_fourier(lattice_params, max_freq=15):
    """
    对晶胞参数进行傅里叶特征编码
    """
    normalization_factors = {
        'a': 30.0,
        'b': 30.0,
        'c': 30.0,
        'alpha': 180.0,
        'beta': 180.0,
        'gamma': 180.0
    }

    a, b, c, alpha, beta, gamma = lattice_params

    encoded_a = fourier_encode(a, max_freq, normalization_factors['a'])
    encoded_b = fourier_encode(b, max_freq, normalization_factors['b'])
    encoded_c = fourier_encode(c, max_freq, normalization_factors['c'])
    encoded_alpha = fourier_encode(alpha, max_freq, normalization_factors['alpha'])
    encoded_beta = fourier_encode(beta, max_freq, normalization_factors['beta'])
    encoded_gamma = fourier_encode(gamma, max_freq, normalization_factors['gamma'])

    encoded = np.stack([
        encoded_a, encoded_b, encoded_c,
        encoded_alpha, encoded_beta, encoded_gamma
    ], axis=0)

    return encoded


# ==================== 数据加载函数 ====================
def get_formula_from_json(material_id, data_root):
    """从 JSON 文件读取化学式"""
    for split in ["test", "train", "val"]:
        json_path = os.path.join(data_root, "data", split, f"{material_id}.json")
        if os.path.exists(json_path):
            try:
                with open(json_path, 'r') as f:
                    data = json.load(f)
                return data.get('formula', None)
            except:
                pass
    return None


def sanitize_formula_for_folder(formula):
    """将化学式转换为合法的文件夹名"""
    return formula.replace(' ', '_').replace('/', '_')


def get_atom_count_from_condition(condition_path):
    """
    从条件向量 npy 文件计算原子总数
    条件向量是 118 维，各维度求和即为原子总数
    """
    try:
        condition = np.load(condition_path).astype(np.float32)
        return int(np.sum(condition))
    except Exception as e:
        print(f"      ⚠️ 读取条件向量失败: {e}")
        return None


# ==================== 生成函数（批量生成，无有效性检查） ====================
def batch_generate_samples(model, condition, num_samples, basis_matrices, length_norm, device='cuda'):
    """
    批量生成样本，无有效性检查
    """
    model.eval()
    samples = []

    with torch.no_grad():
        c = torch.FloatTensor(condition).unsqueeze(0).to(device)  # (1, 118)

        # 批量生成 num_samples 个样本
        generated = model.predict(c, num_samples=num_samples)  # shape: (1, num_samples, 6)
        generated = generated.squeeze(0).cpu().numpy()         # (num_samples, 6)

        for i in range(num_samples):
            coeffs = generated[i].flatten()  # (6,)

            # 转换为晶胞参数
            a, b, c_val, alpha, beta, gamma = coeffs_to_lattice_params(
                coeffs, basis_matrices, length_norm
            )
            lattice_params = np.array([a, b, c_val, alpha, beta, gamma])

            # 计算傅里叶编码
            fourier_encoded = encode_lattice_params_fourier(lattice_params, max_freq=15)

            samples.append({
                'coeffs': coeffs,
                'lattice_params': lattice_params,
                'fourier_encoding': fourier_encoded
            })

    return samples


def main():
    # ==================== 配置参数 ====================
    data_root = "/data5/store1/yzj/CrystalFNO"
    element_encoder_dir = os.path.join(data_root, "data_process", "element_encoder", "test")
    model_path = os.path.join(data_root, "cvae_basis", "training_output", "models", "best_model.pth")
    output_root = os.path.join(data_root, "cvae_basis", "generated_lattice")  # 输出目录

    # 生成参数
    num_samples_per_formula = 100  # 每个化学式生成 100 个样本
    random_seed = 42
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    length_norm = 30.0

    # 设置随机种子
    np.random.seed(random_seed)
    random.seed(random_seed)
    torch.manual_seed(random_seed)

    # 获取基矩阵
    basis_matrices = get_basis_matrices()

    print("\n" + "="*70)
    print("CVAE_BASIS GENERATION (All Unique Formulas in Test Set)")
    print("="*70)
    print(f"  Data root:           {data_root}")
    print(f"  Element encoder dir: {element_encoder_dir}")
    print(f"  Model path:          {model_path}")
    print(f"  Output root:         {output_root}")
    print(f"  Samples per formula: {num_samples_per_formula}")
    print(f"  Random seed:         {random_seed}")
    print(f"  Device:              {device}")
    print("="*70)

    # ==================== 1. 获取所有 material_id 和化学式，并计算原子总数 ====================
    print("\n📁 Loading material data and calculating atom counts...")

    material_info = []  # 存储 (material_id, formula, condition_path, atom_count)

    for root, dirs, files in os.walk(element_encoder_dir):
        for file in files:
            if file.endswith('.npy'):
                material_id = file.replace('.npy', '')
                formula = get_formula_from_json(material_id, data_root)

                if formula is not None:
                    condition_path = os.path.join(root, file)
                    atom_count = get_atom_count_from_condition(condition_path)

                    if atom_count is not None:
                        material_info.append({
                            'material_id': material_id,
                            'formula': formula,
                            'condition_path': condition_path,
                            'atom_count': atom_count
                        })

    print(f"  Found {len(material_info)} materials with valid formulas and atom counts")

    if len(material_info) == 0:
        print("❌ ERROR: No valid materials found!")
        return

    # ==================== 2. 按化学式去重 ====================
    formula_to_info = {}  # formula -> {material_id, condition_path, atom_count}

    for info in material_info:
        formula = info['formula']
        if formula not in formula_to_info:
            formula_to_info[formula] = {
                'material_id': info['material_id'],
                'condition_path': info['condition_path'],
                'atom_count': info['atom_count']
            }

    unique_formulas = list(formula_to_info.keys())
    num_unique = len(unique_formulas)
    print(f"  Unique formulas: {num_unique}")

    # 统计原子总数分布
    small_count = sum(1 for f in unique_formulas if formula_to_info[f]['atom_count'] <= 10)
    medium_count = sum(1 for f in unique_formulas if 10 < formula_to_info[f]['atom_count'] <= 20)
    large_count = num_unique - small_count - medium_count

    print(f"\n📊 唯一化学式统计:")
    print(f"  原子总数 ≤ 10:  {small_count} 个")
    print(f"  原子总数 11-20: {medium_count} 个")
    print(f"  原子总数 > 20:  {large_count} 个")

    # 估算磁盘空间
    total_samples = num_unique * num_samples_per_formula
    mb_estimated = total_samples * 1.0 / 1024  # 约 1KB/样本
    print(f"\n💾 估算磁盘空间: {mb_estimated:.0f} MB ({mb_estimated/1024:.2f} GB)")

    # ==================== 3. 加载模型 ====================
    print("\n🔧 Loading CVAE_basis model...")
    model = CVAE(cond_dim=118, input_dim=6, latent_dim=16, cond_embed_dim=32)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    print(f"✅ Model loaded from {model_path}")

    # ==================== 4. 创建输出目录 ====================
    os.makedirs(output_root, exist_ok=True)

    # ==================== 5. 统计信息 ====================
    total_samples_generated = 0
    formula_stats = {}

    print("\n🚀 Starting generation...")
    print("-"*70)
    print(f"将处理 {num_unique} 个唯一化学式，每个生成 {num_samples_per_formula} 个样本")
    print("-"*70)

    # ==================== 6. 处理每个化学式 ====================
    for formula_idx, formula in enumerate(tqdm(unique_formulas, desc="Generating formulas")):
        info = formula_to_info[formula]
        condition_path = info['condition_path']
        atom_count = info['atom_count']

        # 加载条件向量
        condition = np.load(condition_path).astype(np.float32)

        # 批量生成样本（无有效性检查）
        samples = batch_generate_samples(
            model, condition,
            num_samples=num_samples_per_formula,
            basis_matrices=basis_matrices,
            length_norm=length_norm,
            device=device
        )

        num_generated = len(samples)
        total_samples_generated += num_generated
        formula_stats[formula] = num_generated

        # 创建化学式文件夹
        safe_formula = sanitize_formula_for_folder(formula)
        formula_dir = os.path.join(output_root, safe_formula)
        os.makedirs(formula_dir, exist_ok=True)

        # 保存每个样本
        for sample_idx, sample_data in enumerate(samples):
            # 保存傅里叶编码
            fourier_path = os.path.join(formula_dir, f"sample{sample_idx+1}.npy")
            np.save(fourier_path, sample_data['fourier_encoding'])

            # 保存真实晶胞参数
            params_path = os.path.join(formula_dir, f"sample{sample_idx+1}_params.npy")
            np.save(params_path, sample_data['lattice_params'])

    # ==================== 7. 输出统计信息 ====================
    print("\n" + "="*70)
    print("GENERATION COMPLETED")
    print("="*70)
    print(f"  Total unique formulas processed: {num_unique}")
    print(f"  Total samples generated: {total_samples_generated}")
    print(f"  Output directory: {output_root}")

    # 实际磁盘空间
    print(f"\n💾 提示: 实际磁盘空间可能略大于估算值，因文件夹结构开销")

    # ==================== 8. 保存统计文件 ====================
    stats_path = os.path.join(output_root, "generation_statistics.txt")
    with open(stats_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("CVAE_BASIS GENERATION STATISTICS (All Unique Formulas)\n")
        f.write("="*70 + "\n")
        f.write(f"Random seed: {random_seed}\n")
        f.write(f"Total unique formulas: {num_unique}\n")
        f.write(f"Samples per formula: {num_samples_per_formula}\n")
        f.write(f"Total samples generated: {total_samples_generated}\n")
        f.write(f"Output directory: {output_root}\n\n")

        f.write("Atom count distribution:\n")
        f.write(f"  ≤10 atoms: {small_count}\n")
        f.write(f"  11-20 atoms: {medium_count}\n")
        f.write(f"  >20 atoms: {large_count}\n\n")

        f.write("="*70 + "\n")
        f.write("ALL UNIQUE FORMULAS LIST (with atom counts)\n")
        f.write("="*70 + "\n")
        for formula in sorted(unique_formulas):
            atom_count = formula_to_info[formula]['atom_count']
            count = formula_stats[formula]
            f.write(f"{formula:40s} (原子数={atom_count:3d}): {count:3d} samples\n")

    print(f"\n📁 Statistics saved to: {stats_path}")

    # 同时保存一个简短的化学式列表文件
    simple_list_path = os.path.join(output_root, "formulas_list.txt")
    with open(simple_list_path, 'w') as f:
        for formula in sorted(unique_formulas):
            f.write(f"{formula}\n")

    print(f"📁 Formula list saved to: {simple_list_path}")
    print("\n✅ DONE!")


if __name__ == "__main__":
    main()