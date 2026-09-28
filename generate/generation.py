#!/usr/bin/env python3
"""
CIF 生成接口 - 输入化学式（单个或批量），批量生成晶体结构 CIF 文件

用法:
  交互模式:       python generate_cif_with_selection.py
  命令行模式:     python generate_cif_with_selection.py --formula Ac2O3 --num 5
  批量模式:       python generate_cif_with_selection.py --formula_file formula1.txt
  自动扫描模式:   python generate_cif_with_selection.py --batch
  快速模式:       python generate_cif_with_selection.py -f SiO2 -n 5 --quick
"""

import os
import sys
import re
import glob
import argparse
import torch
import numpy as np
from tqdm import tqdm

# ==================== 路径配置 ====================
PROJECT_ROOT = '/data5/store1/yzj/CrystalFNO'
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

CVAE_MODEL_PATH = os.path.join(PROJECT_ROOT, 'cvae_basis', 'training_output', 'models', 'best_model.pth')
FNO_NUM_PATH = os.path.join(PROJECT_ROOT, 'fno', 'training_output_num', 'model', 'best_model.pth')
FNO_Z_PATH = os.path.join(PROJECT_ROOT, 'fno', 'training_output_Z', 'model', 'best_model.pth')

sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'cvae_basis'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'fno'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'postprocessor'))

from cvae_basis.cvae_basis_model import CVAE
from fno.fno_model import FNO3d
from cvae_basis.lattice_generate import get_basis_matrices, batch_generate_samples
from postprocessor.post_processing_for_cvae_basis import (
    find_cubic_peaks, build_ellipsoid_candidate_set,
    PositionOptimizer, WeightOptimizer,
    assign_elements_by_weights, parse_formula,
    get_lattice_vectors_from_params,
    sanitize_formula_for_folder
)

# ==================== 设备配置 ====================
if torch.cuda.is_available():
    device = torch.device("cuda:0")
    print(f"使用设备: {device}")
    print(f"可用GPU数量: {torch.cuda.device_count()}")
else:
    device = torch.device("cpu")
    print("使用CPU")


# ==================== 元素周期表 ====================
ELEMENTS = [
    'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne',
    'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar', 'K', 'Ca',
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Y', 'Zr',
    'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn',
    'Sb', 'Te', 'I', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd',
    'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb',
    'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
    'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn', 'Fr', 'Ra', 'Ac', 'Th',
    'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf', 'Es', 'Fm',
    'Md', 'No', 'Lr', 'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds',
    'Rg', 'Cn', 'Nh', 'Fl', 'Mc', 'Lv', 'Ts', 'Og'
]


# ==================== 化学式解析 ====================
def formula_to_vector(formula_str):
    vector = np.zeros(118, dtype=np.float32)
    pattern = r'([A-Z][a-z]?)(\d*)'
    matches = re.findall(pattern, formula_str.replace(' ', ''))
    for elem, count_str in matches:
        if elem in ELEMENTS:
            idx = ELEMENTS.index(elem)
            cnt = int(count_str) if count_str else 1
            vector[idx] += cnt
        else:
            raise ValueError(f"未知元素: {elem}")
    return vector


def parse_formula_string(formula_str):
    vector = formula_to_vector(formula_str)
    parts = []
    for elem, cnt in zip(ELEMENTS, vector):
        if cnt > 0:
            parts.append(f"{elem}{int(cnt)}" if cnt > 1 else elem)
    return "_".join(parts), vector


def print_element_table():
    print("\n" + "=" * 70)
    print("可用元素列表 (按原子序数排列)")
    print("=" * 70)
    rows = []
    for i in range(0, 118, 10):
        row = []
        for j in range(10):
            if i + j < 118:
                row.append(f"{ELEMENTS[i+j]}")
        rows.append(row)
    for row in rows:
        print("  ".join(f"{e:3s}" for e in row))
    print("=" * 70)
    print("示例: Ac2O3, SiO2, Fe2O3, Na2O, CaCO3")
    print("=" * 70)


# ==================== 保存 CIF ====================
def save_cif(filepath, formula, lattice_params, positions, elements, weights):
    a, b, c, alpha, beta, gamma = lattice_params
    sorted_idx = np.argsort(weights)[::-1]

    with open(filepath, 'w') as f:
        f.write(f"data_{formula}\n")
        f.write("_symmetry_space_group_name_H-M   'P 1'\n")
        f.write(f"_cell_length_a   {a:.8f}\n")
        f.write(f"_cell_length_b   {b:.8f}\n")
        f.write(f"_cell_length_c   {c:.8f}\n")
        f.write(f"_cell_angle_alpha   {alpha:.8f}\n")
        f.write(f"_cell_angle_beta    {beta:.8f}\n")
        f.write(f"_cell_angle_gamma   {gamma:.8f}\n")
        f.write("_symmetry_Int_Tables_number   1\n")
        f.write(f"_chemical_formula_structural   {formula}\n\n")
        f.write("loop_\n _symmetry_equiv_pos_site_id\n _symmetry_equiv_pos_as_xyz\n  1  'x, y, z'\n\n")
        f.write("loop_\n _atom_site_type_symbol\n _atom_site_label\n _atom_site_symmetry_multiplicity\n")
        f.write(" _atom_site_fract_x\n _atom_site_fract_y\n _atom_site_fract_z\n _atom_site_occupancy\n")
        for i, idx in enumerate(sorted_idx, 1):
            elem = elements[idx]
            pos = positions[idx]
            f.write(f"  {elem}  {elem}{i}  1  {pos[0]:.8f}  {pos[1]:.8f}  {pos[2]:.8f}  1\n")


# ==================== 生成单个样本 ====================
def generate_one_sample(formula, condition, models, args):
    samples = batch_generate_samples(
        args['cvae_model'], condition,
        num_samples=1,
        basis_matrices=args['basis_matrices'],
        length_norm=args['length_norm'],
        device=device
    )
    if not samples:
        return None

    sample = samples[0]
    lattice_params = sample['lattice_params']
    fourier_encoding = sample['fourier_encoding']

    lattice_tensor = torch.from_numpy(fourier_encoding).float().unsqueeze(0).to(device)
    element_tensor = torch.from_numpy(condition).float().unsqueeze(0).to(device)

    with torch.no_grad():
        pred_num = models['num'](lattice_tensor, element_tensor).squeeze(0).cpu().numpy()
        pred_density = models['density'](lattice_tensor, element_tensor).squeeze(0).cpu().numpy()

    a, b, c, alpha, beta, gamma = lattice_params
    lattice_vectors = get_lattice_vectors_from_params(a, b, c, alpha, beta, gamma)

    elements_list = parse_formula(formula)
    num_atoms = len(elements_list)

    cubic_peaks = find_cubic_peaks(pred_num)
    if len(cubic_peaks) < num_atoms:
        return None

    candidates, _ = build_ellipsoid_candidate_set(
        cubic_peaks, lattice_vectors, num_atoms,
        args['initial_c'], args['sigma'], args['c_step'], args['min_c']
    )
    if len(candidates) < num_atoms:
        return None

    initial_positions = np.array([p['frac_coords'] for p in candidates[:num_atoms]])

    pos_opt = PositionOptimizer(lattice_vectors, args['grid_size'], args['sigma'], device)
    optimized_positions, _, _ = pos_opt.optimize(
        initial_positions, pred_num,
        lr=args['pos_lr'], max_iter=args['pos_max_iter'], patience=args['pos_patience']
    )

    init_weights = []
    for pos in optimized_positions:
        i = int(pos[0] * args['grid_size'])
        j = int(pos[1] * args['grid_size'])
        k = int(pos[2] * args['grid_size'])
        i = min(max(i, 0), args['grid_size'] - 1)
        j = min(max(j, 0), args['grid_size'] - 1)
        k = min(max(k, 0), args['grid_size'] - 1)
        init_weights.append(pred_density[i, j, k])
    init_weights = np.array(init_weights)

    weight_opt = WeightOptimizer(lattice_vectors, optimized_positions, args['grid_size'], args['sigma'], device)
    optimized_weights, l1_loss, _ = weight_opt.optimize(
        init_weights, pred_density,
        lr=args['weight_lr'], max_iter=args['weight_max_iter'], patience=args['weight_patience']
    )

    final_atoms = assign_elements_by_weights(optimized_positions, optimized_weights, formula)
    final_elements = [atom['element'] for atom in final_atoms]

    return {
        'positions': optimized_positions,
        'elements': final_elements,
        'weights': optimized_weights,
        'lattice_params': lattice_params,
        'l1_loss': l1_loss
    }


# ==================== 模型加载（只加载一次，缓存复用） ====================
_MODEL_CACHE = {}


def load_all_models(verbose=True):
    """加载 CVAE + FNO 模型（只加载一次）"""
    global _MODEL_CACHE
    if _MODEL_CACHE:
        return _MODEL_CACHE

    if verbose:
        print("\n🔧 加载模型中...")

    cvae_model = CVAE(cond_dim=118, input_dim=6, latent_dim=16, cond_embed_dim=32)
    cvae_model.load_state_dict(torch.load(CVAE_MODEL_PATH, map_location=device))
    cvae_model.to(device).eval()

    fno_models = {}
    for name, path in [('num', FNO_NUM_PATH), ('density', FNO_Z_PATH)]:
        model = FNO3d(modes1=16, modes2=16, modes3=16, width=16, grid_size=32)
        checkpoint = torch.load(path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device).eval()
        fno_models[name] = model

    _MODEL_CACHE = {
        'cvae_model': cvae_model,
        'fno_models': fno_models,
    }

    if verbose:
        print("✅ 模型加载完成")

    return _MODEL_CACHE


# ==================== 核心生成函数 ====================
def run_generation(formula_str, num_samples, sample_multiplier=10, verbose=True, quick=False):
    """
    核心生成函数，供命令行和交互模式调用

    Args:
        formula_str: 化学式字符串
        num_samples: 需要生成的 CIF 数量
        sample_multiplier: 采样倍数（实际采样 = num_samples * sample_multiplier）
        verbose: 是否打印详细信息
        quick: 快速模式（更少的优化迭代次数）

    Returns:
        saved_files: list of 保存的 CIF 文件路径
    """
    if verbose:
        print("\n" + "=" * 70)
        print(f"处理化学式: {formula_str}")
        print("=" * 70)

    # 解析化学式
    try:
        formula, condition = parse_formula_string(formula_str)
        if verbose:
            print(f"✅ 化学式: {formula}")
    except ValueError as e:
        print(f"❌ 解析失败 {formula_str}: {e}")
        return None

    # 检查输出目录（断点续跑）
    output_dir = os.path.join(SCRIPT_DIR, 'generated_cifs_with_selection',
                              sanitize_formula_for_folder(formula))
    if os.path.exists(output_dir) and os.listdir(output_dir):
        existing_cifs = [f for f in os.listdir(output_dir) if f.endswith('.cif')]
        if len(existing_cifs) >= num_samples:
            if verbose:
                print(f"⏭️  已存在 {len(existing_cifs)} 个 CIF，跳过")
            return None

    # 加载模型（缓存）
    cache = load_all_models(verbose=verbose)
    cvae_model = cache['cvae_model']
    fno_models = cache['fno_models']

    # 参数
    if quick:
        pos_max_iter = 150
        weight_max_iter = 150
    else:
        pos_max_iter = 300
        weight_max_iter = 300

    args = {
        'cvae_model': cvae_model,
        'basis_matrices': get_basis_matrices(),
        'length_norm': 30.0,
        'initial_c': 0.5, 'c_step': 0.1, 'min_c': 0.1,
        'sigma': 0.5, 'grid_size': 32,
        'pos_lr': 0.01, 'pos_max_iter': pos_max_iter, 'pos_patience': 30,
        'weight_lr': 0.0001, 'weight_max_iter': weight_max_iter, 'weight_patience': 30,
        'models': fno_models
    }

    # 生成
    actual_samples = num_samples * sample_multiplier
    if verbose:
        print(f"\n🚀 开始生成 (采样 {actual_samples} 个，筛选最优 {num_samples} 个)...")

    results = []
    pbar = tqdm(range(actual_samples), desc="生成进度") if verbose else range(actual_samples)
    for _ in pbar:
        res = generate_one_sample(formula, condition, fno_models, args)
        if res:
            results.append(res)

    if not results:
        print(f"❌ {formula}: 没有成功生成的样本")
        return None

    # 排序取最优
    results.sort(key=lambda x: x['l1_loss'])
    top_results = results[:num_samples]

    # 保存 CIF
    os.makedirs(output_dir, exist_ok=True)

    if verbose:
        print(f"\n💾 保存 CIF 到: {output_dir}")

    saved_files = []
    for i, res in enumerate(top_results, 1):
        filepath = os.path.join(output_dir, f"{formula}_sample{i}.cif")
        save_cif(filepath, formula, res['lattice_params'], res['positions'], res['elements'], res['weights'])
        saved_files.append(filepath)

    if verbose:
        print(f"\n✅ 完成! 已保存 {len(top_results)} 个 CIF 文件")
        print(f"   L1 损失范围: {top_results[0]['l1_loss']:.6f} ~ {top_results[-1]['l1_loss']:.6f}")

    return saved_files


# ==================== 批量处理 txt 文件 ====================
def read_formulas_from_txt(txt_path):
    """从 txt 文件读取化学式列表（每行一个，忽略空行和注释）"""
    formulas = []
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            formulas.append(line)
    return formulas


def run_batch_from_files(txt_files, num_samples, sample_multiplier=10, verbose=True, quick=False):
    """
    批量处理多个 txt 文件中的所有化学式

    Args:
        txt_files: list of txt 文件路径
        num_samples: 每个化学式生成的 CIF 数量
        sample_multiplier: 采样倍数
        verbose: 是否打印详细信息
        quick: 快速模式
    """
    print("\n" + "=" * 70)
    print("批量 CIF 生成")
    print("=" * 70)

    # 收集所有化学式
    all_formulas = []
    for txt_path in txt_files:
        if not os.path.exists(txt_path):
            print(f"⚠️  文件不存在: {txt_path}")
            continue
        formulas = read_formulas_from_txt(txt_path)
        print(f"  {os.path.basename(txt_path)}: {len(formulas)} 个化学式")
        all_formulas.extend(formulas)

    # 去重（保持顺序）
    seen = set()
    unique_formulas = []
    for f in all_formulas:
        if f not in seen:
            seen.add(f)
            unique_formulas.append(f)

    print(f"\n总计: {len(all_formulas)} 个化学式，去重后: {len(unique_formulas)} 个")
    print(f"每个化学式生成 {num_samples} 个 CIF（采样 {num_samples * sample_multiplier} 个）")
    print("=" * 70)

    if not unique_formulas:
        print("❌ 没有找到任何化学式")
        return

    # 预加载模型（只加载一次）
    load_all_models(verbose=True)

    # 逐个化学式处理
    success_count = 0
    skip_count = 0
    fail_count = 0

    for idx, formula_str in enumerate(unique_formulas, 1):
        print(f"\n[{idx}/{len(unique_formulas)}] {formula_str}")
        try:
            result = run_generation(
                formula_str, num_samples,
                sample_multiplier=sample_multiplier,
                verbose=False,   # 批量模式下简化输出
                quick=quick
            )
            if result is None:
                # 判断是跳过还是失败
                try:
                    formula, _ = parse_formula_string(formula_str)
                    output_dir = os.path.join(SCRIPT_DIR, 'generated_cifs_with_selection',
                                              sanitize_formula_for_folder(formula))
                    if os.path.exists(output_dir) and os.listdir(output_dir):
                        skip_count += 1
                        print(f"   ⏭️  已存在，跳过")
                    else:
                        fail_count += 1
                        print(f"   ❌ 生成失败")
                except Exception:
                    fail_count += 1
                    print(f"   ❌ 解析/生成失败")
            else:
                success_count += 1
                print(f"   ✅ 成功生成 {len(result)} 个 CIF")
        except Exception as e:
            fail_count += 1
            print(f"   ❌ 异常: {e}")
            import traceback
            traceback.print_exc()

    # 汇总
    print("\n" + "=" * 70)
    print("批量生成完成!")
    print("=" * 70)
    print(f"  总化学式: {len(unique_formulas)}")
    print(f"  成功: {success_count}")
    print(f"  跳过: {skip_count}")
    print(f"  失败: {fail_count}")
    print(f"  输出目录: {os.path.join(SCRIPT_DIR, 'generated_cifs_with_selection')}")
    print("=" * 70)


# ==================== 主程序 ====================
def main():
    parser = argparse.ArgumentParser(
        description='CIF 生成接口 - 输入化学式（单个或批量），批量生成晶体结构 CIF 文件',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  交互模式:       python generate_cif_with_selection.py
  命令行模式:     python generate_cif_with_selection.py -f Ac2O3 -n 5
  指定 txt 文件:  python generate_cif_with_selection.py --formula_file formula1.txt
  自动扫描:       python generate_cif_with_selection.py --batch
  快速模式:       python generate_cif_with_selection.py --batch --quick
        """
    )
    parser.add_argument('-f', '--formula', type=str, help='化学式 (如 Ac2O3, SiO2)')
    parser.add_argument('-n', '--num', type=int, default=5,
                       help='需要生成的 CIF 数量 (默认: 5)')
    parser.add_argument('-m', '--multiplier', type=int, default=10,
                       help='采样倍数，实际采样 = num * multiplier (默认: 10)')
    parser.add_argument('--formula_file', type=str, default=None,
                       help='指定一个 txt 文件，批量处理其中的化学式')
    parser.add_argument('--batch', action='store_true',
                       help='自动扫描脚本目录下所有 formula*.txt 并批量处理')
    parser.add_argument('--quick', action='store_true',
                       help='快速模式（位置优化 150 次，权重优化 150 次）')

    args = parser.parse_args()

    # 模式 1: 单个化学式（命令行）
    if args.formula:
        run_generation(
            args.formula, args.num,
            sample_multiplier=args.multiplier,
            verbose=True,
            quick=args.quick
        )
        return

    # 模式 2: 指定 txt 文件
    if args.formula_file:
        txt_path = args.formula_file
        if not os.path.isabs(txt_path):
            txt_path = os.path.join(SCRIPT_DIR, txt_path)
        run_batch_from_files(
            [txt_path], args.num,
            sample_multiplier=args.multiplier,
            verbose=True,
            quick=args.quick
        )
        return

    # 模式 3: 自动扫描 formula*.txt
    if args.batch:
        pattern = os.path.join(SCRIPT_DIR, 'formula*.txt')
        txt_files = sorted(glob.glob(pattern))
        if not txt_files:
            print(f"❌ 未找到任何 formula*.txt 文件（搜索路径: {pattern}）")
            return
        print(f"🔍 自动扫描到 {len(txt_files)} 个 txt 文件:")
        for f in txt_files:
            print(f"    - {os.path.basename(f)}")
        run_batch_from_files(
            txt_files, args.num,
            sample_multiplier=args.multiplier,
            verbose=True,
            quick=args.quick
        )
        return

    # 模式 4: 交互模式
    print("=" * 70)
    print("CIF 生成接口 - 交互模式")
    print("=" * 70)
    print_element_table()

    while True:
        formula_input = input("\n请输入化学式 (如 Ac2O3, SiO2): ").strip()
        if not formula_input:
            print("❌ 请输入化学式")
            continue
        try:
            formula, _ = parse_formula_string(formula_input)
            print(f"✅ 解析成功: {formula}")
            break
        except ValueError as e:
            print(f"❌ 解析失败: {e}")
            continue

    while True:
        try:
            N = int(input(f"\n请输入需要生成的 CIF 数量 (默认 {args.num}): ").strip() or args.num)
            if N > 0:
                break
            print("请输入正整数")
        except ValueError:
            print("请输入有效数字")

    run_generation(formula_input, N, sample_multiplier=args.multiplier, verbose=True, quick=args.quick)


if __name__ == "__main__":
    main()