# 电子密度矩阵

import numpy as np
import json
import os
from tqdm import tqdm
from multiprocessing import Pool
import pandas as pd
from atomic_data import atomic_features


# ---------------------- 工具函数 ----------------------
def load_json_crystal(json_path):
    """从 JSON 文件加载晶体结构数据"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 提取晶胞参数
    cell_params = data['cell_parameters']
    a, b, c = cell_params['a'], cell_params['b'], cell_params['c']
    alpha, beta, gamma = cell_params['alpha'], cell_params['beta'], cell_params['gamma']

    # 转换为弧度
    alpha_rad, beta_rad, gamma_rad = np.radians([alpha, beta, gamma])
    cos_alpha, cos_beta, cos_gamma = np.cos([alpha_rad, beta_rad, gamma_rad])
    sin_gamma = np.sin(gamma_rad)

    # 计算晶格向量（标准晶体学变换矩阵）
    lattice_vectors = np.array([
        [a,
         b * cos_gamma,
         c * cos_beta],
        [0,
         b * sin_gamma,
         c * (cos_alpha - cos_beta * cos_gamma) / sin_gamma],
        [0,
         0,
         c * np.sqrt(1 + 2 * cos_alpha * cos_beta * cos_gamma
                     - cos_alpha**2 - cos_beta**2 - cos_gamma**2) / sin_gamma]
    ])

    # 提取原子信息
    atoms = []
    for atom in data['atoms']:
        symbol = atom['element']
        # JSON 中的分数坐标已经是标准格式
        frac_coords = np.array(atom['fractional_coords'])
        atoms.append((symbol, frac_coords))

    return lattice_vectors, atoms, data


def periodic_distance(p1, p2, lattice_vectors):
    """计算周期边界条件下的最小距离（向量化实现）"""
    # 确保输入是正确形状
    if len(p2.shape) == 1:
        p2 = p2.reshape(1, -1)

    # 转换为分数坐标
    inv_lattice = np.linalg.inv(lattice_vectors.T)
    frac_diff = np.dot(p2 - p1, inv_lattice.T)

    # 应用周期边界条件
    frac_diff -= np.round(frac_diff)

    # 转换回笛卡尔坐标并计算距离
    cart_diff = np.dot(frac_diff, lattice_vectors)
    distances = np.linalg.norm(cart_diff, axis=1)

    return distances


def gaussian_density(distance, sigma=0.5):
    """计算高斯型电子密度贡献"""
    return np.exp(-distance**2 / (2 * sigma**2)) / ((2 * np.pi * sigma**2) ** 1.5)


# ---------------------- 核心计算 ----------------------
def calculate_density_field(lattice_vectors, atoms, grid_size=64):
    """计算电子密度场"""
    density = np.zeros((grid_size, grid_size, grid_size), dtype=np.float32)

    # 生成网格点的分数坐标
    grid_points = np.indices((grid_size, grid_size, grid_size))
    grid_points = grid_points.reshape(3, -1).T + 0.5   # 体素中心
    grid_points = grid_points / grid_size              # 归一化到 [0,1)

    # 转换为笛卡尔坐标
    grid_cart = np.dot(grid_points, lattice_vectors)

    # 计算每个原子的贡献
    for symbol, frac_pos in tqdm(atoms, desc="计算原子贡献", leave=False):
        if symbol not in atomic_features:
            continue

        # 获取原子序数
        Z = atomic_features[symbol][0]

        # 原子位置（笛卡尔坐标）
        atom_cart = np.dot(frac_pos, lattice_vectors)

        # 计算距离（向量化）
        distances = periodic_distance(atom_cart, grid_cart, lattice_vectors)

        # 计算高斯密度贡献
        contributions = Z * gaussian_density(distances)

        # 累加到密度场
        density.flat += contributions

    # 归一化：确保密度场的总和为 1
    total_density = np.sum(density)
    if total_density > 0:
        density = density / total_density

    # max_density = np.max(density)
    # if max_density > 0:
    #     density = density / max_density
    return density


# ---------------------- 并行处理 ----------------------
def process_single_json(json_path, grid_size):
    """处理单个 JSON 文件"""
    try:
        # 加载 JSON 数据
        lattice_vectors, atoms, json_data = load_json_crystal(json_path)

        # 计算密度场
        density = calculate_density_field(lattice_vectors, atoms, grid_size)

        # 提取元数据
        material_id = json_data['materials_project_id']
        formula = json_data['formula']

        # 计算统计信息
        density_sum = np.sum(density)
        density_min = np.min(density)
        density_max = np.max(density)
        density_mean = np.mean(density)

        metadata = {
            'material_id': material_id,
            'formula': formula,
            'spacegroup_number': json_data['space_group']['number'],
            'spacegroup_symbol': json_data['space_group']['symbol'],
            'crystal_system': json_data['crystal_system'],
            'a': json_data['cell_parameters']['a'],
            'b': json_data['cell_parameters']['b'],
            'c': json_data['cell_parameters']['c'],
            'alpha': json_data['cell_parameters']['alpha'],
            'beta': json_data['cell_parameters']['beta'],
            'gamma': json_data['cell_parameters']['gamma'],
            'volume': json_data['cell_parameters']['volume'],
            'density_sum': float(density_sum),
            'density_min': float(density_min),
            'density_max': float(density_max),
            'density_mean': float(density_mean),
            'num_atoms': json_data['number_of_atoms'],
            'elements': ','.join(json_data['elements']),
            'density_path': f"{material_id}.npy",
            'json_source': os.path.basename(json_path)
        }

        return metadata, density

    except Exception as e:
        material_id = os.path.basename(json_path).replace('.json', '')
        print(f"\n处理失败 {material_id}: {str(e)}")
        return None, None


def find_json_files(json_dir):
    """查找指定目录下的所有 JSON 文件"""
    json_files = []
    for root, dirs, files in os.walk(json_dir):
        for file in files:
            if file.endswith('.json'):
                json_files.append(os.path.join(root, file))
    return sorted(json_files)


def process_json_directory(json_dir, output_dir, grid_size=64, n_workers=4):
    """主处理流程 - 处理 JSON 目录"""
    # 查找所有 JSON 文件
    json_files = find_json_files(json_dir)

    if not json_files:
        print(f"在目录 {json_dir} 中未找到 JSON 文件")
        return

    print(f"找到 {len(json_files)} 个 JSON 文件")

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    results = []
    processed_count = 0
    failed_count = 0

    # 准备任务列表
    tasks = [(json_file, grid_size) for json_file in json_files]

    # 使用多进程处理
    if n_workers > 1:
        with Pool(n_workers) as pool:
            # 使用 tqdm 显示进度
            with tqdm(total=len(tasks), desc="处理JSON文件") as pbar:
                for meta, density in pool.starmap(process_single_json, tasks):
                    if meta and density is not None:
                        # 保存密度矩阵
                        output_path = os.path.join(output_dir, meta['density_path'])
                        np.save(output_path, density)
                        results.append(meta)
                        processed_count += 1
                    else:
                        failed_count += 1
                    pbar.update(1)
    else:
        # 单进程模式（用于调试）
        with tqdm(total=len(tasks), desc="处理JSON文件") as pbar:
            for json_file, size in tasks:
                meta, density = process_single_json(json_file, size)
                if meta and density is not None:
                    output_path = os.path.join(output_dir, meta['density_path'])
                    np.save(output_path, density)
                    results.append(meta)
                    processed_count += 1
                else:
                    failed_count += 1
                pbar.update(1)

    # 保存元数据
    if results:
        metadata_df = pd.DataFrame(results)
        metadata_path = os.path.join(output_dir, "metadata.csv")
        metadata_df.to_csv(metadata_path, index=False)
        print(f"\n元数据已保存到: {metadata_path}")

    # 打印统计信息
    print("\n" + "=" * 60)
    print("处理完成!")
    print(f"总文件数: {len(json_files)}")
    print(f"成功处理: {processed_count}")
    print(f"处理失败: {failed_count}")
    print(f"输出目录: {output_dir}")

    # 保存处理统计
    stats = {
        'total_files': len(json_files),
        'processed': processed_count,
        'failed': failed_count,
        'output_directory': output_dir,
        'grid_size': grid_size
    }

    stats_path = os.path.join(output_dir, "processing_stats.json")
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)

    print(f"处理统计已保存到: {stats_path}")


# ---------------------- 主函数 ----------------------
def main():
    """主函数"""
    # 基础目录
    base_dir = "/data5/store1/yzj/CrystalFNO"

    # 定义所有需要处理的 split
    splits = ['train', 'val', 'test']

    # 处理参数
    grid_size = 32   # 体素网格大小
    n_workers = 4    # 并行进程数

    print("=" * 60)
    print("电子密度场计算工具")
    print("=" * 60)
    print(f"网格大小: {grid_size}³")
    print(f"并行进程: {n_workers}")
    print("=" * 60)

    # 依次处理每个 split
    for split in splits:
        json_dir = f"{base_dir}/data/{split}"
        output_dir = f"{base_dir}/data_process/Z_density_matrices/{split}"

        print("\n" + "=" * 60)
        print(f"Processing split: {split}")
        print("=" * 60)
        print(f"JSON目录: {json_dir}")
        print(f"输出目录: {output_dir}")
        print("=" * 60)

        process_json_directory(json_dir, output_dir, grid_size, n_workers)


if __name__ == "__main__":
    main()