# 晶胞参数编码器（傅里叶特征编码）

import numpy as np
import pandas as pd
import json
import os
from tqdm import tqdm
from multiprocessing import Pool


# ---------------------- 工具函数 ----------------------
def load_crystal_params_from_json(json_path):
    """
    从 JSON 文件加载标准惯用晶胞参数

    Args:
        json_path: JSON 文件路径

    Returns:
        tuple: (a, b, c, alpha, beta, gamma, material_id)
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 从 JSON 的标准惯用晶胞中提取参数
    cell_params = data['cell_parameters']

    a = cell_params['a']          # Å
    b = cell_params['b']          # Å
    c = cell_params['c']          # Å
    alpha = cell_params['alpha']  # 度
    beta = cell_params['beta']    # 度
    gamma = cell_params['gamma']  # 度
    material_id = data['materials_project_id']

    return a, b, c, alpha, beta, gamma, material_id


def fourier_encode(value, max_freq, normalization_factor):
    """
    对晶胞参数进行傅里叶编码

    数学原理:
        encoded = [cos(2π·1·x/T), cos(2π·2·x/T), ..., cos(2π·m·x/T),
                   sin(2π·1·x/T), sin(2π·2·x/T), ..., sin(2π·m·x/T)]
        其中 m = max_freq, T = normalization_factor

    Args:
        value: 要编码的值（长度或角度）
        max_freq: 最大频率数，决定输出维度的一半
        normalization_factor: 归一化因子 T

    Returns:
        np.ndarray: 形状为 (2*max_freq,) 的编码向量
    """
    # 生成频率序列 [1, 2, 3, ..., max_freq]
    freqs = np.arange(1, max_freq + 1)

    # 计算归一化后的值
    normalized_value = value / normalization_factor

    # 计算傅里叶编码 - 核心数学公式
    # cos(2π·f·x/T) 和 sin(2π·f·x/T)
    cos_vals = np.cos(2 * np.pi * freqs * normalized_value)
    sin_vals = np.sin(2 * np.pi * freqs * normalized_value)

    # 拼接成 2 * max_freq 维的向量
    encoded = np.concatenate([cos_vals, sin_vals], axis=0)

    return encoded


def encode_crystal_params(json_path, normalization_factors, max_freq=64):
    """
    从 JSON 文件提取晶胞参数并进行傅里叶特征编码

    Args:
        json_path: JSON 文件路径
        normalization_factors: 归一化因子字典
        max_freq: 最大频率数

    Returns:
        tuple: (metadata, encoded_structure)
    """
    try:
        # 从 JSON 加载晶胞参数
        a, b, c, alpha, beta, gamma, material_id = load_crystal_params_from_json(json_path)

        # 对每个参数进行傅里叶编码
        encoded_a = fourier_encode(a, max_freq, normalization_factors['a'])
        encoded_b = fourier_encode(b, max_freq, normalization_factors['b'])
        encoded_c = fourier_encode(c, max_freq, normalization_factors['c'])
        encoded_alpha = fourier_encode(alpha, max_freq, normalization_factors['alpha'])
        encoded_beta = fourier_encode(beta, max_freq, normalization_factors['beta'])
        encoded_gamma = fourier_encode(gamma, max_freq, normalization_factors['gamma'])

        # 堆叠成 [6, 2*max_freq] 的矩阵
        # 6个晶胞参数，每个参数编码为 128 维向量（当 max_freq=64 时）
        encoded_structure = np.stack([
            encoded_a, encoded_b, encoded_c,
            encoded_alpha, encoded_beta, encoded_gamma
        ], axis=0)

        # 元数据
        metadata = {
            'material_id': material_id,
            'a': a,
            'b': b,
            'c': c,
            'alpha': alpha,
            'beta': beta,
            'gamma': gamma,
            'encoded_params_path': f"{material_id}.npy"
        }

        return metadata, encoded_structure

    except Exception as e:
        material_id = os.path.basename(json_path).replace('.json', '')
        print(f"处理失败 {material_id}: {str(e)}")
        return None, None


# ---------------------- 核心处理 ----------------------
def process_single_json(args):
    """处理单个 JSON 文件，提取晶胞参数并编码"""
    json_path, normalization_factors, max_freq = args
    return encode_crystal_params(json_path, normalization_factors, max_freq)


def find_json_files(json_dir):
    """查找指定目录下的所有 JSON 文件"""
    json_files = []
    for root, dirs, files in os.walk(json_dir):
        for file in files:
            if file.endswith('.json'):
                json_files.append(os.path.join(root, file))
    return sorted(json_files)


def process_json_directory(json_dir, output_dir, normalization_factors, max_freq=64, n_workers=4):
    """
    主处理流程 - 处理 JSON 目录

    Args:
        json_dir: JSON 文件目录
        output_dir: 输出目录
        normalization_factors: 归一化因子字典
        max_freq: 最大频率数
        n_workers: 并行进程数
    """
    # 查找所有 JSON 文件
    json_files = find_json_files(json_dir)

    if not json_files:
        print(f"在目录 {json_dir} 中未找到 JSON 文件")
        return

    print(f"找到 {len(json_files)} 个 JSON 文件")
    print(f"目标编码形状: [6, {2 * max_freq}] = [6, {2 * max_freq}]")

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 先处理一个样本测试形状
    if json_files:
        print("\n=== 测试第一个样本 ===")
        test_meta, test_encoded = encode_crystal_params(
            json_files[0], normalization_factors, max_freq
        )

        if test_encoded is not None:
            print(f"测试样本 {test_meta['material_id']} 的参数:")
            print(f"  a={test_meta['a']:.3f} Å, b={test_meta['b']:.3f} Å, c={test_meta['c']:.3f} Å")
            print(f"  α={test_meta['alpha']:.2f}°, β={test_meta['beta']:.2f}°, γ={test_meta['gamma']:.2f}°")
            print(f"编码形状: {test_encoded.shape}")

            expected_shape = (6, 2 * max_freq)
            if test_encoded.shape == expected_shape:
                print(f"✅ 形状正确: {test_encoded.shape} == {expected_shape}")
            else:
                print(f"❌ 形状错误: {test_encoded.shape} != {expected_shape}")

        print("=== 测试结束 ===\n")

    results = []
    processed_count = 0
    failed_count = 0

    # 准备任务参数
    tasks = [(json_file, normalization_factors, max_freq) for json_file in json_files]

    # 使用多进程处理
    with Pool(n_workers) as pool:
        for i, (meta, encoded_structure) in enumerate(tqdm(
            pool.imap(process_single_json, tasks),
            total=len(json_files),
            desc="处理JSON文件"
        )):
            if meta and encoded_structure is not None:
                # 验证形状
                expected_shape = (6, 2 * max_freq)
                if encoded_structure.shape != expected_shape:
                    print(f"❌ 形状错误 {meta['material_id']}: {encoded_structure.shape} != {expected_shape}")
                    failed_count += 1
                    continue

                # 保存编码文件
                output_path = os.path.join(output_dir, meta['encoded_params_path'])
                np.save(output_path, encoded_structure)

                # 可选：验证保存的文件
                if (i + 1) % 500 == 0:
                    loaded_data = np.load(output_path)
                    if loaded_data.shape == expected_shape:
                        print(f"✅ 已处理 {i + 1} 个样本")

                results.append(meta)
                processed_count += 1
            else:
                failed_count += 1

    # 保存元数据
    if results:
        metadata_df = pd.DataFrame(results)
        metadata_path = os.path.join(output_dir, "metadata.csv")
        metadata_df.to_csv(metadata_path, index=False)

        print(f"\n处理完成!")
        print(f"总文件数: {len(json_files)}")
        print(f"成功处理: {processed_count}")
        print(f"处理失败: {failed_count}")
        print(f"元数据保存至: {metadata_path}")
        print(f"每个编码向量的形状: ({6}, {2 * max_freq})")

        # 显示统计信息
        print(f"\n晶胞参数统计:")
        print(f"  a: {metadata_df['a'].mean():.3f} ± {metadata_df['a'].std():.3f} Å")
        print(f"  b: {metadata_df['b'].mean():.3f} ± {metadata_df['b'].std():.3f} Å")
        print(f"  c: {metadata_df['c'].mean():.3f} ± {metadata_df['c'].std():.3f} Å")
        print(f"  α: {metadata_df['alpha'].mean():.2f} ± {metadata_df['alpha'].std():.2f}°")
        print(f"  β: {metadata_df['beta'].mean():.2f} ± {metadata_df['beta'].std():.2f}°")
        print(f"  γ: {metadata_df['gamma'].mean():.2f} ± {metadata_df['gamma'].std():.2f}°")
    else:
        print("没有成功处理的文件")


# ---------------------- 主函数 ----------------------
def main():
    """主函数"""
    # 定义归一化系数
    normalization_factors = {
        'a': 30.0,       # T = 30 Å for lengths a, b, c
        'b': 30.0,
        'c': 30.0,
        'alpha': 180.0,  # T = 180° for angles α, β, γ
        'beta': 180.0,
        'gamma': 180.0
    }

    # 配置路径
    json_dir = "/data5/store1/yzj/CrystalFNO/data/val"
    output_dir = "/data5/store1/yzj/CrystalFNO/data_process/lattice_encoder/val"

    # 处理参数
    max_freq = 15   # 频率数，输出维度为 2*max_freq = 30
    n_workers = 4   # 并行进程数

    print("=" * 60)
    print("晶胞参数傅里叶编码工具 (JSON版本)")
    print("=" * 60)
    print(f"数学原理: encoded(x) = [cos(2π·f·x/T), sin(2π·f·x/T)] for f=1...{max_freq}")
    print(f"归一化因子: 长度 T={normalization_factors['a']} Å, 角度 T={normalization_factors['alpha']}°")
    print(f"目标形状: [6个参数, {2 * max_freq}维编码] = [6, {2 * max_freq}]")
    print("=" * 60)
    print(f"JSON目录: {json_dir}")
    print(f"输出目录: {output_dir}")
    print(f"频率数: {max_freq}")
    print(f"并行进程: {n_workers}")
    print("=" * 60)

    # 运行处理
    process_json_directory(json_dir, output_dir, normalization_factors, max_freq, n_workers)


if __name__ == "__main__":
    main()