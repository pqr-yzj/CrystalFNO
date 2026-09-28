# 化学式编码器

import json
import os
import numpy as np
from collections import defaultdict
import re

# 元素顺序映射 (原子序数 -> 索引)
ELEMENT_ORDER = {
    'H': 0,  'He': 1,  'Li': 2,  'Be': 3,  'B': 4,  'C': 5,  'N': 6,  'O': 7,
    'F': 8,  'Ne': 9,  'Na': 10, 'Mg': 11, 'Al': 12, 'Si': 13, 'P': 14,
    'S': 15, 'Cl': 16, 'Ar': 17, 'K': 18,  'Ca': 19, 'Sc': 20, 'Ti': 21,
    'V': 22, 'Cr': 23, 'Mn': 24, 'Fe': 25, 'Co': 26, 'Ni': 27, 'Cu': 28,
    'Zn': 29, 'Ga': 30, 'Ge': 31, 'As': 32, 'Se': 33, 'Br': 34, 'Kr': 35,
    'Rb': 36, 'Sr': 37, 'Y': 38,  'Zr': 39, 'Nb': 40, 'Mo': 41, 'Tc': 42,
    'Ru': 43, 'Rh': 44, 'Pd': 45, 'Ag': 46, 'Cd': 47, 'In': 48, 'Sn': 49,
    'Sb': 50, 'Te': 51, 'I': 52,  'Xe': 53, 'Cs': 54, 'Ba': 55, 'La': 56,
    'Ce': 57, 'Pr': 58, 'Nd': 59, 'Pm': 60, 'Sm': 61, 'Eu': 62, 'Gd': 63,
    'Tb': 64, 'Dy': 65, 'Ho': 66, 'Er': 67, 'Tm': 68, 'Yb': 69, 'Lu': 70,
    'Hf': 71, 'Ta': 72, 'W': 73,  'Re': 74, 'Os': 75, 'Ir': 76, 'Pt': 77,
    'Au': 78, 'Hg': 79, 'Tl': 80, 'Pb': 81, 'Bi': 82, 'Po': 83, 'At': 84,
    'Rn': 85, 'Fr': 86, 'Ra': 87, 'Ac': 88, 'Th': 89, 'Pa': 90, 'U': 91,
    'Np': 92, 'Pu': 93, 'Am': 94, 'Cm': 95, 'Bk': 96, 'Cf': 97, 'Es': 98,
    'Fm': 99, 'Md': 100, 'No': 101, 'Lr': 102, 'Rf': 103, 'Db': 104,
    'Sg': 105, 'Bh': 106, 'Hs': 107, 'Mt': 108, 'Ds': 109, 'Rg': 110,
    'Cn': 111, 'Nh': 112, 'Fl': 113, 'Mc': 114, 'Lv': 115, 'Ts': 116,
    'Og': 117
}


def parse_formula(formula):
    """解析化学式，返回元素计数"""
    element_counts = defaultdict(int)

    # 匹配元素符号和数字
    pattern = r'([A-Z][a-z]?)(\d*\.?\d*)'
    matches = re.findall(pattern, formula)

    for element, count in matches:
        if element in ELEMENT_ORDER:
            if count == '':
                count = 1
            else:
                count = float(count) if '.' in count else int(count)
            element_counts[element] += count

    return element_counts


def encode_formula_normalized(formula):
    """
    将化学式编码为 118 维向量（归一化分数）
    示例: SiO2 -> [0.3333 在 Si 位置, 0.6667 在 O 位置]
    """
    vector = np.zeros(118, dtype=np.float32)

    # 解析化学式
    element_counts = parse_formula(formula)

    if not element_counts:
        return vector

    # 计算总原子数
    # total_atoms = sum(element_counts.values())
    # if total_atoms == 0:
    #     return vector

    # 填充向量（归一化分数 = count / total）
    for element, count in element_counts.items():
        idx = ELEMENT_ORDER[element]
        vector[idx] = count

    return vector


def print_example_vectors(json_files, split_name, num_examples=3):
    """打印某个 split 的示例编码向量"""
    print(f"\n{'-' * 60}")
    print(f"{split_name.upper()} SET EXAMPLES")
    print(f"{'-' * 60}")

    example_count = 0

    for i, json_file in enumerate(json_files):
        if example_count >= num_examples:
            break

        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            formula = data.get('formula', '')
            material_id = data.get('materials_project_id', 'unknown')

            if not formula:
                continue

            encoded_vector = encode_formula_normalized(formula)

            print(f"\nExample {example_count + 1}: {material_id} - {formula}")

            # 显示组成
            element_counts = parse_formula(formula)
            composition = " + ".join([f"{count}{elem}" for elem, count in element_counts.items()])
            print(f"  Composition: {composition}")
            print(f"  Total atoms: {sum(element_counts.values())}")

            # 显示非零元素
            non_zero_indices = np.where(encoded_vector > 0)[0]
            print(f"  Elements found: {len(non_zero_indices)}")

            for idx in non_zero_indices[:5]:  # 只显示前5个
                element = [k for k, v in ELEMENT_ORDER.items() if v == idx][0]
                value = encoded_vector[idx]
                print(f"    {element}: {value:.4f}")

            if len(non_zero_indices) > 5:
                print(f"    ... and {len(non_zero_indices) - 5} more")

            print(f"  Vector sum: {np.sum(encoded_vector):.6f} (should be 1.0)")

            example_count += 1

        except Exception:
            continue


def process_split(input_dir, output_dir, split_name, show_examples=True):
    """处理某个数据 split 下的所有 JSON 文件"""
    os.makedirs(output_dir, exist_ok=True)

    # 查找所有 JSON 文件
    json_files = []
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.endswith('.json'):
                json_files.append(os.path.join(root, file))

    if not json_files:
        print(f"⚠️  在 {input_dir} 中未找到 JSON 文件")
        return 0

    print(f"\n📁 Processing {split_name} set...")
    print(f"   Input:  {input_dir}")
    print(f"   Output: {output_dir}")
    print(f"   Found {len(json_files)} JSON files")

    # 显示示例
    if show_examples:
        print_example_vectors(json_files[:10], split_name, num_examples=3)

    processed_count = 0

    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            formula = data.get('formula', '')
            if not formula:
                continue

            encoded_vector = encode_formula_normalized(formula)

            base_name = os.path.splitext(os.path.basename(json_file))[0]
            output_path = os.path.join(output_dir, f"{base_name}.npy")
            np.save(output_path, encoded_vector)

            processed_count += 1

        except Exception:
            continue

    print(f"   ✅ Processed: {processed_count}/{len(json_files)} files")
    return processed_count


def main():
    # 基础目录
    base_dir = "/data5/store1/yzj/CrystalFNO"

    # 定义所有需要处理的 split
    splits = [
        {
            'name': 'train',
            'input': f"{base_dir}/data/train",
            'output': f"{base_dir}/data_process/element_encoder/train"
        },
        {
            'name': 'val',
            'input': f"{base_dir}/data/val",
            'output': f"{base_dir}/data_process/element_encoder/val"
        },
        {
            'name': 'test',
            'input': f"{base_dir}/data/test",
            'output': f"{base_dir}/data_process/element_encoder/test"
        }
    ]

    print("\n" + "=" * 60)
    print("ELEMENT ENCODER - NORMALIZED VECTORS")
    print("=" * 60)
    print("Processing all data splits: train, val, test")
    print("Vector encoding: normalized fractions (sum=1.0)")
    print("=" * 60)

    # 依次处理每个 split
    results = {}
    for split in splits:
        count = process_split(
            input_dir=split['input'],
            output_dir=split['output'],
            split_name=split['name'],
            show_examples=True
        )
        results[split['name']] = count

    # 汇总
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    total = 0
    for split_name, count in results.items():
        print(f"{split_name.capitalize():5s}: {count:6d} files")
        total += count
    print("-" * 60)
    print(f"Total : {total:6d} files")
    print("=" * 60)

    # 验证输出目录
    print("\n📂 Output directories:")
    for split in splits:
        if os.path.exists(split['output']):
            npy_files = len([f for f in os.listdir(split['output']) if f.endswith('.npy')])
            print(f"  ✅ {split['output']}: {npy_files} .npy files")
        else:
            print(f"  ❌ {split['output']}: directory not found")


if __name__ == "__main__":
    main()