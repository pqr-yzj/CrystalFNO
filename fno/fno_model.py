# 改进 FNO 模型，压缩化学式编码空间

import torch
import torch.nn as nn
import torch.nn.functional as F
import os


class ManualCircularPad3d(nn.Module):
    """手动实现的 3D Circular Padding"""

    def __init__(self, padding):
        super().__init__()
        if isinstance(padding, int):
            self.padding = (padding,) * 6  # (left, right, top, bottom, front, back)
        else:
            assert len(padding) == 6
            self.padding = padding

    def forward(self, x):
        pad_front, pad_back, pad_top, pad_bottom, pad_left, pad_right = self.padding

        # D 维度 (depth)
        if pad_front > 0 or pad_back > 0:
            x = torch.cat([
                x[..., -pad_front:, :, :],
                x,
                x[..., :pad_back, :, :]
            ], dim=-3)

        # H 维度 (height)
        if pad_top > 0 or pad_bottom > 0:
            x = torch.cat([
                x[..., -pad_top:, :],
                x,
                x[..., :pad_bottom, :]
            ], dim=-2)

        # W 维度 (width)
        if pad_left > 0 or pad_right > 0:
            x = torch.cat([
                x[..., -pad_left:],
                x,
                x[..., :pad_right]
            ], dim=-1)

        return x


class SpectralConv3d(nn.Module):
    """32³ 尺寸的 3D 谱卷积"""

    def __init__(self, in_channels, out_channels, modes1, modes2, modes3):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1  # 第一维模态数
        self.modes2 = modes2  # 第二维模态数
        self.modes3 = modes3  # 第三维模态数（RFFT 后是 modes3//2+1）

        # 复数权重初始化
        scale = 1. / (in_channels * out_channels)
        self.weight = nn.Parameter(
            scale * torch.randn(
                in_channels, out_channels, modes1, modes2, modes3,
                dtype=torch.complex64
            )
        )

    def forward(self, x):
        batchsize = x.shape[0]

        # 实数傅里叶变换（RFFT）在最后三个维度
        x_ft = torch.fft.rfftn(x.float(), dim=(-3, -2, -1), norm='ortho')

        # 注意：32×32×32 的 RFFT 输出在最后一个维度是 32//2+1 = 17
        out_ft = torch.zeros(
            batchsize, self.out_channels,
            x.size(-3), x.size(-2), x.size(-1) // 2 + 1,  # 32, 32, 17
            dtype=torch.complex64, device=x.device
        )

        # 只在低频模态上进行操作
        out_ft[..., :self.modes1, :self.modes2, :self.modes3] = torch.einsum(
            "bixyz,ioxyz->boxyz",
            x_ft[..., :self.modes1, :self.modes2, :self.modes3],
            self.weight
        )

        # 逆变换回空间域
        return torch.fft.irfftn(
            out_ft, s=(x.size(-3), x.size(-2), x.size(-1)), norm='ortho'
        )


class ElementEncoder(nn.Module):
    """元素编码器 - 输出单通道 32³ 特征

    编码策略：
    1. 118 维元素特征 -> 线性映射到 4×4×4 = 64 维
    2. reshape 成 (4, 4, 4) 的 3D 网格
    3. 最近邻上采样到 (32, 32, 32)
    4. 添加通道维度 -> 输出 (1, 32, 32, 32)
    """

    def __init__(self, grid_size=32, hidden_dim=512):
        super().__init__()
        self.grid_size = grid_size
        self.target_volume = 4 * 4 * 4  # 64

        # 118 → 512 → 256 → 64
        self.encoder = nn.Sequential(
            nn.Linear(118, hidden_dim),                    # ~60k 参数
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),        # 可选，再加一层
            nn.LeakyReLU(),
            nn.Linear(hidden_dim // 2, self.target_volume)
        )

    def forward(self, element_vector):
        """
        Args:
            element_vector: [batch_size, 118] 元素特征向量
        Returns:
            [batch_size, 1, 32, 32, 32] 编码后的 3D 特征
        """
        batch_size = element_vector.size(0)

        # Step 1: 118 维 -> 64 维
        encoded = self.encoder(element_vector)  # [B, 64]

        # Step 2: Reshape 成 3D 体积 (depth=4, height=4, width=4)
        encoded_3d = encoded.view(batch_size, 4, 4, 4)  # [B, 4, 4, 4]

        # Step 3: 添加通道维度并上采样到 (32, 32, 32)
        encoded_3d = encoded_3d.unsqueeze(1)  # [B, 1, 4, 4, 4]

        # 最近邻上采样到目标尺寸
        encoded_upsampled = F.interpolate(
            encoded_3d,
            size=(self.grid_size, self.grid_size, self.grid_size),  # (32, 32, 32)
            mode='nearest'
        )  # [B, 1, 32, 32, 32]

        return encoded_upsampled


class LatticeEncoder(nn.Module):
    """晶格参数编码器 - 将 [6,30] 整体映射到单通道 32³ 特征"""

    def __init__(self, grid_size=32, hidden_dim=512):
        super().__init__()
        self.grid_size = grid_size
        self.target_volume = 16 * 16 * 16  # 4096

        # 180 → 512 → 4096
        self.encoder = nn.Sequential(
            nn.Linear(6 * 30, hidden_dim),               # 180*512 = 92,160
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, self.target_volume),   # 512*4096 = 2,097,152
            nn.LeakyReLU()
        )

    def forward(self, lattice_params):
        batch_size = lattice_params.size(0)
        lattice_flat = lattice_params.view(batch_size, -1)  # [B, 180]
        encoded = self.encoder(lattice_flat)                # [B, 4096]
        encoded_3d = encoded.view(batch_size, 16, 16, 16)   # [B, 16, 16, 16]
        encoded_3d = encoded_3d.unsqueeze(1)                # [B, 1, 16, 16, 16]
        encoded_upsampled = F.interpolate(
            encoded_3d,
            size=(self.grid_size, self.grid_size, self.grid_size),
            mode='nearest'
        )
        return encoded_upsampled


class DualChannelFusion(nn.Module):
    """双通道融合模块 - 32³ 版本"""

    def __init__(self, grid_size=32):
        super().__init__()
        self.grid_size = grid_size

        # 输入：2 个通道 [B, 2, 32, 32, 32]
        # 输出：1 个通道 [B, 1, 32, 32, 32]
        self.fusion_conv = nn.Sequential(
            # 第一层：提取特征
            nn.Conv3d(2, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            # 第二层：进一步处理
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            # 第三层：降为单通道
            nn.Conv3d(16, 1, kernel_size=1),
            nn.ReLU()
        )

    def forward(self, lattice_features, element_features):
        """
        Args:
            lattice_features: [batch_size, 1, 32, 32, 32] 晶格特征
            element_features: [batch_size, 1, 32, 32, 32] 元素特征
        Returns:
            [batch_size, 1, 32, 32, 32] 融合后的特征
        """
        # 拼接两个单通道特征 -> [B, 2, 32, 32, 32]
        combined = torch.cat([lattice_features, element_features], dim=1)

        # 通过卷积融合特征
        fused_features = self.fusion_conv(combined)

        return fused_features


class FNO3d(nn.Module):
    """32×32×32 尺寸的 FNO3d 模型"""

    def __init__(self, modes1=16, modes2=16, modes3=9, width=16, grid_size=32):
        """
        参数说明：
        modes1, modes2: 空间维度的低频模态数（通常取 grid_size/2）
        modes3: 频域维度的低频模态数（RFFT 后是 grid_size/2+1）
        width: 特征通道数
        grid_size: 网格尺寸（设为 32）
        """
        super().__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.width = width
        self.grid_size = grid_size
        self.output_size = grid_size ** 3  # 32×32×32 = 32768

        # 1. 晶格参数编码器 - 单通道输出
        self.lattice_encoder = LatticeEncoder(grid_size=grid_size)

        # 2. 元素特征编码器 - 单通道输出
        self.element_encoder = ElementEncoder(grid_size=grid_size)

        # 3. 双通道融合模块
        self.feature_fusion = DualChannelFusion(grid_size=grid_size)

        # 4. 输入提升层 - 输入为融合后的单通道特征
        self.pad1 = ManualCircularPad3d(1)
        self.conv1 = nn.Conv3d(1, width // 2, kernel_size=3)          # 1 -> width//2
        self.pad2 = ManualCircularPad3d(1)
        self.conv2 = nn.Conv3d(width // 2, width, kernel_size=3)      # width//2 -> width

        # 5. 谱卷积块（3 层）
        self.spectral_convs = nn.ModuleList([
            SpectralConv3d(width, width, modes1, modes2, modes3)
            for _ in range(3)
        ])

        # 6. 点态卷积
        self.pointwise_pads = nn.ModuleList([ManualCircularPad3d(1) for _ in range(3)])
        self.pointwise_convs = nn.ModuleList([
            nn.Conv3d(width, width, kernel_size=3) for _ in range(3)
        ])

        # 7. 输出层
        self.out_conv = nn.Conv3d(width, 1, kernel_size=1)

        # 8. Softmax 归一化
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, lattice_params, element_vectors):
        """
        Args:
            lattice_params: [batch_size, 6, 30] 晶格参数傅里叶特征
            element_vectors: [batch_size, 118] 元素特征向量
        Returns:
            output: 电子密度场 [batch_size, 32, 32, 32]
        """
        batch_size = lattice_params.size(0)

        # 1. 编码晶格参数 -> 单通道 32³
        lattice_features = self.lattice_encoder(lattice_params)      # [B, 1, 32, 32, 32]

        # 2. 编码元素特征 -> 单通道 32³
        element_features = self.element_encoder(element_vectors)     # [B, 1, 32, 32, 32]

        # 3. 双通道融合 -> 单通道 32³
        fused_features = self.feature_fusion(lattice_features, element_features)  # [B, 1, 32, 32, 32]

        # 4. 输入提升
        x = self.pad1(fused_features)
        x = F.gelu(self.conv1(x))
        x = self.pad2(x)
        x = F.gelu(self.conv2(x))                                    # [B, width, 32, 32, 32]

        # 5. FNO 核心处理
        for spectral_conv, pad, conv in zip(self.spectral_convs, self.pointwise_pads, self.pointwise_convs):
            res = x
            x_pad = pad(x)
            x = F.gelu(spectral_conv(x) + conv(x_pad))
            x = x + res

        # 6. 输出
        x = self.out_conv(x)                                         # [B, 1, 32, 32, 32]
        output = x.squeeze(1)                                        # [B, 32, 32, 32]

        # 7. Softmax 归一化
        output_flat = output.view(batch_size, -1)
        output_normalized = self.softmax(output_flat)
        output_final = output_normalized.view(
            batch_size, self.grid_size, self.grid_size, self.grid_size
        )

        return output_final

    def count_parameters(self):
        """计算模型总参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_parameter_breakdown(self):
        """获取各模块参数量明细"""
        breakdown = {}

        # 1. 编码器部分
        breakdown['lattice_encoder'] = sum(
            p.numel() for p in self.lattice_encoder.parameters() if p.requires_grad
        )
        breakdown['element_encoder'] = sum(
            p.numel() for p in self.element_encoder.parameters() if p.requires_grad
        )

        # 2. 融合模块
        breakdown['feature_fusion'] = sum(
            p.numel() for p in self.feature_fusion.parameters() if p.requires_grad
        )

        # 3. FNO 部分
        fno_params = 0
        fno_params += sum(p.numel() for p in self.conv1.parameters() if p.requires_grad)
        fno_params += sum(p.numel() for p in self.conv2.parameters() if p.requires_grad)
        for module in self.spectral_convs:
            fno_params += sum(p.numel() for p in module.parameters() if p.requires_grad)
        for module in self.pointwise_convs:
            fno_params += sum(p.numel() for p in module.parameters() if p.requires_grad)
        fno_params += sum(p.numel() for p in self.out_conv.parameters() if p.requires_grad)
        breakdown['fno_core'] = fno_params

        return breakdown


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 测试 32×32×32 模型
    grid_size = 32
    model = FNO3d(
        modes1=16,   # 32/2 = 16
        modes2=16,   # 32/2 = 16
        modes3=16,   # 32/2 + 1 = 17，但通常取小一点的值
        width=16,    # 增加宽度以保持表达能力
        grid_size=grid_size
    ).to(device)

    # 测试输入
    batch_size = 2
    lattice_input = torch.randn(batch_size, 6, 30).to(device)
    element_input = torch.randn(batch_size, 118).to(device)
    element_input = F.softmax(element_input, dim=-1)  # 归一化

    print("测试 32×32×32 模型前向传播...")
    output = model(lattice_input, element_input)

    # 计算参数量
    total_params = model.count_parameters()
    breakdown = model.get_parameter_breakdown()

    print(f"\n模型总参数量: {total_params:,}")
    print(f"晶格编码器:   {breakdown['lattice_encoder']:,} ({breakdown['lattice_encoder']/total_params*100:.1f}%)")
    print(f"元素编码器:   {breakdown['element_encoder']:,} ({breakdown['element_encoder']/total_params*100:.1f}%)")
    print(f"特征融合模块: {breakdown['feature_fusion']:,} ({breakdown['feature_fusion']/total_params*100:.1f}%)")
    print(f"FNO核心部分:  {breakdown['fno_core']:,} ({breakdown['fno_core']/total_params*100:.1f}%)")

    print(f"\n输入输出形状验证:")
    print(f"晶格输入: {lattice_input.shape}")
    print(f"元素输入: {element_input.shape}")
    print(f"输出形状: {output.shape}")

    # 验证输出
    output_sum = output.sum(dim=(1, 2, 3))
    print(f"\n输出归一化验证:")
    print(f"输出和: {output_sum.tolist()}")
    print(f"是否概率分布: {torch.allclose(output_sum, torch.ones(batch_size).to(device), atol=1e-5)}")
    print(f"是否非负: {torch.all(output >= 0)}")

    # 中间特征形状验证
    print(f"\n中间特征形状验证:")
    with torch.no_grad():
        lattice_features = model.lattice_encoder(lattice_input)
        element_features = model.element_encoder(element_input)
        fused_features = model.feature_fusion(lattice_features, element_features)

        print(f"晶格特征: {lattice_features.shape} (应为 [B, 1, 32, 32, 32])")
        print(f"元素特征: {element_features.shape} (应为 [B, 1, 32, 32, 32])")
        print(f"融合特征: {fused_features.shape} (应为 [B, 1, 32, 32, 32])")