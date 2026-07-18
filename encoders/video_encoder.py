"""
视频编码器（时空 ViT 或 图像编码+时间池化）
==========================================
方式一：3D PatchEmbed + 时空 Transformer，同时建模空间和时间。
方式二：逐帧过 Vision Encoder → 时间维度 Transformer/池化。
输出形状：(B, num_spatial_patches × num_temporal_patches, hidden_dim)。
"""

# TODO: 选择编码策略（时空联合 / 逐帧+时间聚合）
# TODO: 3D PatchEmbed — (B, T, C, H, W) → (B, T', num_patches, hidden_dim)
# TODO: 时间位置编码（可与空间位置编码分离或联合）
# TODO: forward() — 视频帧序列 → 统一视觉特征
# TODO: 帧采样策略（均匀采样、关键帧提取等）
