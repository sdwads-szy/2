"""
图像编码器（ViT）
================
Vision Transformer：将图像分块（patch），通过多层 Transformer 编码为连续特征序列。
输出形状：(B, num_patches, hidden_dim)，作为多模态 LLM 的图像侧输入。
"""

# TODO: PatchEmbed — 图像 → patch 序列（conv2d 或 unfold）
# TODO: PositionalEncoding — 可学习/正弦位置编码
# TODO: TransformerEncoder 堆叠（num_layers, num_heads, mlp_ratio）
# TODO: forward() — (B, C, H, W) → (B, num_patches, output_dim)
# TODO: 支持多分辨率输入（动态 patch 数、2D-RoPE 等变体）
