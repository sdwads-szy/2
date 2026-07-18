"""
视觉离散化 tokenizer（VQ-VAE / VQGAN / FSQ）
=============================================
将连续图像压缩为离散 token 序列，使图像能作为自回归建模目标。
这是原生多模态基座模型的核心组件之一 —— 没有它，模型只能"理解"图像，
无法"生成"图像。

主流方案：
  VQGAN (Taming Transformers) — VQ-VAE + 判别器 + 感知损失，码本 1024~16384
  FSQ (Finite Scalar Quantization) — 无码本量化，简化训练，如 Chameleon 所用
  ViT-VQGAN — 更现代的 VQGAN 变体，使用 ViT backbone
  MAGVIT-v2 (VideoPoet) — 支持视频的 3D VQ-VAE，因果 3D 卷积

架构组成：
  Encoder: image (B,3,H,W) → latent (B,C,h,w)   降采样 8×~16×
  Quantizer: latent → codebook_lookup → quantized + token_ids
  Decoder: quantized → reconstructed image (B,3,H,W)   上采样回原分辨率
"""

# TODO: Encoder（卷积下采样 + 残差块/注意力块）
#       - 多级 stride conv 或 patch embedding
#       - 可选：引入 Transformer block 提升表达能力
# TODO: Quantizer 量化层
#       - VectorQuantizer：codebook (K, D)，最近邻查找 + straight-through gradient
#       - FSQ (Finite Scalar Quantization)：直接量化到离散网格，无需维护码本
#       - 支持多码本量化（如 RQ-VAE，多个 residual codebook）
# TODO: Decoder（卷积上采样 + 残差块/注意力块）
#       - 对称于 Encoder
#       - 可选：引入 StyleGAN-style 的调制或超分辨率后处理
# TODO: 判别器（如 PatchGAN）用于对抗训练
# TODO: 感知损失（LPIPS / VGG feature loss）
# TODO: 辅助 loss：码本 commitment loss、entropy loss、codebook diversity loss
# TODO: encode() — (B, 3, H, W) → (B, h*w, num_codebooks) 返回离散 token 索引
# TODO: decode() — (B, h*w, num_codebooks) → (B, 3, H, W) 重建图像
# TODO: get_codebook_embeddings() — 返回码本嵌入表 (K, D) 供 LLM embedding 使用
# TODO: 训练/冻结/微调接口（通常 tokenizer 先单独训练，再冻结接入 LLM）
