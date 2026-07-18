"""
多模态多任务损失函数
====================
为不同模态的输出计算合适的损失，支持多任务联合训练。

核心损失：
  1. Text CrossEntropy         — 标准语言建模 loss（next-token prediction）
  2. Image Token CrossEntropy  — 图像离散 token 的 next-token CE loss
  3. Audio Token CrossEntropy  — 音频离散 token 的 next-token CE loss
  4. Contrastive Loss (可选)   — 图文/音文对比学习（ITC / ATC loss）

辅助损失：
  5. Tokenizer Commitment Loss — VQ-VAE 码本承诺 loss（训练 tokenizer 时）
  6. Discriminator Loss        — 对抗损失（训练 VQGAN 时）
  7. Perceptual Loss           — LPIPS 感知损失（图像重建质量）

训练阶段与损失组合：
  Stage 1 (tokenizer 预训练):
    L = L_recon + L_perceptual + L_adversarial + L_commitment

  Stage 2 (投影器对齐):
    L = L_text_ce  （冻结编码器 +LLM，只训 projector）

  Stage 3 (理解+生成联合微调):
    L = w1 * L_text_ce + w2 * L_image_ce + w3 * L_audio_ce
    权重 w_i 可按数据配比动态调整
"""

# TODO: MultimodalLoss 类
#       - __init__(config) — 加载各 loss 权重、ignore_index 等
#       - forward(logits, labels, modality_masks) → total_loss, loss_dict
#       - modality_masks: (B, seq_len, num_modalities) 标记每个位置的真实模态

# TODO: text_loss()
#       - nn.CrossEntropyLoss(ignore_index=PAD_ID)
#       - 可选：仅对"回答"部分计算 loss（mask 掉用户输入/多模态前缀）
#       - labels 中仅文本 token 区域有效，其余为 ignore_index

# TODO: image_token_loss()
#       - nn.CrossEntropyLoss 在图像 token 区域
#       - labels 来自 vision_tokenizer 编码的离散 token id
#       - 仅对 <|image_start|> 之后的图像 token 计算
#       - 需要考虑图像 token 的因果顺序（如光栅扫描顺序）

# TODO: audio_token_loss()
#       - 同 image_token_loss，应用于音频离散 token 区域
#       - 多码本时：逐码本预测或 flattened

# TODO: contrastive_loss (可选)
#       - 图文对比（类似 CLIP）：配对样本的 embedding 余弦相似度最大化
#       - 音文对比：同逻辑
#       - 通常在 projector 输出层做 L2 归一化 + InfoNCE loss

# TODO: 损失平衡策略
#       - 固定权重：w_text=1.0, w_image=0.5, w_audio=0.3
#       - 动态权重（Uncertainty Weighting / GradNorm）
#       - 数据比例自动加权

# TODO: 评估指标计算（不参与反向传播）
#       - perplexity (分模态计算)
#       - top-1/top-5 accuracy (分模态计算)
