"""
顶层模型 — 组装编码器+投影器+主干+输出头
==========================================
MultimodalLLM 是最终模型类，负责：
  1. 根据输入模态分发到对应编码器（vision/video/audio）
  2. 将编码特征通过投影器映射到文本空间
  3. 组织多模态 token 序列（文本 + 图像 + 音频 + 视频 交错排列）
  4. 传入 Transformer 主干做自回归建模
  5. 通过 UnifiedOutputHead 输出统一词汇表的概率分布（支持 any→any）

架构全景图（any → any 原生多模态基座模型）：

  输入（any）                       输出（any）
  ┌──────────┐                     ┌──────────────────┐
  │ Text     │──► tokenizer ──┐    │ UnifiedOutputHead│
  ├──────────┤                │    │  ┌─ text_head ───┼──► text tokens
  │ Image    │──► ViT ──┐     │    │  ├─ image_head ──┼──► image tokens
  ├──────────┤          │     │    │  └─ audio_head ──┼──► audio tokens
  │ Video    │──► ViT  ─┤     │    └──────────────────┘
  ├──────────┤          ├─► Projectors ──┐          ▲
  │ Audio    │──► Whisper┘               │          │
  └──────────┘                            ▼          │
                                MultimodalEmbedding   │
                                       │             │
                                       ▼             │
                              ┌─────────────────┐    │
                              │ Transformer     │────┘
                              │ (decoder-only)  │
                              │ + RoPE + GQA    │
                              │ + SwiGLU FFN    │
                              └─────────────────┘
"""

# TODO: 编码器注册与加载
#       - vision_encoder: ViT (vision_encoder.py)
#       - video_encoder: SpatioTemporalViT (video_encoder.py)
#       - audio_encoder: WhisperEncoder (audio_encoder.py)
#       - 各编码器可独立配置 freeze/unfreeze
# TODO: 离散 Tokenizer 注册（用于生成阶段）
#       - vision_tokenizer: VQGAN/FSQ (vision_tokenizer.py)
#       - audio_tokenizer: EnCodec (audio_tokenizer.py)
#       - 仅在生成图像/音频时需要；理解任务中仅需连续编码器

# TODO: 投影器注册与加载
#       - vision_projector: MLP/Q-Former (vision_projector.py)
#       - video_projector: MLP (video_projector.py)
#       - audio_projector: MLP (audio_projector.py)

# TODO: 多模态 Embedding 层（multimodal_embedding.py）
#       - 统一或分体的 token → embedding 查找表
#       - 将文本 token id、图像离散 token id、音频离散 token id 映射到统一 hidden_dim

# TODO: Transformer 主干（transformer.py）
#       - Decoder-only，含 causal mask
#       - 接受多模态 embedding 序列，输出 hidden states

# TODO: 多模态输出头（output_heads.py）
#       - UnifiedOutputHead: hidden → 统一词汇表 logits
#       - 分区管理 text/image/audio token 空间
#       - 生成时按当前模态区间做 masked softmax

# TODO: 损失函数（multimodal_loss.py）
#       - 整合 text CE / image token CE / audio token CE
#       - 可选 contrastive loss

# TODO: 多模态输入处理 pipeline：
#       - detect_modality() — 识别输入中的模态占位 token
#           例如 "<|vision_start|>" → 后续为图像 token
#       - encode_modalities() — 并行编码各模态原始输入
#           images → vision_encoder → vision_projector
#           videos → video_encoder → video_projector
#           audios → audio_encoder → audio_projector
#       - build_input_embeds() — 组装交错的 multimodal embedding 序列
#           在文本 token embedding 中插入投影后的模态特征
#       - build_labels() — 构建训练标签
#           文本区域 → 文本 token id（计算 CE）
#           图像/音频区域 → vision_tokenizer / audio_tokenizer 编码的离散 token id
#           图像/音频 prefix 区域 → ignore_index（不计算 loss）

# TODO: forward() — 训练前向
#       - 输入：dict{
#           input_ids: (B, seq_len),          # 文本 token + 模态占位符
#           images: (B, 3, H, W) 或 None,    # 原始图像（可选）
#           videos: (B, T, 3, H, W) 或 None, # 原始视频（可选）
#           audios: (B, T_raw) 或 None,      # 原始音频（可选）
#           image_labels: (B, ...) 或 None,  # 图像离散 token 标注
#           audio_labels: (B, ...) 或 None,  # 音频离散 token 标注
#           labels: (B, seq_len),             # 统一 labels（含 text+image+audio token）
#           attention_mask: (B, seq_len),
#         }
#       - 输出：dict{
#           loss: scalar,
#           loss_dict: {text_loss, image_loss, audio_loss, ...},
#           logits: (B, seq_len, total_vocab_size),
#         }

# TODO: generate() — 多模态条件生成（any → any）
#       - 输入：文本提示 + 可选的多模态上下文（图像/视频/音频）
#       - 自回归生成：
#           1. prefill：编码所有输入，得到 kv_cache
#           2. decode：逐 token 采样
#           3. 当生成 <|image_start|> 时切换到图像 token 生成模式
#              图像 token 数量由 vision_tokenizer latent grid 决定
#           4. <|image_end|> 后切换回文本模式
#           5. 同理支持音频生成
#       - 输出：文本 + （可选）生成的图像/音频 token → 解码为像素/波形

# TODO: 各模态参数冻结/解冻策略
#       - freeze_vision_encoder: bool
#       - freeze_audio_encoder: bool
#       - freeze_llm: bool
#       - freeze_tokenizers: bool
#       - 各 stage 训练中自动调整

# TODO: 模型保存/加载
#       - save_pretrained() — 保存完整模型 + 配置
#       - load_pretrained() — 加载（支持分模块加载预训练权重）
#       - get_checkpoint_metadata() — 返回模块级别的参数统计
