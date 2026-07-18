"""
全局配置 — 含各模态参数
=======================
定义模型架构、训练超参、各模态特定配置（图像分辨率、音频采样率等）。
所有子模块从此处读取配置，避免硬编码。
"""

# ============================================================================
# 模型基础配置
# ============================================================================
# TODO: hidden_dim — Transformer 隐藏维度（如 4096）
# TODO: num_layers — Decoder 层数（如 32）
# TODO: num_attention_heads — Q 头数（如 32）
# TODO: num_kv_heads — KV 头数，GQA 需 ≤ num_attention_heads（如 8）
# TODO: intermediate_size — FFN 中间维度（通常 4× hidden_dim）
# TODO: max_seq_len — 最大序列长度（含所有模态 token）
# TODO: vocab_size — 文本词表大小
# TODO: rope_theta — RoPE 基频
# TODO: norm_eps — RMSNorm epsilon
# TODO: tie_word_embeddings — 是否绑定文本 embedding 与 lm_head
# TODO: use_flash_attention — 是否启用 Flash Attention 2

# ============================================================================
# 多模态词汇布局（unified token space）
# ============================================================================
# 所有模态的 token 排布在一个统一的词汇表 ID 空间中：
#   [0, text_vocab_size)                → 文本 token（BPE/SentencePiece）
#   [text_vocab_size, special_end)     → 特殊 token（<|bos|>, <|eos|>, <|image|> 等）
#   [special_end, image_vocab_end)     → 图像离散 token（vision_tokenizer 码本）
#   [image_vocab_end, audio_vocab_end) → 音频离散 token（audio_tokenizer 码本）
# TODO: text_vocab_size — 文本词表大小（如 128000）
# TODO: special_start, special_end — 特殊 token 区间
# TODO: image_token_start, image_token_end — 图像 token 区间
# TODO: audio_token_start, audio_token_end — 音频 token 区间

# ============================================================================
# 视觉模态配置 — Vision Encoder（ViT）
# ============================================================================
# TODO: image_size — 输入图像尺寸（如 336 或 224）
# TODO: patch_size — Patch 大小（如 14）
# TODO: vision_hidden_dim — ViT 隐藏维度（如 1024）
# TODO: vision_num_layers — ViT 层数（如 24）
# TODO: vision_num_heads — ViT 注意力头数（如 16）
# TODO: vision_output_dim — ViT 输出维度（可能 ≠ hidden_dim, 投影后对齐）
# TODO: vision_intermediate_size — ViT FFN 中间维度
# TODO: anyres_max_tiles — 动态分辨率最大子图数（如 4 = 2×2）

# ============================================================================
# 视觉离散 Tokenizer 配置（VQ-VAE / VQGAN）
# ============================================================================
# TODO: vq_downsample_ratio — 降采样倍率（如 8 = 256→32 或 16 = 256→16）
# TODO: vq_latent_dim — 潜在空间通道数（如 256）
# TODO: vq_codebook_size — 码本大小（如 16384）
# TODO: vq_codebook_dim — 码本向量维度（如 8，低维+多码本通常更好）
# TODO: vq_num_codebooks — 码本数量（RQ-VAE 残差码本，如 1~4）
# TODO: vq_commitment_cost — 码本承诺 loss 系数
# TODO: vq_use_fsq — 是否使用 FSQ 而非 VQ（简化训练）
# TODO: vq_discriminator_weight — 判别器 loss 权重
# TODO: vq_perceptual_weight — 感知 loss 权重（LPIPS）

# ============================================================================
# 视频模态配置 — Video Encoder
# ============================================================================
# TODO: num_frames — 采样帧数（如 8 或 16）
# TODO: frame_sample_strategy — "uniform" / "keyframe" / "sliding_window"
# TODO: temporal_pooling — 时间维度压缩方式（"mean" / "attention" / "conv"）

# ============================================================================
# 音频连续编码器配置（Whisper-style）
# ============================================================================
# TODO: audio_sample_rate — 输入采样率（如 16000）
# TODO: audio_n_mels — 梅尔滤波器组数（如 80 或 128）
# TODO: audio_hop_length — 梅尔谱帧移（如 160 = 10ms@16kHz）
# TODO: audio_hidden_dim — Audio Encoder 隐藏维度（如 1024）
# TODO: audio_num_layers — Audio Encoder 层数（如 24）
# TODO: audio_num_heads — Audio Encoder 注意力头数

# ============================================================================
# 音频离散 Tokenizer 配置（EnCodec-style）
# ============================================================================
# TODO: audio_codec_sample_rate — 音频离散化目标采样率（如 24000）
# TODO: audio_codec_bandwidth — 压缩带宽（如 1.5, 3.0, 6.0, 12.0 kbps）
# TODO: audio_codec_num_codebooks — 残差码本数（如 8）
# TODO: audio_codec_codebook_size — 每个码本的大小（如 1024）
# TODO: audio_codec_frame_rate — 音频帧率（如 75Hz，即每秒 75 个离散 token）

# ============================================================================
# 投影器配置
# ============================================================================
# TODO: projector_type — "mlp" / "linear" / "q_former" / "c_abstractor"
# TODO: projector_hidden_dim — 投影器中间维度（MLP 时）
# TODO: projector_depth — 投影器层数（MLP 时通常 2）
# TODO: projector_output_token_num — 输出 token 数（可设置以压缩特征）

# ============================================================================
# RoPE 位置编码 — 多模态扩展
# ============================================================================
# TODO: use_2d_rope — 图像 token 是否使用 2D RoPE
# TODO: use_3d_rope — 视频 token 是否使用 3D RoPE
# TODO: rope_interleave_mode — Q/K 中实虚部交错或前半后半

# ============================================================================
# 损失权重（多任务联合训练）
# ============================================================================
# TODO: loss_weight_text — 文本 loss 权重（通常 1.0）
# TODO: loss_weight_image — 图像 token loss 权重（如 0.5）
# TODO: loss_weight_audio — 音频 token loss 权重（如 0.3）
# TODO: loss_weight_contrastive — 对比 loss 权重（如 0.1，选配）
# TODO: loss_ignore_index — Padding token 的 ignore index

# ============================================================================
# 多阶段训练配置
# ============================================================================
# 原生多模态基座模型的典型训练管线：
#
#   Stage 1: Tokenizer 预训练
#     - 单独训练 vision_tokenizer (VQ-VAE/VQGAN) 和 audio_tokenizer (EnCodec)
#     - 这是最为前置的步骤，不依赖 LLM
#     - 训练目标：图像重建质量（L_recon + L_perceptual + L_adversarial）
#
#   Stage 2: 投影器对齐预训练
#     - 冻结 vision/audio encoder + LLM + tokenizer
#     - 仅训练 projectors
#     - 训练目标：text cross-entropy（图文描述、语音转录等配对数据）
#     - 目的：让各模态特征能无损映射到文本 embedding 空间
#
#   Stage 3: 多模态理解联合微调
#     - 解冻 LLM + projectors（可选冻结 light encoder）
#     - 训练目标：text cross-entropy
#     - 数据：图文问答、视频问答、语音问答等理解类任务
#
#   Stage 4: 多模态生成联合微调（any → any）
#     - 全部解冻或仅解冻 output_heads
#     - 训练目标：多模态 token CE（text + image + audio）
#     - 数据：需要图像/音频离散 token 标注（由 Stage 1 的 tokenizer 编码）
#     - 目的：模型能自回归生成文本/图像/音频
#
#   Stage 5 (可选): RLHF / DPO 对齐
#     - 使用人类偏好数据进一步对齐
#
# TODO: training_stages — 指定训练哪些 stage（如 [2, 3, 4]）
# TODO: stage_N_unfreeze_modules — 每个 stage 解冻的模块列表
# TODO: stage_N_learning_rate — 每个 stage 的学习率（Stage 2 可稍大）
# TODO: stage_N_epochs / stage_N_steps — 每个 stage 的训练量

# ============================================================================
# 训练超参（全局）
# ============================================================================
# TODO: batch_size — 单卡 batch size（如 4，大模型需梯度累积）
# TODO: gradient_accumulation_steps — 梯度累积步数
# TODO: learning_rate — 基础学习率（如 2e-5）
# TODO: weight_decay — 权重衰减（如 0.1）
# TODO: warmup_ratio — warmup 比例（如 0.03）
# TODO: lr_scheduler_type — "cosine" / "linear" / "constant_with_warmup"
# TODO: max_training_steps — 总训练步数（或 epochs）
# TODO: dtype — "bf16" / "fp16" / "fp32"
# TODO: gradient_clip_val — 梯度裁剪阈值（如 1.0）
# TODO: eval_steps — 每 N 步验证一次
# TODO: save_steps — 每 N 步保存 checkpoint

# ============================================================================
# 数据配置
# ============================================================================
# TODO: text_corpus_path — 纯文本语料路径
# TODO: image_text_data_path — 图文配对数据路径（jsonl，含 image+conversations）
# TODO: video_text_data_path — 视频文本数据路径
# TODO: audio_text_data_path — 音频文本数据路径
# TODO: interleaved_data_path — 多模态交错数据路径（如多图+文本交替）
# TODO: data_mixing_ratio — 各模态数据混合比例（dict: text→0.5, image→0.3, ...）
# TODO: max_text_length — 文本最大 token 数
# TODO: preprocessing_num_workers — 数据预处理并行数

# ============================================================================
# 推理生成配置
# ============================================================================
# TODO: temperature — 生成温度
# TODO: top_k — top-k 采样
# TODO: top_p — nucleus 采样
# TODO: repetition_penalty — 重复惩罚
# TODO: max_new_tokens — 最大生成 token 数
# TODO: do_sample — 是否采样（False 则为贪婪解码）
# TODO: num_beams — beam search 宽度（1 为贪婪）
# TODO: image_generation_temperature — 图像 token 生成温度（通常更低以确保质量）
# TODO: audio_generation_temperature — 音频 token 生成温度

# ============================================================================
# 日志与监控
# ============================================================================
# TODO: use_wandb — 是否使用 Weights & Biases
# TODO: wandb_project — WandB 项目名
# TODO: wandb_run_name — WandB 运行名
# TODO: log_interval — 日志输出间隔（步）
# TODO: tensorboard_dir — TensorBoard 日志目录

# ============================================================================
# 分布式训练
# ============================================================================
# TODO: distributed_backend — "ddp" / "fsdp" / "deepspeed"
# TODO: fsdp_sharding_strategy — "FULL_SHARD" / "HYBRID_SHARD" / "SHARD_GRAD_OP"
# TODO: deepspeed_config_path — DeepSpeed ZeRO 配置文件路径
# TODO: local_rank — 单机内 GPU 编号（自动获取）
