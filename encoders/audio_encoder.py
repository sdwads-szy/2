"""
音频连续特征编码器（如 Whisper encoder）
========================================
将音频波形编码为连续特征序列（梅尔谱 → Convolution + Transformer）。
输出形状：(B, T', hidden_dim)，作为多模态 LLM 的音频侧输入。
区别于 audio_tokenizer：此模块输出连续特征，后者输出离散 token。
"""

# TODO: 梅尔频谱提取（sample_rate → log-mel spectrogram）
# TODO: 卷积下采样层（stride conv，压缩时域长度）
# TODO: TransformerEncoder 堆叠
# TODO: forward() — (B, T_raw) → (B, T', encoder_dim)
# TODO: 多语言/多任务微调适配
