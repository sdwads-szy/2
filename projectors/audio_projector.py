"""
音频特征 → 文本空间
===================
将 Audio Encoder 输出的连续音频特征投影到 LLM 的文本嵌入空间。
常用方案：MLP 或单层 Linear 投影。
"""

# TODO: 投影结构选择（MLP / 单 Linear）
# TODO: 可选：时域下采样以压缩 token 长度
# TODO: forward() — (B, T_audio, audio_dim) → (B, T_output, llm_hidden_dim)
