"""
视频特征 → 文本空间
===================
将 Video Encoder 输出的视频特征投影到 LLM 的文本嵌入空间。
通常与 vision_projector 共享结构，额外处理时间维度的融合/压缩。
"""

# TODO: 投影结构选择（通常与 vision_projector 共用参数或对称设计）
# TODO: 时间维度池化/压缩策略（减少 token 数量，降低计算开销）
# TODO: forward() — (B, num_video_tokens, video_dim) → (B, num_output_tokens, llm_hidden_dim)
