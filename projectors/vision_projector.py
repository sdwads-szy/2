"""
图像特征 → 文本空间
===================
将 Vision Encoder 输出的图像特征投影到 LLM 的文本嵌入空间。
常用方案：MLP（如 LLaVA 的 2 层 Linear+GeLU）或 Q-Former（如 BLIP-2）。
"""

# TODO: 投影结构选择（MLP / Q-Former / Cross-Attention / 单 Linear）
# TODO: MLP 投影 — Linear → GELU → Linear
# TODO: 可选：添加可学习 query tokens 做特征压缩/选择
# TODO: forward() — (B, num_patches, vision_dim) → (B, num_tokens, llm_hidden_dim)
