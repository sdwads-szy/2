"""
统一 Transformer 主干（Decoder-only）
=====================================
自回归 Transformer 解码器，是模型的核心计算引擎。
接受文本 embedding + 多模态投影特征的交错序列，逐 token 预测下一个 token。
"""

# TODO: Transformer 主体（layers.TokenEmbedding + N×DecoderLayer 堆叠）
# TODO: 多模态输入嵌入合并（文本 embedding 与视觉/音频投影特征的拼接/交错）
# TODO: 因果自注意力 + 跨模态注意力（可选，用于编码器-解码器变体）
# TODO: forward() — input_embeds (B, seq_len, dim) → hidden_states (B, seq_len, dim)
# TODO: KV 缓存支持（用于推理时增量生成）
# TODO: 梯度检查点（gradient checkpointing）支持（节省显存）
