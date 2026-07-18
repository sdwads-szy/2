"""
RMSNorm, SwiGLU FFN, Attention (GQA) 等基础层
=============================================
提供 Transformer Decoder 所有基础算子：
  - RMSNorm：比 LayerNorm 更高效的归一化（无中心化）
  - SwiGLU FFN：门控前馈网络（SwiGLU 激活）
  - Grouped Query Attention (GQA)：支持 KV 头数 < Q 头数，减少 KV 缓存
  - 可选：Flash Attention 集成以加速训练/推理
"""

# TODO: RMSNorm 层（归一化 + 可学习缩放参数）
# TODO: SwiGLU FFN（gate_proj, up_proj, down_proj 三矩阵拆分）
# TODO: GQA Attention（q_proj, k_proj, v_proj, o_proj + 分组 KV 映射）
# TODO: 因果注意力掩码（causal mask）生成
# TODO: 可选 Flash Attention 后端切换
# TODO: TransformerDecoderLayer 组装（RMSNorm → Attn → RMSNorm → FFN, residual）
