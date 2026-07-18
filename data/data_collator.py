"""
批次整理与掩码生成
==================
将 batch 中不同长度的多模态样本 padding 对齐，并生成：
  - attention_mask：标记有效 token（含文本+各模态特征 token）
  - labels_mask：标记需要计算 loss 的 token（通常只对文本/答案部分）
  - modality_mask：标记每个 token 属于哪个模态
"""

# TODO: dynamic_padding — 按 batch 内最大长度填充，避免浪费
# TODO: attention_mask 生成（含多模态特征 token 的注意力区域）
# TODO: labels_mask 生成（仅对"待预测的文本回复"部分计算 loss，mask 掉图像/用户输入）
# TODO: modality_position_ids — 各模态的独立位置编码索引
# TODO: __call__() — List[Dict] → Dict[str, Tensor]（模型可直接消费的 batch）
