"""
文本分词器
=========
将自然语言文本转换为 token id 序列。
使用 BPE / SentencePiece / Tiktoken 等子词分词算法。
包含特殊 token（<|image|>, <|audio|>, <|video|> 等模态占位符）的注册。
"""

# TODO: 加载/构建词表（vocab_size, special_tokens_map）
# TODO: encode() — 文本 → token_ids
# TODO: decode() — token_ids → 文本
# TODO: 多模态占位 token 注入（<|vision_start|>, <|vision_end|> 等）
# TODO: chat_template 应用（支持多轮对话格式化）
