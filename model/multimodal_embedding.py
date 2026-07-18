"""
多模态统一 Embedding 层
========================
将所有模态的 token 映射到统一的 embedding 空间，使 Transformer 主干能
无缝处理文本+图像+音频+视频的交错序列。

核心设计（类比 Chameleon / Emu3）：
  单一 embedding 表，按模态划分区间：
    [0, text_vocab_size)           → 文本 token embedding
    [text_vocab_size, img_start)   → 特殊 token embedding（<|bos|>, <|image|> 等）
    [img_start, img_end)           → 图像离散 token embedding（对应 vision_tokenizer 码本）
    [audio_start, audio_end)       → 音频离散 token embedding（对应 audio_tokenizer 码本）

备选方案：
  分体 embedding：各模态独立 embedding 表，按 token 类型查表 → 各表维度不同
  时先统一投影到 hidden_dim。

优势：
  - 统一表：模型更简洁，模态间 token 容易混合
  - 分体表：各模态 embedding 维度独立，更灵活，如文本大维度、图像小维度
"""

# TODO: MultimodalEmbedding 类
#       - __init__(config) 加载各模态 vocab_size 与 embedding_dim
#       - 方案一：UnifiedEmbedding
#             nn.Embedding(total_vocab_size, hidden_dim)
#             文本区域可初始化为预训练 LLM 的 embedding
#             视觉区域可初始化为 VQ-VAE 码本 embedding
#       - 方案二：DisjointEmbedding
#             text_embedding: nn.Embedding(text_vocab_size, hidden_dim)
#             image_embedding: nn.Embedding(image_vocab_size, hidden_dim)
#             audio_embedding: nn.Embedding(audio_vocab_size, hidden_dim)
#             special_embedding: nn.Embedding(special_vocab_size, hidden_dim)
#       - forward(token_ids, modality_mask) → embeddings (B, seq_len, hidden_dim)
#       - 根据 modality_mask 路由到正确的 embedding 子表
# TODO: 模态区间定义（vocabulary layout）
#       TEXT_START, TEXT_END, SPECIAL_START, SPECIAL_END,
#       IMAGE_START, IMAGE_END, AUDIO_START, AUDIO_END
# TODO: Embedding 初始化策略
#       - 文本区域：从预训练 LLM 加载
#       - 图像区域：从 vision_tokenizer codebook 加载
#       - 音频区域：从 audio_tokenizer codebook 加载
#       - 新增区域：高斯随机初始化
# TODO: 可选：可学习的模态类型 embedding（ModalityTypeEmbedding）
#       加在 token embedding 之上，帮助模型区分不同模态的 token
