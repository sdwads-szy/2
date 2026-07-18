"""
多模态输出头
============
将 Transformer 输出的 hidden states 投影到各模态的词汇分布。

对于原生多模态基座模型（any → any），输出不仅仅是文本 token 概率，
还需要支持图像、音频等模态的离散 token 生成。

三个核心组件：
  1. TextHead (lm_head)        — hidden → text_vocab_size   (已有，整合至此)
  2. ImageHead                 — hidden → image_vocab_size   图像离散 token
  3. AudioHead                 — hidden → audio_vocab_size   音频离散 token
  4. ModalityRouter (可选)     — hidden → num_modalities    先选模态再生成 token

路由方式：
  a) 统一词汇表：所有模态 token 共享一个大的线性头 (hidden → K_total)
     文本 token 0~V_text，图像 token V_text~V_text+V_img ...
     简单直接，Chameleon/Emu3 方案。
  b) 分体头 + 模态路由：每个模态独立输出头，先预测模态再预测 token
     更模块化，但需要额外的模态分类器。
"""

# TODO: UnifiedOutputHead 类（推荐方案）
#       - nn.Linear(hidden_dim, total_vocab_size)
#       其中 total_vocab_size = text_vocab + image_vocab + audio_vocab + special_tokens
#       - 分区 softmax：按 token 所在模态区间做独立 softmax（避免跨模态概率竞争）
#       - forward(hidden_states) → logits (B, seq_len, total_vocab_size)
#       - 可选：logits 掩码——在特定位置限制只能输出特定模态的 token

# TODO: DisjointOutputHeads 类（备选方案）
#       - text_head: nn.Linear(hidden_dim, text_vocab_size)
#       - image_head: nn.Linear(hidden_dim, image_vocab_size)
#       - audio_head: nn.Linear(hidden_dim, audio_vocab_size)
#       - modality_router: nn.Linear(hidden_dim, num_modalities)
#         或者通过特殊 token（如 <|image_start|>）隐式路由
#       - forward(hidden_states, target_modality) → logits

# TODO: 权重绑定考虑
#       - 文本 lm_head 与 text_embedding 是否 weight tying
#         （通常不绑，因为统一表包含多模态 token）
#       - 如果使用分体 embedding，各模态 head 也可与对应 embedding 共享

# TODO: 生成时的模态切换逻辑
#       - <|image_start|> → 切换到 ImageHead → 生成图像 token
#       - <|image_end|> → 切换回 TextHead → 继续生成文本
#       - 图像 token 数量需由 vision_tokenizer 的 latent grid 决定
