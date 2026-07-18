"""
多模态数据集 — 图文、视频、音频交错
====================================
PyTorch Dataset 子类，支持加载多种模态混合的训练样本：
  - Image-Text（图像描述、VQA、OCR）
  - Video-Text（视频问答、时序定位）
  - Audio-Text（语音识别、音频描述）
  - Interleaved（多图+文本交错、视频帧+音频跨模态）
"""

# TODO: 数据集格式定义（json/jsonl，每样本含 modalities 字段）
# TODO: 图像加载与预处理（resize, normalize, 数据增强）
# TODO: 视频加载与帧采样（均匀采样, resize, normalize）
# TODO: 音频加载与预处理（重采样, 梅尔谱/原始波形）
# TODO: 文本 tokenize 与多模态占位符替换
# TODO: __getitem__() — 返回 dict{modality: tensor, ...}
# TODO: 多任务数据混合采样策略（图文:视频:音频 比例控制）
