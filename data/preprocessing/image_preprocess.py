"""
图像数据预处理管线
==================
将原始图像标准化为模型可消费的统一格式。
处理流程：加载 → 色域转换 → 尺寸调整 → 归一化 → 数据增强。

关键设计决策：
  - 统一分辨率策略：直接 resize（简单）vs 保持宽高比 + padding（信息保留更好）
  - 动态分辨率（如 LLaVA-NeXT 的 anyres）：将高分辨率图切为多块分别编码
  - 数据增强：随机裁剪、颜色抖动、水平翻转（训练时）
"""

# TODO: ImagePreprocessor 类
#       - __init__(resolution, mean, std, do_augment)
#       - load() — 从文件路径或 URL 加载 PIL Image
#       - resize() — 统一到 target_size，可选保持宽高比
#       - normalize() — (0,255) uint8 → (0,1) float → (mean, std) 归一化
#       - augment() — 随机裁剪、颜色抖动、RandAugment 等
#       - __call__() — 完整的预处理流水线
# TODO: 动态分辨率切分（anyres）
#       - 高分辨率图 → 切分为多个 336×336 子图
#       - 每个子图独立编码 → 特征拼接
# TODO: 批处理 collate — 统一不同数量子图的 batch
