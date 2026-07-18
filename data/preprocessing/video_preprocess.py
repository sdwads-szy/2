"""
视频数据预处理管线
==================
将原始视频转化为固定帧数的标准化图像序列。
视频预处理的核心挑战：如何在有限帧数内最大程度保留时序信息。

处理流程：
  video file → 帧采样（关键帧/均匀/场景检测）→ 逐帧图像预处理 → 视频张量
"""

# TODO: VideoPreprocessor 类
#       - __init__(num_frames, resolution, mean, std, sample_strategy)
#       - load() — 使用 decord/opencv/pyav 加载视频文件
#       - sample_frames() — 帧采样策略：
#             uniform: 均匀采样 num_frames 帧
#             keyframe: 基于场景检测的关键帧采样
#             sliding_window: 滑窗采样，用于长视频
#       - process_frames() — 逐帧调用 image_preprocess
#       - __call__() → (B, T, C, H, W) 或 (B, T, num_patches, dim)
# TODO: 时间维度数据增强
#       - 随机帧速扰动（±10% fps）
#       - 随机起始点偏移
#       - 时间裁剪（truncate 或 loop 到固定 T）
# TODO: 音频流同步提取（可选，用于音视频联合建模）
