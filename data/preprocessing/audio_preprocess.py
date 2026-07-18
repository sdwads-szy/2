"""
音频数据预处理管线
==================
将原始音频转化为模型可消费的标准化特征。

处理流程：
  audio file → 重采样 → 声道合并 → VAD 分段 → 梅尔谱提取 / 原始波形 → 归一化

两种输入模式（按 encoder 类型选择）：
  1. 梅尔频谱模式（Whisper-style encoder）：
     waveform → STFT → mel filter bank → log-mel → normalize
  2. 原始波形模式（EnCodec-style discrete tokenizer）：
     waveform → resample → normalize → 直接输入卷积 encoder
"""

# TODO: AudioPreprocessor 类
#       - __init__(sample_rate, n_mels, hop_length, win_length, duration)
#       - load() — 使用 torchaudio/soundfile/librosa 加载音频
#       - resample() — 统一到 target_sample_rate（如 16kHz）
#       - to_mono() — 多声道 → 单声道合并
#       - mel_spectrogram() — 波形 → log-mel spectrogram (n_mels, T)
#       - normalize() — 均值方差归一化或全局值域缩放
#       - vad_segment() — 语音活动检测（VAD），去除静音段
#       - __call__() → (B, n_mels, T_mel) 或 (B, T_raw)
# TODO: 语音活动检测（VAD）
#       - 基于能量的简单 VAD
#       - 或 Silero VAD 等预训练模型
# TODO: 数据增强（仅训练时）
#       - SpecAugment：时间/频率维度随机掩码
#       - 音量扰动、混响模拟、背景噪声混合
#       - 语速扰动（时间拉伸）
# TODO: 分段策略（长音频 → 固定 duration 的片段）
#       - 滑窗分段（overlap 可选）
#       - 或保留完整长度的 continuous 模式
