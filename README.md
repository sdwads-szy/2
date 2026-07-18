# Multimodal Base Model

原生多模态基座模型（any → any），支持文本、图像、视频、音频的联合理解与生成。

---

## 架构概览

```
                         输入 (any)
        ┌────────┬──────────┼──────────┬────────┐
        ▼        ▼          ▼          ▼        ▼
      文本     图像        视频       音频     离散token
        │        │          │          │          │
        ▼        ▼          ▼          ▼          ▼
   text_tok   ViT      时空ViT    Whisper   VQGAN/EnCodec
        │        │          │          │          │
        │        └────┬─────┘          └────┬─────┘
        │             │                    │
        ▼             ▼                    ▼
   text_emb      projectors           projectors
        │             │                    │
        └─────────┬───┴────────────────────┘
                  ▼
      ┌─────────────────────────┐
      │   MultimodalEmbedding   │  ← 统一 token → embedding 空间
      └─────────────────────────┘
                  │
                  ▼
      ┌─────────────────────────┐
      │    Transformer 主干     │  ← Decoder-only, RoPE, GQA, SwiGLU
      │    (N × DecoderLayer)   │
      └─────────────────────────┘
                  │
                  ▼
      ┌─────────────────────────┐
      │   UnifiedOutputHead     │
      │  ┌───────────────────┐  │
      │  │ text_head  ────────▶│ 文本 token
      │  │ image_head ────────▶│ 图像离散 token
      │  │ audio_head ────────▶│ 音频离散 token
      │  └───────────────────┘  │
      └─────────────────────────┘
                         输出 (any)
```

---

## 文件结构与作用说明

### 根目录

| 文件 | 作用 |
|------|------|
| `config.py` | **全局配置中心** — 定义所有超参：模型架构、各模态参数、词汇表布局、损失权重、5 阶段训练策略、数据路径、推理参数、分布式配置。所有模块从此读取，一处修改全局生效 |
| `train.py` | **训练主循环** — 5 阶段训练管线入口：① Tokenizer 预训练 ② 投影器对齐 ③ 多模态理解微调 ④ 多模态生成微调 ⑤ RLHF/DPO 对齐。含混合精度、梯度累积、DeepSpeed 支持 |
| `generate.py` | **多模态推理** — 给定任意模态输入，自回归生成文本/图像/音频。含 prefill（并行编码）+ decode（KV 缓存增量生成）+ 模态自动切换 |
| `README.md` | **本文件** — 项目总览与导航 |

---

### `tokenizers/` — 多模态离散化

将连续信号转换为离散 token，是「理解 + 生成」闭环的基础。

| 文件 | 作用 |
|------|------|
| `text_tokenizer.py` | **文本分词器** — BPE/SentencePiece，文本 ↔ token_id。管理特殊 token（`<\|image\|>` 等模态占位符）和 chat_template |
| `vision_tokenizer.py` | **视觉离散化（VQ-VAE/VQGAN/FSQ）** — 图像 → 离散 token 序列，以及离散 token → 重建图像。这是模型能「生成图像」的关键组件。包含 Encoder/Quantizer/Decoder + 对抗训练 + 感知损失 |
| `audio_tokenizer.py` | **音频离散化（EnCodec）** — 音频波形 → 多码本离散 token 序列，以及反向重建。75Hz 帧率，8 层残差码本 |

---

### `encoders/` — 模态连续特征编码

将原始信号编码为连续特征序列，用于「理解」通路。

| 文件 | 作用 |
|------|------|
| `vision_encoder.py` | **Vision Transformer (ViT)** — 图像分块 → 多层 Transformer → 空间特征序列。输出 `(B, num_patches, output_dim)` |
| `video_encoder.py` | **视频编码器** — 时空 ViT 或逐帧 ViT + 时间聚合。输出 `(B, num_tokens, output_dim)` |
| `audio_encoder.py` | **音频连续编码器（Whisper-style）** — 梅尔频谱 → 卷积下采样 → Transformer。输出 `(B, T', output_dim)`，用于语音识别等理解任务 |

---

### `projectors/` — 特征空间对齐

将各编码器的输出投影到文本 embedding 空间，使 LLM 能「读懂」其他模态。

| 文件 | 作用 |
|------|------|
| `vision_projector.py` | **图像 → 文本空间** — MLP (2 层 Linear+GELU) 或 Q-Former。如 LLaVA 式 `vision_dim → hidden_dim → llm_dim` |
| `video_projector.py` | **视频 → 文本空间** — 与 vision_projector 对称，额外处理时间维度压缩 |
| `audio_projector.py` | **音频 → 文本空间** — MLP 投影，可加时域下采样压缩 token 数 |

---

### `model/` — 骨干网络

模型的核心计算引擎。按 `bottom → top` 依赖关系排列：

| 文件 | 依赖 | 作用 |
|------|------|------|
| `rope.py` | 无 | **RoPE 位置编码** — 1D/2D/3D 旋转位置编码。文本用 1D，图像用 2D（行+列），视频用 3D（帧+行+列），音频用 1D |
| `layers.py` | `rope` | **基础层库** — RMSNorm、SwiGLU FFN、GQA Attention、Flash Attention 后端、DecoderLayer 组装。不包含任何模态逻辑 |
| `transformer.py` | `layers` | **Transformer 主干** — N×DecoderLayer 堆叠，接受 multimodal embedding，输出 hidden states。含 causal mask + gradient checkpointing |
| `multimodal_embedding.py` | 无 | **多模态统一 Embedding** — 一张大表或分体表，将 text/image/audio token id 映射到统一 hidden_dim。支持从预训练权重初始化 |
| `output_heads.py` | 无 | **多模态输出头** — UnifiedOutputHead 将 hidden states 映射到统一词汇分布（text + image + audio），支持分区 softmax 和模态路由 |
| `multimodal_loss.py` | `output_heads` | **多任务损失** — 整合 text CE、image token CE、audio token CE、对比 loss。支持按训练阶段动态调整权重 |
| `multimodal_llm.py` | 以上所有 | **顶层模型** — 组装编码器+投影器+embedding+主干+输出头+损失。提供 `forward()` 和 `generate()` 接口，是唯一对外暴露的模型类 |

---

### `data/` — 数据处理

| 文件 | 作用 |
|------|------|
| `multimodal_dataset.py` | **多模态数据集** — 加载图文/视频/音频的混合训练样本，各模态分别预处理，输出标准化 dict |
| `data_collator.py` | **批次整理器** — dynamic padding + attention_mask + labels_mask + modality_mask 生成 |
| `preprocessing/image_preprocess.py` | **图像预处理** — 加载/缩放/归一化/数据增强 + 动态分辨率切分（anyres） |
| `preprocessing/video_preprocess.py` | **视频预处理** — 帧采样（均匀/关键帧/滑窗）+ 逐帧图像预处理 + 时间增强 |
| `preprocessing/audio_preprocess.py` | **音频预处理** — 重采样/声道合并/VAD/梅尔谱提取/SpecAugment |

---

### `eval/` — 评估

| 文件 | 作用 |
|------|------|
| `benchmarks.py` | **多模态基准测试** — 图像理解（MMBench/MME/OCRBench）、视频理解（Video-MME/MVBench）、音频理解（ASR/AudioCaps）、文本（MMLU/HumanEval）、图像生成（FID/CLIP Score） |

---

### `utils/` — 工具

| 文件 | 作用 |
|------|------|
| `checkpoint.py` | **模型保存/加载** — 分模块权重管理，支持断点续训和分模块预训练权重加载 |
| `distributed.py` | **分布式工具** — DDP/FSDP/DeepSpeed 封装，进程组管理，混合精度配置 |
| `log.py` | **日志与监控** — 控制台/文件/WandB/TensorBoard 多通道日志，loss 曲线，GPU 显存监控 |

---

## 训练管线

```
Stage 1           Stage 2           Stage 3           Stage 4           Stage 5
Tokenizer 预训练  →  投影器对齐  →  多模态理解  →  多模态生成  →  RLHF 对齐
────────────────────────────────────────────────────────────────────────────────
训练:             训练:             训练:             训练:             训练:
 VQ-VAE/FSQ       projectors        LLM+projectors    output_heads      full model
 EnCodec          (冻结其他)         (冻结encoder)     +LLM              (偏好数据)

数据:             数据:             数据:             数据:
 原始图像/音频     配对描述          多模态指令         多模态生成标注     人类偏好

产出:             产出:             产出:             产出:
 离散tokenizer    对齐的projector   理解模型           any→any 模型      对齐模型
```

---

## 核心设计决策

### 统一词汇表布局

所有模态的 token 共享同一个 ID 空间，使 Transformer 能无缝建模跨模态序列：

```
[0, text_vocab_size)           → 文本 token (BPE)
[text_vocab_size, special_end) → 特殊 token (<|image|>, <|audio|>, etc.)
[special_end, image_end)       → 图像离散 token (vision_tokenizer 码本)
[image_end, audio_end)         → 音频离散 token (audio_tokenizer 码本)
```

### 理解 vs 生成的两条通路

```
理解通路 (any → text):
  图像 → ViT → projector → LLM → lm_head → 文本

生成通路 (text → image/audio):
  文本 → LLM → image_head → vision_tokenizer.decode → 图像
  文本 → LLM → audio_head → audio_tokenizer.decode → 音频
```

### 位置编码的多模态适配

| 模态 | 位置编码 | 说明 |
|------|----------|------|
| 文本 | 1D RoPE | 标准因果位置编码 |
| 图像 | 2D RoPE | 行 + 列独立频率，保留空间结构 |
| 视频 | 3D RoPE | 帧 + 行 + 列独立频率 |
| 音频 | 1D RoPE | 时间维度标准编码 |

---

## 快速开始

### 安装依赖

```bash
pip install torch torchvision torchaudio
pip install transformers accelerate deepspeed
pip install wandb tensorboard
pip install decord pillow soundfile librosa
pip install opencv-python scipy
```

### 训练

```bash
# Stage 1: 预训练 tokenizers
python train.py --stage 1 --config config.yaml

# Stage 2: 投影器对齐
python train.py --stage 2 --config config.yaml --resume ./checkpoints/stage1/

# Stage 3+4: 理解和生成联合微调
python train.py --stage 3,4 --config config.yaml --resume ./checkpoints/stage2/
```

### 推理

```python
from model.multimodal_llm import MultimodalLLM
from config import Config

model = MultimodalLLM.from_pretrained("./checkpoints/stage4/")
model.eval()

# 图像理解
response = model.generate(
    prompt="描述这张图片的内容",
    images=["photo.jpg"],
    max_new_tokens=256
)

# 图像生成
response, image = model.generate(
    prompt="画一只在草地上奔跑的金毛犬",
    generate_image=True
)
```

---

## 参考模型

本架构设计参考了以下工作：

- **LLaVA / LLaVA-NeXT** — 视觉投影器设计、动态分辨率
- **Chameleon** — 统一词汇表、any→any 生成范式
- **Emu3** — 视觉离散 tokenizer、多模态自回归
- **Qwen-VL / Qwen-Audio** — 多模态指令微调策略
- **Gemini** — 原生多模态架构理念
- **VideoPoet** — 视频离散 tokenizer (MAGVIT-v2)
- **Whisper / EnCodec** — 音频编码/离散化方案
