"""
模型保存/加载
=============
分模块管理权重，支持：
  - 完整模型保存/加载
  - 分模块加载（仅加载 vision_encoder / projector 等子模块）
  - 从 HuggingFace / 自定义 checkpoint 格式恢复
  - 分布式训练下的 state_dict 合并
"""

# TODO: save_checkpoint() — 保存完整模型（含配置、优化器状态、训练步数）
# TODO: load_checkpoint() — 完整恢复（模型+优化器+调度器）
# TODO: load_pretrained_components() — 分模块加载预训练权重
#       - 例如：LLM 主干用 LLaMA，vision encoder 用 SigLIP
# TODO: 权重转换/映射（不同命名约定的适配）
# TODO: 断点续训支持（保存 training state，精确恢复）
