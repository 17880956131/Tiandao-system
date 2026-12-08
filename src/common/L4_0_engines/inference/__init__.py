"""统一推理后端 — OpenVINO 调度层

训练用 CPU（PyTorch），推理用 NPU/GPU（OpenVINO）。
闭环：推理(NPU) → 反馈 → 训练(CPU) → 更新模型 → 重新编译到NPU → 继续推理
"""

from .backend import OpenVINOBackend, InferenceDispatcher, get_inference_dispatcher

__all__ = ['OpenVINOBackend', 'InferenceDispatcher', 'get_inference_dispatcher']
