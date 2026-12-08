# -*- coding: utf-8 -*-
"""统一加速协调层（UnifiedAccelCoordinator）— 三方案合并自动调度

把三个 NPU/加速接入方案（OpenVINO / ONNX Runtime / Intel NPU 加速库）+ torch 原生路径
合并为一个统一后端，按任务类型（training / inference_decode / inference /
perception_encode / light_ops）、硬件可用性、实载负载自动协调路由与优雅降级。

公开 API：
    UnifiedAccelCoordinator     统一协调层（单例）
    UnifiedAccelCoordinator.get_instance()   获取单例
"""

from common.L4_0_engines.hardware.unified.unified_accel import UnifiedAccelCoordinator

__all__ = [
    "UnifiedAccelCoordinator",
]
