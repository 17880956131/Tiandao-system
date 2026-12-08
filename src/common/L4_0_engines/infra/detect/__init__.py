# -*- coding: utf-8 -*-
"""目标检测模块 — YOLO后端 + 结果封装 + 权重管理 + 认知桥接

子模块:
  backend.py   ONNX/PyTorch/回退检测后端 + NMS
  result.py    DetectionResult封装 + COCO类别 + 渲染
  weights.py   权重发现/加载/校验
  bridge.py    检测→认知桥接 (脉冲编码+注意力分配)
"""

from .backend import YOLOBackend, nms as apply_nms
from .result import DetectionResultL431, render_detections, class_names
from .weights import DetectWeightManager
from .bridge import DetectionBridge, VisualSpikeTrain

# [2026-08-02 P0-fix] 历史别名：类名演化为 DetectionResultL431，保持旧引用兼容
# 原 `from .result import DetectionResult` 因类不存在导致整个包 ImportError，
# 连带虚拟屏动作后端（infra.detect.backend 触发包 __init__）初始化失败
DetectionResult = DetectionResultL431

__all__ = [
    "YOLOBackend", "apply_nms",
    "DetectionResult", "DetectionResultL431", "render_detections", "class_names",
    "DetectWeightManager",
    "DetectionBridge", "VisualSpikeTrain",
]
