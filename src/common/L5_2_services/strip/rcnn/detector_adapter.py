# -*- coding: utf-8 -*-
"""
Strip R-CNN 检测适配器 — 薄壳重导出

通用实现已下沉到 common.L4_0_engines.vision.algorithms.strip.rcnn.detector_adapter。
本文件保留兼容入口，为服务层类添加 BaseModule 生命周期管理。

整改记录：
  - 原实现与 common 版本 99.8% 重复（仅多加 BaseModule 继承）
  - 2026-07-09 改为薄壳继承包装
  - 2026-10-08 P516 治理：core/ → algorithms/ 扁平化
"""
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L4_0_engines.vision.algorithms.strip.rcnn.detector_adapter import (
    OrientedDetectionBox as _OrientedDetectionBox,
    DetectionResultDetectorAdapter as _DetectionResult,
    StripRCNDetectorAdapter as _StripRCNDetectorAdapter,
)


from common.L4_0_engines.vision.algorithms.strip.rcnn.detector_adapter import StripRCNDetectorAdapter


OrientedDetectionBox = _OrientedDetectionBox
# [修复 2026-08-17 代码内部死引用专项]
# 源模块 real 类名为 DetectionResultDetectorAdapter（无 DetectionResult 符号），
# 此处原引用未定义的 DetectionResultDetectorAdapter，改为使用上方导入的 _DetectionResult。
DetectionResult = _DetectionResult

__all__ = [
    "OrientedDetectionBox",
    "DetectionResult",
    "StripRCNDetectorAdapter",
]
