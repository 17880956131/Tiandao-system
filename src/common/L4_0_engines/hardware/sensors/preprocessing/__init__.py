# -*- coding: utf-8 -*-
"""
预处理管道层 — 传感器数据标准化
================================

统一多传感器数据格式、时间对齐、质量检查、特征提取。

架构:
  sensor_raw → StandardizedFrame → QualityChecker → TimeAligner → FeatureExtractor → 下游模块

导出:
  - StandardizedFrame: 统一数据帧格式
  - MultiSensorTimeAligner: 多传感器时间对齐器
  - QualityChecker: 质量检查器
  - FeatureExtractor: 公共特征提取器
  - PreprocessingPipeline: 预处理管道主类
"""

from .standardized_frame import StandardizedFrame
from .time_aligner import MultiSensorTimeAligner
from .quality_checker import QualityChecker
from .feature_extractor import FeatureExtractor
from .pipeline import PreprocessingPipeline

__all__ = [
    "StandardizedFrame",
    "MultiSensorTimeAligner",
    "QualityChecker",
    "FeatureExtractor",
    "PreprocessingPipeline",
]
