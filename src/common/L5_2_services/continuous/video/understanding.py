"""
持续视频理解管道 — 薄壳重导出

正本: common/L3_0_base/vision_core/continuous/video/understanding.py

整改记录:
  - 2026-07-09: 99.9% 重复 L3 版本，改为重导出
"""
from common.L1_0_definitions.types.vision.video.understanding.config import (
    ProcessingMode,
    VideoUnderstandingConfig,
)
from common.L3_0_base.vision_core.continuous.video.understanding import (
    ContinuousVideoUnderstanding,
)

__all__ = [
    "ProcessingMode",
    "VideoUnderstandingConfig",
    "ContinuousVideoUnderstanding",
]
