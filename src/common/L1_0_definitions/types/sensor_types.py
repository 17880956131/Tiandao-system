"""
传感器类型定义（L1 基础层）

# 下沉归位记录（2026-07-07）：
#   原位置: common.L4_0_engines.cognitive.perception_space.unified.perception.space.types
#   新位置: common.L1_0_definitions.types.sensor_types  (本文件)
#   原因:   SensorFrame 是纯数据类型（dataclass），应在 L1 定义层
#   原 L4 路径保留为薄壳重导出，向后兼容旧 import。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


from common.L4_0_engines.hardware.sensors.sensor.pool._types import SensorFrame


__all__ = ["SensorFrame"]