"""
UnifiedPerceptionSpace — 类型定义 v1.0

# 下沉归位记录（2026-07-07）：
#   原位置: common.L4_0_engines.cognitive.perception_space.unified.perception.space.types  (本文件)
#   新位置: common.L1_0_definitions.types.sensor_types
#   原因:   SensorFrame 是纯数据类型（dataclass），应在 L1 定义层
#   保留此薄壳用于向后兼容旧 import 路径。
"""
# DEPRECATED: 已下沉归位到 common.L1_0_definitions.types.sensor_types
# 保留此薄壳仅用于向后兼容旧 import 路径，请勿新增引用。
# 下沉归位日期: 2026-07-07 (L3→L1 数据类下沉专项)
"""Deprecated 薄壳 — 重导出到 L1 真身。"""

from common.L1_0_definitions.types.sensor_types import SensorFrame  # noqa: F401

__all__ = ["SensorFrame"]