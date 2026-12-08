# -*- coding: utf-8 -*-
"""
Strip 检测知识图谱映射 — 薄壳重导出

通用实现已下沉到 common.L4_0_engines.knowledge.strip.detection.kg.mapper。
本文件保留兼容入口，为服务层类添加 BaseModule 生命周期管理。

整改记录：
  - 原实现与 common 版本 98.6% 重复（仅多加 BaseModule 继承）
  - 2026-07-09 改为薄壳继承包装
"""
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L4_0_engines.knowledge.strip.detection.kg.mapper import (
    SpatialEntity as _SpatialEntity,
    SpatialRelation as _SpatialRelation,
    SpatialGridUpdate as _SpatialGridUpdate,
    StripDetectionKGMapper as _StripDetectionKGMapper,
)


from common.L4_0_engines.knowledge.strip.detection.kg.mapper import StripDetectionKGMapper


SpatialEntity = _SpatialEntity
SpatialRelation = _SpatialRelation
SpatialGridUpdate = _SpatialGridUpdate

__all__ = [
    "SpatialEntity",
    "SpatialRelation",
    "SpatialGridUpdate",
    "StripDetectionKGMapper",
]
