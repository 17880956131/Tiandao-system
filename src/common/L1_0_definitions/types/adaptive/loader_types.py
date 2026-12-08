# -*- coding: utf-8 -*-
"""自适应数据加载器类型定义 — 已降解为薄壳（重导出）

原接线逻辑已提取到配置/底层实现。
本文件保留兼容入口。

A类降解记录：
  - 2026-07-15: 标记为薄壳重导出
"""

from common.L1_0_definitions.types.adaptive.data_types import (
    ResourceScore,
    ChunkAttempt,
)

__all__ = ["ResourceScore", "ChunkAttempt"]
