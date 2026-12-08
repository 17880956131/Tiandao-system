# -*- coding: utf-8 -*-
"""
天道系统硬件抽象层 — 薄壳重导出

通用实现已下沉到 common.L3_0_base.hardware.abstraction.layer。
本文件保留兼容入口，禁止在此添加新逻辑。

整改记录：
  - 原实现与 common 版本完全重复（异名同实）
  - 2026-07-06 改为薄壳重导出
"""

from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L3_0_base.hardware.abstraction.layer import (
    HardwareAbstractionLayer as _HardwareAbstractionLayer,
)

# 薄壳：继承 BaseModule（tiandao 层需要）
from common.L0_0_adapters.hardware.core import L0HardwareHAL


# 薄壳类：L3 通用实现 + BaseModule
class HardwareAbstractionLayer(_HardwareAbstractionLayer, BaseModule):
    """天道系统硬件抽象层（薄壳：L3 通用实现 + BaseModule 兼容）
    
    L0HardwareHAL 通过 L0_0_adapters 接入，不在此薄壳中混入。
    """


__all__ = ["HardwareAbstractionLayer"]
