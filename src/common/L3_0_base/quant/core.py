# -*- coding: utf-8 -*-
"""量化器基类 — L3 层统一接口

2026-08-14 重构（[代码库独立审计登记与规则更新专项方案](../../../docs/design/代码库独立审计登记与规则更新专项方案.md) §2.2.1）：
- 原 `PolarStateQuantizer`/`QJLSignCompressor`/`TurboStateQuantizer` 为"方法级
  NotImplementedError 假可用 + 注释'完整实现见 L4 turboquant.engine_core'"——
  L3 向 L4 借实现，违反单向依赖；`TurboStateQuantizerQuant` 内部用未实现基类组合，
  直接实例化一调即炸（假可用）。
- 重构后：L3 只保留真抽象基类 `BaseQuantizer`；4 个空壳类改为
  [占位状态: superseded] 四态标注的桥接壳（构造即报错指向 L4 真实现），
  消除"假可用"与"L3 依赖 L4"反模式。真实现唯一权威在
  `common.L4_0_engines.research.turboquant.engine_core`。

包含：
- BaseQuantizer — 量化器基类（真抽象）
- PolarStateQuantizer — [占位状态: superseded] 桥接壳 → L4 engine_core
- QJLSignCompressor — [占位状态: superseded] 桥接壳 → L4 engine_core
- TurboStateQuantizer — [占位状态: superseded] 桥接壳 → L4 engine_core
- TurboStateQuantizerQuant — [占位状态: superseded] 桥接壳 → L4 engine_core
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from common.L3_0_base.base.module.module import BaseModule


class BaseQuantizer(BaseModule, ABC):
    """量化器基类

    所有具体量化器应继承此类，实现 compress/decompress 接口。
    """

    def __init__(self, name: str = "BaseQuantizer"):
        super().__init__(name=name)
        self._bit_width = 8

    @abstractmethod
    def compress(self, data: Any) -> Any:
        """压缩数据"""

    @abstractmethod
    def decompress(self, compressed: Any) -> Any:
        """解压缩数据"""

    def compression_ratio(self, original_bits: int = 16) -> float:
        """计算压缩比（默认实现：无法压缩时返回 inf）"""
        return float("inf")

    @property
    def stats(self) -> Dict[str, Any]:
        """统计信息"""
        return {"method": self.__class__.__name__}


# ═══════════════════════════════════════════════════════
# [占位状态: superseded] 桥接壳 — 真实现唯一权威在 L4 engine_core
# 2026-08-14：构造即报错，替代原"方法级 NotImplementedError 假可用"
# ═══════════════════════════════════════════════════════
_L4_IMPL = "common.L4_0_engines.research.turboquant.engine_core"


def _superseded(cls_name: str) -> str:
    return (
        f"[占位状态: superseded] {cls_name} 已由 L4 真实现取代，"
        f"请使用 {_L4_IMPL}.{cls_name}（或让 L4 子类继承 BaseQuantizer）。"
        f"详见 docs/design/代码库独立审计登记与规则更新专项方案.md §2.2.1"
    )


class PolarStateQuantizer(BaseQuantizer):
    """[占位状态: superseded] 随机旋转+最优码本量化（MSE 最优）——真实现见 L4 engine_core"""

    def __init__(self, d: int = 4, bit_width: int = 4, seed: int = 42):
        raise NotImplementedError(_superseded("PolarStateQuantizer"))


class QJLSignCompressor(BaseQuantizer):
    """[占位状态: superseded] QJL Sign Compressor（1-bit 随机投影保内积）——真实现见 L4 engine_core"""

    def __init__(self, d: int = 4, seed: int = 123):
        raise NotImplementedError(_superseded("QJLSignCompressor"))


class TurboStateQuantizer(BaseQuantizer):
    """[占位状态: superseded] 两阶段最优量化——真实现见 L4 engine_core"""

    def __init__(self, d: int = 4, bit_width: int = 4, seed: int = 42):
        raise NotImplementedError(_superseded("TurboStateQuantizer"))


class TurboStateQuantizerQuant(BaseQuantizer):
    """[占位状态: superseded] TurboQuant 两阶段基类——真实现见 L4 engine_core（TurboStateQuantizerEngineCore）"""

    def __init__(self, d: int = 4, bit_width: int = 4, seed: int = 42):
        raise NotImplementedError(_superseded("TurboStateQuantizerQuant"))


__all__ = [
    "BaseQuantizer",
    "PolarStateQuantizer",
    "QJLSignCompressor",
    "TurboStateQuantizer",
    "TurboStateQuantizerQuant",
]
