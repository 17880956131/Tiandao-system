"""
天盾 — 防御与保护 薄壳重导出

正本: common/L5_0_core/security/ops/shield.py
本文件保留兼容入口。

整改记录:
  - 2026-07-09: 97.5% 重复 L5 版本，改为重导出
"""
from common.L5_0_core.security.ops.shield import (
    TiandunShield,
    HAS_CRYPTO,
)

__all__ = ["TiandunShield", "HAS_CRYPTO"]
