"""
天矛 — 主动攻击/探测 薄壳重导出

正本: common/L5_0_core/security/ops/spear.py
本文件保留兼容入口。

整改记录:
  - 2026-07-09: 97.2% 重复 L5 版本，改为重导出
"""
from common.L5_0_core.security.ops.spear import TianmaoSpear

__all__ = ["TianmaoSpear"]
