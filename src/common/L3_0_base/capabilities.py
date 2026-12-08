# -*- coding: utf-8 -*-
"""硬件能力薄壳（兼容层） — Phase A-3 修复：改重导出到真正实现。

原 L2 层是空实现（返回{}），导致 tiandao_system.py 走链路 L4→L3薄壳→L2空壳
时 scan_hardware 从未真正执行，所有 GPU/CPU 探测结论为假。此处改为直接重导出
到 L3_0_base/hardware/capabilities.py（真正实现），并新增 apply_to_torch 导出。

2026-08-14（[代码库独立审计登记与规则更新专项方案](../../docs/design/代码库独立审计登记与规则更新专项方案.md) §P3）：
- 移除 ImportError 分支的 fallback 假类（HardwareCapability(name,available)）——
  该假类与 hardware/capabilities.py 真类构成 detect_duplicate_classes "子集重复"，
  且违背规则 12（初始化失败不允许静默返回假对象）。import 失败直接抛错，真实现唯一权威。
"""
from __future__ import annotations

from common.L3_0_base.hardware.capabilities import (
    HardwareCapability,
    scan_hardware,
    get_capability,
    apply_to_torch,
    print_report,
)

__all__ = [
    "HardwareCapability",
    "scan_hardware",
    "get_capability",
    "apply_to_torch",
    "print_report",
]