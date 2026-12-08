# -*- coding: utf-8 -*-
"""
硬件能力探测 — 兼容性壳

已迁移到 foundation/hardware_capabilities.py
此处保留 re-export 以保持向后兼容。
Phase A-3: 新增 apply_to_torch 导出。
"""
from __future__ import annotations

from common.L3_0_base.capabilities import (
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
