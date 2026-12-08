# -*- coding: utf-8 -*-
"""硬件能力扫描工具（L2 工具层）"""
from __future__ import annotations
from typing import Dict, Optional
import logging
from common.L1_0_definitions.types.hardware_types import HardwareCapability

_log = logging.getLogger(__name__)


def scan_hardware() -> Dict[str, HardwareCapability]:
    return {}


def get_capability(name: str) -> Optional[HardwareCapability]:
    return HardwareCapability(name=name, available=False)


def print_report() -> None:
    _log.info("硬件能力: 无可用加速设备")


__all__ = ["scan_hardware", "get_capability", "print_report"]