# -*- coding: utf-8 -*-
"""自优化硬件指纹类型定义 — L1 定义层版本"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HardwareFingerprintL1:
    gps_hash: str = ""
    cpu_cores: int = 0
    cpu_mhz: float = 0.0
    ram_mb: int = 0
    disk_mb: int = 0
    has_gpu: bool = False
    mem_bandwidth_mbps: float = 0.0
    disk_read_iops: float = 0.0
    disk_write_iops: float = 0.0
    cache_latency_ns: float = 0.0
    platform: str = ""
    arch: str = ""
    timestamp: float = 0.0


__all__ = []
