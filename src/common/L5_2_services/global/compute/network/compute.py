# -*- coding: utf-8 -*-
"""
全局计算网络 — 薄壳

正本: common/L4_0_engines/infra/distributed/global_compute.py
本文件保留兼容入口。

整改记录:
  - 2026-07-09: 98.1% 重复 L4 版本，改为重导出
"""
from __future__ import annotations

from common.L4_0_engines.infra.distributed.global_compute import (
    ProofOfContribution,
    WasmTaskPackager,
    GlobalComputeOrchestrator,
    PeerStatus,
    TaskVerifyResult,
    PeerInfo,
    SubTask,
    WasmModule,
    GossipPeerDiscovery,
)

from common.L4_0_engines.infra.distributed.compute import (
    MessageProtocol,
    ComputeResult,
    TaskType,
    ComputeTask,
)

__all__ = [
    "ProofOfContribution",
    "WasmTaskPackager",
    "GlobalComputeOrchestrator",
    "PeerStatus",
    "TaskVerifyResult",
    "PeerInfo",
    "SubTask",
    "WasmModule",
    "GossipPeerDiscovery",
    "MessageProtocol",
    "ComputeResult",
    "TaskType",
    "ComputeTask",
]
