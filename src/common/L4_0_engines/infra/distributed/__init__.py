# -*- coding: utf-8 -*-
"""
分布式算力基础设施 — 统一导出

包含:
  - compute.py: 本地/WSL/Android 分布式计算（MessageProtocol, ComputeWorker, DistributedComputeOrchestrator）
  - global_compute.py: 全球分布式算力网络（ProofOfContribution, GossipPeerDiscovery, WasmTaskPackager, GlobalComputeOrchestrator）
"""

from .compute import (
    MessageProtocol,
    ComputeWorker,
    DistributedComputeOrchestrator,
)

from .global_compute import (
    ProofOfContribution,
    GossipPeerDiscovery,
    WasmTaskPackager,
    GlobalComputeOrchestrator,
)

__all__ = [
    # compute.py
    "MessageProtocol",
    "ComputeWorker",
    "DistributedComputeOrchestrator",
    # global_compute.py
    "ProofOfContribution",
    "GossipPeerDiscovery",
    "WasmTaskPackager",
    "GlobalComputeOrchestrator",
]