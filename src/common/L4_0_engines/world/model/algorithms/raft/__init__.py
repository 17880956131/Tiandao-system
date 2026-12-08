# -*- coding: utf-8 -*-
"""[DEPRECATED] RAFT 子包 — 迁移自 canonical vision/optical_flow/algorithms/raft"""
from common.L4_0_engines.vision.optical_flow.algorithms.raft.cpu import RAFT_CPU
from common.L4_0_engines.vision.optical_flow.algorithms.raft.gpu import RAFT_GPU

__all__ = ["RAFT_CPU", "RAFT_GPU"]
