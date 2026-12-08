"""platform.py — 兼容shim

实际实现已迁移到 tiandao.L4_0_engines.cognitive.security (platform / cost)
"""
from __future__ import annotations
from common.L4_0_engines.cognitive.security.platform import CommercialCognitivePlatform
from common.L4_0_engines.cognitive.security.cost import CostEstimator

__all__ = ['CommercialCognitivePlatform', 'CostEstimator']
