"""storage.py — 兼容shim

实际实现已迁移到 tiandao.L4_0_engines.cognitive.security (matrix / instance)
"""
from __future__ import annotations
from common.L4_0_engines.cognitive.security.matrix import IsolatedServiceMatrixL422
from common.L4_0_engines.cognitive.security.instance import CognitiveInstance

__all__ = ['CognitiveInstance']
