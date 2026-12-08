"""engine.py — 兼容shim

实际实现已迁移到 tiandao.L4_0_engines.cognitive.security.engine
注：原全局 service_matrix 注入机制已移除，改为 AsyncParallelEngine
   构造函数注入 service_matrix 参数。
"""
from __future__ import annotations
from common.L4_0_engines.cognitive.security.engine import AsyncParallelEngine

__all__ = ['AsyncParallelEngine']
