# -*- coding: utf-8 -*-
"""天道稀疏3D嵌入引擎 — TRELLIS.2 (Microsoft 4B 3D生成)

参考 TRELLIS.2 核心架构:
  1. SparseVarLenAttention — 变长序列稀疏全注意力 (flash_attn 风格)
  2. AdaLN-Zero + ShareMod — 零初始化+共享调制表 (90%显存节省)
  3. SpatialChannelTransposer — 空间↔通道无损变换 (PixelShuffle 3D版)
  4. Dense2SparseBridge — 密集→稀疏转换 (Stage1→Stage2 桥接)
  5. MultiResCascadePipeline — 三阶段级联生成 (struct→shape→texture)

目录结构:
  engine.py       主引擎类 Trellis2PatternsEngine + get_trellis2_engine
  engine_core.py  核心组件 (SparseVarLenAttention, AdaLNZeroModulator, SpatialChannelTransposer)
  tree/           树结构相关
    tree.py       (Dense2SparseBridge, MultiResCascadePipeline)
  integration.py  工具注册 + IntentRouter 集成

类型定义位于 L1 层:
  foundation.L1_0_definitions.types.trellis2.engine_types (VarLenTensor)
"""

from __future__ import annotations

__all__ = [
    "VarLenTensor",
    "SparseVarLenAttention",
    "AdaLNZeroModulator",
    "SpatialChannelTransposer",
    "Dense2SparseBridge",
    "MultiResCascadePipeline",
    "Trellis2PatternsEngine",
    "get_trellis2_engine",
]

_LAZY_MAP = {
    "VarLenTensor":           "common.L1_0_definitions.types.trellis2.engine_types",
    "SparseVarLenAttention":  ".engine_core",
    "AdaLNZeroModulator":     ".engine_core",
    "SpatialChannelTransposer": ".engine_core",
    "Dense2SparseBridge":     ".tree.tree",
    "MultiResCascadePipeline": ".tree.tree",
    "Trellis2PatternsEngine": ".engine",
    "get_trellis2_engine":    ".engine",
}


def __getattr__(name: str):
    if name in _LAZY_MAP:
        import importlib
        mod_name = _LAZY_MAP[name]
        if mod_name.startswith("."):
            mod = importlib.import_module(mod_name, __name__)
        else:
            mod = importlib.import_module(mod_name)
        if hasattr(mod, name):
            globals()[name] = getattr(mod, name)
            return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + list(_LAZY_MAP.keys()))
