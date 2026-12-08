# -*- coding: utf-8 -*-
"""意识模块 — 金字塔沉积架构

目录结构：
  consciousness/
  ├── base.py                ← 基类（抽象层）
  ├── variants/              ← 变体（实现层）
  │   ├── continuity.py      ← 连续性追踪
  │   ├── convergence.py     ← 收敛监控
  │   ├── daemon.py          ← 守护进程
  │   ├── emergence.py       ← 涌现算法
  │   ├── ensemble.py        ← 集成编排
  │   └── trainer.py         ← 训练适配器
  └── integrations/          ← 桥接（集成层）
      └── emergence_middleware.py

使用方式：
  from common.L4_0_engines.evolution.continuous.consciousness import BaseConsciousness
  from common.L4_0_engines.evolution.continuous.consciousness import ConsciousnessEnsemble

v2.0: 新增配置驱动变体工厂
"""

# ── 核心基类（立即导入） ──
from common.L4_0_engines.cognitive.consciousness.base import BaseConsciousness

# ── 变体工厂 (v2.0 配置驱动) ──
from .factory import (
    get_consciousness_factory,
    create_consciousness_component,
    get_consciousness_class,
    list_consciousness_variants,
)

# ── 子包注册表（懒加载映射） ──
_SUBMODULES = {
    "variants": [
        "ConsciousnessStatus", "ContinuityVerdict", "ConsciousnessClock",
        "ContinuityValidator", "ConsciousStateSnapshot",
        "ConsciousnessContinuityOrchestrator",
        "ConvergenceResult", "ConsciousnessConvergenceMonitor",
        "TemporalAccumulator", "SelfReferentialLoop", "AttractorDynamics",
        "EmergenceTriadTrainer",
        "LayerState", "ConsciousnessEnsemble",
        "ConsciousnessMetrics", "ConsciousnessDaemon",
        "EmergentConsciousnessAdapter",
    ],
    "integrations": [
        "EmergenceMiddleware",
    ],
}


def __getattr__(name):
    """顶层没找到 → 自动去子模块里找 → 找到就缓存到顶层命名空间"""
    import importlib
    _pkg = "common.L4_0_engines.cognitive.consciousness"
    for submod, exports in _SUBMODULES.items():
        if name in exports:
            mod = importlib.import_module(f"{_pkg}.{submod}")
            obj = getattr(mod, name)
            globals()[name] = obj
            return obj
    raise AttributeError(f"module '{_pkg}' has no attribute '{name}'")


__all__ = ["BaseConsciousness"] + [
    name for names in _SUBMODULES.values() for name in names
]
