# -*- coding: utf-8 -*-
"""进化模块 — 金字塔沉积架构

目录结构：
  evolution/
  ├── base.py                ← 基类（BaseEvolutionComponent）
  ├── variants/              ← 变体（实现层）
  │   ├── epigenetic.py      ← 表观遗传
  │   ├── fitness.py         ← 多目标适应度
  │   ├── genebank.py        ← 基因库
  │   ├── mutator.py         ← 自适应变异
  │   ├── pipeline.py        ← 进化管道
  │   ├── signals.py         ← 信号提取
  │   ├── offspring_hatchery.py ← 后代孵化
  │   └── lse.py             ← LSE 集成
  ├── engine.py              ← re-export 入口
  └── integration.py         ← 集成函数

v2.0: 新增配置驱动变体工厂
"""

# ── 基类 ──
from .base import BaseEvolutionComponent

# ── 变体工厂 (v2.0 配置驱动) ──
from .factory import (
    get_evolution_factory,
    create_evolution_component,
    get_evolution_class,
    list_evolution_variants,
)

# ── 变体（懒加载） ──
_SUBMODULES = {
    "variants": [
        "EpigeneticState", "MultiFitnessEvaluator", "GeneBank",
        "AdaptiveMutator", "EvolutionEngine", "SignalExtractor",
        "EvolutionSignal", "OffspringHatchery",
        "LSEFitnessWrapper", "LSEWeightMerge", "LSEMutationAdvisor",
    ],
}


def __getattr__(name):
    """顶层没找到 → 自动去子模块里找"""
    import importlib
    _pkg = "common.L4_0_engines.evolution"
    for submod, exports in _SUBMODULES.items():
        if name in exports:
            mod = importlib.import_module(f"{_pkg}.{submod}")
            obj = getattr(mod, name)
            globals()[name] = obj
            return obj
    raise AttributeError(f"module '{_pkg}' has no attribute '{name}'")


__all__ = ["BaseEvolutionComponent"] + [
    name for names in _SUBMODULES.values() for name in names
]
