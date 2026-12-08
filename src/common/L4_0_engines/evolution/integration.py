# -*- coding: utf-8 -*-
"""Evolver 模式集成 — A类接线型（配置驱动降解后）

A1降解记录：
  - 2026-07-16: monkey-patch声明 + ToolSpec元数据 下沉至
    configs/model/wiring/evolution_integration.yaml
  - 执行逻辑保留 Python（算法侧 wrapper/handler 无法配置化）
  - 新增 apply_monkey_patches_from_config / register_evolution_tools_from_config
"""
from __future__ import annotations

import os
import importlib
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.config_loader import BaseConfigLoader
from common.L4_0_engines.evolution.engine import (
    EvolutionEngine, GeneBank, EpigeneticState,
    AdaptiveMutator, MultiFitnessEvaluator, SignalExtractor,
    MutationCategory, StrategyMode, EvolutionPhase,
    EvolutionGene, EvolutionCapsule, EvolutionEvent,
    seed_default_genes, get_default_engine,
)
from common.L4_1_models.cognitive.state.optimizer import CognitiveStateOptimizer
from common.L4_1_models.cognitive.painting.convergence.monitor import ConvergenceMonitor
from common.L4_0_engines.research.claw.tool.system import (
    ToolSpec,
    PermissionLevel,
    get_default_registry
)
from common.L4_0_engines.evolution.optimization_engine import CognitiveMatrixOptimizer
import logging
_logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════
# 配置加载
# ═══════════════════════════════════════════════════════
def _resolve_config_path(name: str, fallback: str) -> str:
    """P327/P2' 路由优先：配置路径优先经配置路由解析，失败回退 L8 旧路径"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(name, required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:
        _logger.debug("_resolve_config_path 执行失败: %s", e)
    return fallback


def _load_evolution_integration_config() -> Dict[str, Any]:
    """从 evolution_integration.yaml 加载配置"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # src/common/L4_0_engines/evolution → 项目根目录 = 4 层
    project_root = os.path.abspath(os.path.join(current_dir, "../../../.."))
    config_path = _resolve_config_path(
        "model_wiring_evolution_integration",
        os.path.join(project_root, "configs", "model", "wiring", "evolution_integration.yaml"),
    )
    loader = BaseConfigLoader(config_path)
    return loader.get_data()


def _load_symbol(dotted: str) -> Any:
    """解析 'pkg.mod:func' 或 'pkg.mod.attr' 为可调用/对象"""
    if ":" in dotted:
        mod_path, attr = dotted.split(":", 1)
    else:
        mod_path, attr = dotted.rsplit(".", 1)
    mod = importlib.import_module(mod_path)
    return getattr(mod, attr)


# ═══════════════════════════════════════════════════════
# Monkey-patch wrapper 工厂（算法侧，保留 Python 实现）
# ═══════════════════════════════════════════════════════
def _evolutionary_should_update_wrapper(orig, engine):
    def wrapper(self, current_param, target_tensor, threshold=0.005):
        decision = orig(self, current_param, target_tensor, threshold)
        if decision:
            metrics = {
                "gap": float(0.5),
                "energy": getattr(self, "energy", 0.5),
                "attention": getattr(self, "attention", 0.5),
            }
            _ = engine.step(metrics)
        return decision
    return wrapper


def _evolutionary_optimize_wrapper(orig, engine):
    def wrapper(self, cognitive_state, max_steps=5):
        gap = 1.0 - cognitive_state.get("clarity", 0.5)
        signals = engine.signals.extract({
            "entropy": cognitive_state.get("entropy", 0.3),
            "gap": gap,
            "stable_success": cognitive_state.get("stable_count", 0),
            "stagnation": cognitive_state.get("stagnation", 0),
        })
        category = engine.mutator.decide_category(signals, cognitive_state)
        if category == MutationCategory.REPAIR:
            cognitive_state["urgency"] = 1.5
        elif category == MutationCategory.OPTIMIZE:
            cognitive_state["urgency"] = 1.0
        elif category == MutationCategory.INNOVATE:
            cognitive_state["urgency"] = 0.8
            cognitive_state["exploration_bias"] = 0.3
        else:
            cognitive_state["urgency"] = 0.6
        result = orig(self, cognitive_state, max_steps)
        metrics = {
            "gap": gap,
            "energy": result.get("energy", 0.5),
            "attention": result.get("attention", 0.5),
            "entropy": result.get("entropy", 0.3),
            "iterations": result.get("steps", max_steps),
            "safety_violations": cognitive_state.get("violations", 0),
            "stagnation": cognitive_state.get("stagnation", 0),
        }
        fitness = engine.evaluator.evaluate(metrics)
        result["evolution_fitness"] = fitness["total"]
        result["evolution_category"] = category.value
        return result
    return wrapper


def _evolutionary_track_wrapper(orig, engine):
    feval = engine.evaluator
    mutator = engine.mutator
    def wrapper(self, gap, round_idx=0):
        report = orig(self, gap, round_idx)
        metrics = {
            "gap": gap,
            "stagnation": getattr(self, "_stagnation_count", 0),
            "iterations": round_idx,
            "energy": getattr(self, "_energy", 0.5),
            "attention": getattr(self, "_attention", 0.5),
            "entropy": getattr(self, "_entropy", 0.3),
            "safety_violations": 0,
            "gap_trend": getattr(self, "_trend", 0),
        }
        fitness = feval.evaluate(metrics)
        mutator.update_phase(metrics)
        if fitness["total"] < 0.4:
            mutator.strategy = StrategyMode.REPAIR_ONLY
        elif fitness["total"] < 0.6:
            mutator.strategy = StrategyMode.BALANCED
        elif engine.is_stable:
            mutator.strategy = StrategyMode.INNOVATE
        signals = engine.signals.extract(metrics)
        _ = engine.step(metrics)
        report.fitness = fitness["total"]
        report.evolution_strategy = mutator.strategy.value
        report.evolution_phase = mutator.phase.value
        return report
    return wrapper


# ═══════════════════════════════════════════════════════
# Tool handler 工厂（算法侧，保留 Python 实现）
# ═══════════════════════════════════════════════════════
def _make_evolve_step_handler(engine):
    def handler(gap=0.5, energy=0.5, entropy=0.3, attention=0.5, iterations=1, **kw):
        return engine.step({
            "gap": gap, "energy": energy, "entropy": entropy,
            "attention": attention, "iterations": iterations,
            "safety_violations": 0, "stagnation": 0, "error_count": 0,
            "gap_trend": -0.01, "gradient_norm": 0.5, "stable_success": 0,
        })
    return handler


def _make_show_genes_handler(engine):
    def handler(**kw):
        return {
            "genes": [
                {
                    "id": g.id, "name": g.name, "category": g.category.value,
                    "success_streak": g.success_streak,
                    "epigenetic_score": round(g.epigenetic_score, 2),
                    "best_score": round(g.best_score, 2),
                    "suppressed": engine.bank.epigenetic.is_suppressed(g, "current"),
                }
                for g in engine.bank.genes.values()
            ],
            "stats": engine.bank.get_stats(),
            "fitness_best": engine.evaluator.best_score,
            "fitness_trend": round(engine.evaluator.improvement_trend, 4),
        }
    return handler


def _make_evolve_strategy_handler(engine):
    def handler(strategy="", **kw):
        return {
            "current_strategy": engine.mutator.strategy.value,
            "phase": engine.mutator.phase.value,
            "params": engine.mutator.strategy_params,
            "changed": _switch_strategy(strategy, engine),
        }
    return handler


def _make_evolve_signals_handler(engine):
    def handler(**kw):
        return {
            "recent_signals": [
                {"key": s.key, "category": s.category, "strength": round(s.strength, 2)}
                for s in engine.signals.recent_signals
            ],
            "signal_keys": list(engine.signals.get_signal_keys()),
        }
    return handler


def _switch_strategy(name: str, engine: EvolutionEngine) -> bool:
    mapping = {
        "balanced": StrategyMode.BALANCED,
        "innovate": StrategyMode.INNOVATE,
        "harden": StrategyMode.HARDEN,
        "repair_only": StrategyMode.REPAIR_ONLY,
        "explore": StrategyMode.EXPLORE,
    }
    if name in mapping:
        engine.mutator.strategy = mapping[name]
        return True
    return False


# ═══════════════════════════════════════════════════════
# 配置驱动应用器
# ═══════════════════════════════════════════════════════
def apply_monkey_patches_from_config() -> List[str]:
    """从配置应用 monkey-patch（配置驱动替代硬编码调用）"""
    cfg = _load_evolution_integration_config()
    patches = cfg.get("monkey_patches", [])
    engine = get_default_engine()
    applied: List[str] = []
    for p in patches:
        target_class = _load_symbol(p["target_class"])
        target_method = p["target_method"]
        factory = _load_symbol(p.get("wrapper_factory", ""))
        orig = getattr(target_class, target_method)
        wrapper = factory(orig, engine)
        setattr(target_class, target_method, wrapper)
        applied.append(p["id"])
    return applied


def register_evolution_tools_from_config() -> List[str]:
    """从配置注册进化工具到 ToolRegistry（配置驱动替代硬编码注册）"""
    cfg = _load_evolution_integration_config()
    tools_cfg = cfg.get("tools", [])
    reg = get_default_registry()
    engine = get_default_engine()
    registered: List[str] = []
    for tc in tools_cfg:
        name = tc["name"]
        factory = _load_symbol(tc.get("handler_factory", ""))
        handler = factory(engine)
        reg.register(ToolSpec(
            name=name,
            description=tc.get("description", ""),
            permission=getattr(PermissionLevel, tc.get("permission", "READ_ONLY")),
            category=tc.get("category", "evolution"),
            parameters=tc.get("parameters", {}),
            handler=handler,
        ))
        registered.append(name)
    return registered


# ═══════════════════════════════════════════════════════
# 升级 IntentRouter（委托配置驱动加载器）
# ═══════════════════════════════════════════════════════
def upgrade_intent_router_for_evolution():
    """添加进化相关意图 — 委托 ToolIntegrationLoader 统一管理"""
    from common.L2_0_tools.connectors import get_tool_integration_loader
    return get_tool_integration_loader().activate("evolution")


# ═══════════════════════════════════════════════════════
# 一键集成（配置驱动）
# ═══════════════════════════════════════════════════════
def apply_all_evolution_integrations():
    results = {}
    try:
        applied = apply_monkey_patches_from_config()
        results["optimization"] = "optimization_engine" in applied
        results["cognitive_opt"] = "cognitive_optimizer" in applied
        results["convergence"] = "convergence_monitor" in applied
    except Exception as e:
        results["monkey_patches"] = str(e)[:60]

    try:
        registered = register_evolution_tools_from_config()
        results["tool_registry"] = len(registered)
    except Exception as e:
        results["tool_registry"] = str(e)[:60]

    try:
        r = upgrade_intent_router_for_evolution()
        results["intent_router"] = r.get("intent", False)
    except Exception as e:
        results["intent_router"] = str(e)[:60]

    return results


# ═══════════════════════════════════════════════════════
# 向后兼容别名（已弃用，保留以避免破坏外部调用）
# ═══════════════════════════════════════════════════════
def integrate_optimization_engine():
    """[已弃用] 请使用 apply_monkey_patches_from_config()"""
    apply_monkey_patches_from_config()
    return CognitiveMatrixOptimizer


def integrate_cognitive_optimizer():
    """[已弃用] 请使用 apply_monkey_patches_from_config()"""
    apply_monkey_patches_from_config()
    return CognitiveStateOptimizer


def integrate_convergence_monitor():
    """[已弃用] 请使用 apply_monkey_patches_from_config()"""
    apply_monkey_patches_from_config()
    return ConvergenceMonitor


def register_evolution_tools():
    """[已弃用] 请使用 register_evolution_tools_from_config()"""
    return register_evolution_tools_from_config()


if __name__ == "__main__":
    print("Evolver 集成测试（配置驱动）")
    res = apply_all_evolution_integrations()
    for k, v in res.items():
        print(f"  {k:<20s} {'OK' if v is True else str(v)[:40]}")
