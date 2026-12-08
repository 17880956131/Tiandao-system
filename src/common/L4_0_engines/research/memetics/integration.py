# -*- coding: utf-8 -*-
"""模因引擎集成 — 混合薄壳（可配置接线数据化 + 自定义算法逻辑保留）

按双轨方案，本文件的接线拆成两部分：

  【可配置化 → 已提取到配置】
    工具注册(meme_stats/meme_cycle/...) + 意图路由
    → configs/model/wiring/wiring_groups.yaml 的 tool_integrations.meme
    → 由 common.L2_0_tools.connectors.ToolIntegrationLoader 驱动

  【不可配置化 → 保留在本文件】
    integrate_cognitive_with_meme: monkey-patch CognitiveStateOptimizer.optimize，
    属自定义算法逻辑（模因引导优化策略），无法数据化。

详见 docs/design/WIRING_AB_DUAL_TRACK_OPTIMIZATION.md
"""

from __future__ import annotations

from common.L2_0_tools.connectors import get_tool_integration_loader

_NAME = "meme"


def register_meme_tools():
    """兼容旧接口 — 工具注册委托配置驱动加载器"""
    return get_tool_integration_loader().activate(_NAME)


def integrate_cognitive_with_meme():
    """模因引导认知优化 — 自定义算法逻辑（monkey-patch，不可配置化，保留算法侧）"""
    from common.L4_0_engines.research.memetics.engine import get_meme_engine
    from common.L4_0_engines.evolution.engine import EvolutionSignal
    from common.L4_1_models.cognitive.state.optimizer import CognitiveStateOptimizer

    engine = get_meme_engine()
    orig_optimize = CognitiveStateOptimizer.optimize

    def meme_guided_optimize(self, cognitive_state, max_steps=5):
        signals = [
            EvolutionSignal("high_entropy", "error",
                            cognitive_state.get("entropy", 0.3) * 1.5, "cognitive")
        ] if cognitive_state.get("entropy", 0.3) > 0.5 else []

        if cognitive_state.get("energy", 0.5) < 0.3:
            signals.append(EvolutionSignal("low_energy", "system", 0.6, "cognitive"))

        engine.cycle({
            "entropy": cognitive_state.get("entropy", 0.3),
            "energy": cognitive_state.get("energy", 0.5),
            "attention": cognitive_state.get("attention", 0.5),
            "gap": 1.0 - cognitive_state.get("clarity", 0.5),
            "stagnation": cognitive_state.get("stagnation", 0),
            "iterations": 1,
        })

        best_meme = None
        for meme in engine.pool.get_by_niche("cognitive_tuning"):
            if not engine.suppression.is_suppressed(meme, "cognitive"):
                if best_meme is None or meme.best_score > best_meme.best_score:
                    best_meme = meme

        if best_meme:
            cognitive_state["meme_id"] = best_meme.id
            cognitive_state["meme_name"] = best_meme.name

        result = orig_optimize(self, cognitive_state, max_steps)
        result["meme_guided"] = best_meme is not None
        return result

    CognitiveStateOptimizer.optimize = meme_guided_optimize
    return CognitiveStateOptimizer


def apply_all_meme_integrations():
    """一键集成 — 配置驱动工具/意图 + 保留的自定义认知优化"""
    results = {}
    activation = register_meme_tools()
    results["meme_tools"] = activation.get("ok", False)
    results["meme_intent"] = activation.get("intent", False)
    try:
        integrate_cognitive_with_meme()
        results["meme_cognitive"] = True
    except Exception as e:
        results["meme_cognitive"] = str(e)[:60]
    return results


if __name__ == "__main__":
    print("模因引擎集成（配置驱动 + 自定义认知优化）")
    for k, v in apply_all_meme_integrations().items():
        print(f"  {k}: {v}")
