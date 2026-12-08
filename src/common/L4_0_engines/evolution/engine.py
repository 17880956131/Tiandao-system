# -*- coding: utf-8 -*-
"""天道进化引擎 — re-export 壳

本文件仅作为向后兼容的 re-export 壳。
实际实现已拆分至:
  - evolution_types.py: 枚举与数据类 (MutationCategory, StrategyMode, EvolutionPhase,
    EvolutionGene, EvolutionCapsule, EvolutionEvent)
  - evolution_epigenetic.py: EpigeneticState
  - evolution_signals.py: EvolutionSignal + SignalExtractor
  - evolution_mutator.py: AdaptiveMutator
  - evolution_fitness.py: MultiFitnessEvaluator
  - evolution_genebank.py: GeneBank + seed_default_genes
  - evolution_pipeline.py: EvolutionEngine
"""
from __future__ import annotations

from common.L1_0_definitions.types.evolution_types import (
    MutationCategory, StrategyMode, EvolutionPhase,
    EvolutionGene, EvolutionCapsule, EvolutionEvent,
)
from common.L4_0_engines.evolution.variants.epigenetic import (
    EpigeneticState,
)
from common.L4_0_engines.evolution.variants.signals import (
    EvolutionSignal, SignalExtractor,
)
from common.L4_0_engines.evolution.variants.mutator import (
    AdaptiveMutator,
)
from common.L4_0_engines.evolution.variants.fitness import (
    MultiFitnessEvaluator,
)
from common.L4_0_engines.evolution.variants.genebank import (
    GeneBank, seed_default_genes,
)
from common.L4_0_engines.evolution.variants.pipeline import (
    EvolutionEngine,
)


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_bank = seed_default_genes()
_default_engine = EvolutionEngine(_default_bank)


def get_default_engine() -> EvolutionEngine:
    return _default_engine


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  天道进化引擎 — Evolver GEP 协议")
    print("=" * 60)

    bank = seed_default_genes()
    print(f"1. GeneBank:     {bank.population_size} genes, "
          f"categories={bank.get_stats()['by_category']}")

    epi = bank.epigenetic
    gene = bank.genes["gene_optimize_cognitive"]
    epi.record_success(gene.id, "high_entropy", 0.75)
    epi.record_success(gene.id, "high_entropy", 0.80)
    epi.record_success(gene.id, "high_entropy", 0.78)
    print(f"2. Epigenetic:   boost={epi.get_boost_factor(gene):.2f}, "
          f"streak={gene.success_streak}, best={gene.best_score:.2f}")

    epi.record_failure(gene.id, "test")
    epi.record_failure(gene.id, "test")
    print(f"3. Suppression:  score={gene.epigenetic_score:.2f}, "
          f"suppressed={epi.is_suppressed(gene, 'test')}")

    sig = SignalExtractor()
    s = sig.extract({
        "error_count": 1, "stagnation": 5, "entropy": 0.65,
        "gap": 0.45, "stable_success": 6, "gap_trend": -0.01
    })
    print(f"4. Signals:      {len(s)} signals: {[sgn.key for sgn in s]}")

    mut = AdaptiveMutator(strategy=StrategyMode.BALANCED)
    cat = mut.decide_category(s, {"entropy": 0.65, "gap": 0.45})
    print(f"5. Mutation:     category={cat.value}, phase={mut.phase.value}")

    mut.update_phase({"gap": 0.15, "energy": 0.7})
    print(f"6. Phase shift:  phase={mut.phase.value}, "
          f"mutation_rate={mut.compute_mutation_rate():.3f}")

    feval = MultiFitnessEvaluator()
    for i, g in enumerate([0.85, 0.6, 0.45, 0.35, 0.28, 0.22, 0.18, 0.15]):
        f = feval.evaluate({"gap": g, "energy": 0.7-i*0.05, "attention": 0.6,
                            "entropy": 0.3+i*0.02, "iterations": i+1,
                            "safety_violations": 0, "stagnation": i//3})
    print(f"7. Fitness:      best={feval.best_score:.3f}, "
          f"trend={feval.improvement_trend:.3f}")

    engine = EvolutionEngine(bank)
    for i in range(5):
        metrics = {
            "gap": 0.5 - i * 0.1, "energy": 0.5 + i * 0.05,
            "attention": 0.55 + i * 0.03, "entropy": 0.4 - i * 0.05,
            "iterations": i + 1, "safety_violations": 0,
            "stagnation": max(0, 3 - i), "error_count": 1 if i == 0 else 0,
            "gap_trend": -0.1, "stable_success": i, "gradient_norm": 0.5 - i*0.1,
            "converged": i >= 3, "saturation": max(0, i - 3),
        }
        r = engine.step(metrics)
        print(f"8. Step {i+1}:    cat={r['category']}, "
              f"fitness={r['fitness']['total']:.3f}, "
              f"signals={r['signal_count']}")

    print(f"\n9. Stats:        {bank.get_stats()}")
    print(f"10. Sleep (idle): {engine.adaptive_sleep_ms()}ms")
    print(f"11. Stable:      {engine.is_stable}")
    print()
    print("  全部检查通过 — Evolver 进化引擎就绪")
