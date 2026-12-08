# -*- coding: utf-8 -*-
"""SIOF 元编排器（P4）— SelfIncrementalOrchestrator 最小闭环

把 P1（Gene/BrainRegionGenome）+ P2（derive_bounds）+ P3（region_fitness）串成
一个单脑区的自我递增闭环：测量 fitness → 变异（±step，边界约束）→ 评估 → 选择 → 收敛。

P4 边界（最小闭环，先串语言区单脑区跑通）：
  - 变异：单父 ±step（用 Gene.step + derive_bounds），不做交叉/锦标赛；
    GeneticSystem.mutate_dna/crossover_dna、StableInheritanceSystem.tournament_select_with_temp
    期望 DNA dict 格式，与本 genome dataclass 不同，需适配层，故留待 P5 多脑区种群复用。
  - 记忆（CognitiveWeightStack 世代快照）与审计门（train_infer_loop）在 P5 接入。

设计来源：docs/design/自我递增优化框架设计专项.md §十三。
"""

from __future__ import annotations

import random
from typing import Any, Callable, Dict, List, Optional

from common.L1_0_definitions.types.evolution.growth_genome_types import (
    Gene,
    BrainRegionGenome,
)
from common.L4_0_engines.evolution.growth_bounds import derive_bounds, load_growth_policy
from common.L4_0_engines.evolution.growth_fitness import region_fitness
from common.L2_0_tools.modeling.weights.cognitive_stack import CognitiveWeightStack


class SelfIncrementalOrchestrator:
    """每脑区独立基因组 + 效用/loss 混合驱动的自我递增闭环调度器（单脑区最小闭环）。"""

    def __init__(
        self,
        region_spec: Any,
        budget_params_m: float,
        policy: Optional[Dict[str, Any]] = None,
        fitness_fn: Optional[Callable[[BrainRegionGenome], float]] = None,
        audit_fn: Optional[Callable[[str, BrainRegionGenome], bool]] = None,
    ):
        self.region_spec = region_spec
        self.budget_params_m = float(budget_params_m)
        self.policy = policy if policy is not None else load_growth_policy()
        self._fitness_fn = fitness_fn
        self._audit_fn = audit_fn

        self.genome = self._build_genome(region_spec)
        self.saturated = False
        self.plateau = 0
        self.history = []  # [(generation, fitness), ...]

    # ── 基因组构建 ──

    def _build_genome(self, region_spec: Any) -> BrainRegionGenome:
        tunable = getattr(region_spec, "tunable_params", None) or {}
        gene_loci = {
            k: Gene(key=k, value=int(v.get("current", v.get("min", 1))),
                    step=int(v.get("step", 1)))
            for k, v in tunable.items()
        }
        return BrainRegionGenome(
            region_id=getattr(region_spec, "region_id", "unknown"),
            gene_loci=gene_loci,
        )

    # ── 度量 ──

    def _config(self, genome: BrainRegionGenome) -> Dict[str, int]:
        return {k: g.value for k, g in genome.gene_loci.items()}

    def _params_m(self, genome: BrainRegionGenome) -> float:
        estimate = getattr(self.region_spec, "estimate_params", None)
        if estimate is None:
            return 0.0
        return float(estimate(self._config(genome)))

    def fitness(self, genome: BrainRegionGenome) -> float:
        """fitness 计算（可注入自定义函数，缺省用 P3 region_fitness）。"""
        if self._fitness_fn is not None:
            return float(self._fitness_fn(genome))
        return float(region_fitness(
            self.region_spec.region_id, self._params_m(genome),
            self.budget_params_m, self.policy,
        ))

    # ── 变异 ──

    def _mutate(self, genome: BrainRegionGenome) -> Optional[BrainRegionGenome]:
        """随机挑 1~max_loci 个位点 ±step，用 derive_bounds 约束；无可变位点返回 None。"""
        growth_cfg = self.policy.get("growth", {}) or {}
        mutation_cfg = self.policy.get("mutation", {}) or {}
        max_loci = int(mutation_cfg.get("max_mutated_loci", 2))

        keys = list(genome.gene_loci.keys())
        random.shuffle(keys)
        n = min(max_loci, len(keys))

        new_loci = {k: Gene(key=g.key, value=g.value, step=g.step)
                    for k, g in genome.gene_loci.items()}
        changed = False
        for key in keys[:n]:
            g = genome.gene_loci[key]
            lo, hi = derive_bounds(g, self.region_spec, self.budget_params_m, growth_cfg)
            delta = g.step if random.random() < 0.5 else -g.step
            new_value = max(lo, min(hi, g.value + delta))
            if new_value != g.value:
                new_loci[key] = Gene(key=key, value=new_value, step=g.step)
                changed = True

        if not changed:
            return None
        return BrainRegionGenome(region_id=genome.region_id, gene_loci=new_loci,
                                 generation=genome.generation, parent_id=None)

    # ── 闭环步进 ──

    def step(self) -> Dict[str, Any]:
        """执行一次闭环：测量 → 变异 → 评估 → 选择 → 收敛判断。"""
        if self.saturated:
            return self._report(self.genome, accepted=False, fitness=self.fitness(self.genome))

        cur_fitness = self.fitness(self.genome)
        child = self._mutate(self.genome)

        accepted = False
        final_genome = self.genome
        final_fitness = cur_fitness

        if child is not None:
            child_fitness = self.fitness(child)
            delta = float(self.policy.get("convergence", {}).get("min_fitness_delta", 0.01))
            if child_fitness > cur_fitness + delta:
                # 审计门（P5）：接受增长前审计，失败则按"无改善"计数
                if self._audit_fn is not None and not self._audit_fn(self.genome.region_id, child):
                    self.plateau += 1
                else:
                    child.parent_id = f"{self.genome.region_id}:gen{self.genome.generation}"
                    child.generation = self.genome.generation + 1
                    self.genome = child
                    final_genome = child
                    final_fitness = child_fitness
                    self.plateau = 0
                    accepted = True
            else:
                self.plateau += 1
        else:
            self.plateau += 1

        if not accepted:
            plateau_max = int(self.policy.get("convergence", {}).get("plateau_generations", 3))
            if self.plateau >= plateau_max:
                self.saturated = True

        self.history.append((final_genome.generation, final_fitness))
        return self._report(final_genome, accepted=accepted, fitness=final_fitness)

    def _report(self, genome: BrainRegionGenome, accepted: bool, fitness: float) -> Dict[str, Any]:
        return {
            "region_id": genome.region_id,
            "generation": genome.generation,
            "accepted": accepted,
            "saturated": self.saturated,
            "plateau": self.plateau,
            "fitness": fitness,
            "config": self._config(genome),
        }


class WholeBrainGrowthOrchestrator:
    """全脑多脑区自我递增调度器（P5）：REGISTRY 9 区 + 世代快照 + 审计门。

    - 复用 SelfIncrementalOrchestrator（P4 单脑区闭环）管理每个脑区；
      审计门经 audit_fn 注入到每个单脑区 orchestrator 的 step() 内部。
    - 每脑区独立 CognitiveWeightStack 记录结构世代快照（P5 存结构配置，
      真实权重快照在 P6 接入）。
    """

    def __init__(
        self,
        region_specs: List[Any],
        budgets: Dict[str, float],
        policy: Optional[Dict[str, Any]] = None,
        fitness_fn: Optional[Callable[[BrainRegionGenome], float]] = None,
        audit_fn: Optional[Callable[[str, BrainRegionGenome], bool]] = None,
    ):
        self.policy = policy if policy is not None else load_growth_policy()
        self.regions = {
            spec.region_id: SelfIncrementalOrchestrator(
                spec, budgets.get(spec.region_id, 0.0), self.policy, fitness_fn, audit_fn,
            )
            for spec in region_specs
        }
        max_gens = int(self.policy.get("selection", {}).get("max_generations", 5))
        self.stacks = {
            rid: CognitiveWeightStack(max_generations=max_gens)
            for rid in self.regions
        }

    def step(self) -> Dict[str, Dict[str, Any]]:
        """遍历所有脑区各自闭环一步；接受增长则 push 结构世代快照。"""
        results = {}
        for rid, orch in self.regions.items():
            r = orch.step()
            if r.get("accepted"):
                self.stacks[rid].push(
                    weights=orch._config(orch.genome),
                    phase="structure_growth",
                    loss=-r["fitness"],
                    metadata={"type": "structure", "region": rid,
                              "generation": r["generation"]},
                )
            results[rid] = r
        return results


__all__ = ["SelfIncrementalOrchestrator", "WholeBrainGrowthOrchestrator"]
