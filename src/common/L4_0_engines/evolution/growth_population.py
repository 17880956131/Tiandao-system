# -*- coding: utf-8 -*-
"""SIOF 多脑区种群进化（方向3）— 复用 GeneticSystem + StableInheritanceSystem

把 P4/P5 的"单父 ±step"升级为**种群级进化**：
  - 变异/交叉：复用 `GeneticSystem.mutate_dna` / `crossover_dna`（DNA dict 格式）
  - 选择：复用 `StableInheritanceSystem.elite_selection` /
    `tournament_select_with_temp` / `temperature_schedule`（精英保留 + 锦标赛 + 退火）
  - 边界：每代用 `_absolute_bounds`（REGISTRY 绝对可调范围，缺失回退相对边界），
    写入 DNA 基因的 min/max，越界由 `_clamp_dna` 钳回绝对范围。

`BrainRegionGenome`(dataclass) 与 GeneticSystem 期望的 DNA dict 格式不同，
故本模块提供**适配层**（genome↔dna）；边界约束经 `_absolute_bounds` 保证
GeneticSystem.mutate_dna 的随机变异不越出合法范围。

设计来源：docs/design/自我递增优化框架设计专项.md §八/§九（P4 边界补充：种群复用）。
"""

from __future__ import annotations

import random
from typing import Any, Callable, Dict, List, Optional

from common.L1_0_definitions.types.evolution.growth_genome_types import (
    Gene,
    BrainRegionGenome,
)
from common.L4_0_engines.evolution.genetics.genetic_system import GeneticSystem
from common.L4_0_engines.evolution.stable.inheritance.system import (
    StableInheritanceSystem,
)
from common.L4_0_engines.evolution.growth_bounds import load_growth_policy
from common.L4_0_engines.evolution.growth_fitness import region_fitness


def _absolute_bounds(region_spec: Any, key: str, gene: Gene) -> tuple:
    """基因位点绝对边界：优先 `region_spec.tunable_params` 的 min/max（REGISTRY 声明的
    可调范围），缺失才回退相对边界（当前值的一半~两倍）。

    与 derive_bounds（相对当前值×系数 + 预算）不同：这里锚定"人工核定的绝对可调范围"
    （如 latent_dim 128~512），避免逐代变异时边界随当前值漂移（512→640→…越过 max）。
    """
    tunable = getattr(region_spec, "tunable_params", None) or {}
    spec = tunable.get(key)
    if isinstance(spec, dict) and "min" in spec and "max" in spec:
        return int(spec["min"]), int(spec["max"])
    return max(gene.value // 2, 1), max(gene.value * 2, gene.value + gene.step)


def genome_to_dna(
    genome: BrainRegionGenome,
    region_spec: Any = None,
    budget_params_m: float = 0.0,
    growth_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """BrainRegionGenome → GeneticSystem DNA dict（适配层）。

    每个基因位点的 min/max 取 `_absolute_bounds`（REGISTRY 绝对可调范围，缺失回退
    derive_bounds），写入 DNA 的 min/max——`GeneticSystem.mutate_dna` 的随机变异
    天然不越出合法范围（越界由 `_clamp_dna` 兜底钳回绝对范围）。
    """
    genes: List[Dict[str, Any]] = []
    for key, g in genome.gene_loci.items():
        lo, hi = _absolute_bounds(region_spec, key, g)
        genes.append({
            "name": key,
            "value": int(g.value),
            "type": "int",
            "min": int(lo),
            "max": int(hi),
            "step": int(g.step),
        })
    return {
        "id": f"{genome.region_id}_gen{genome.generation}",
        "type": "genome",
        "architecture_type": genome.region_id,
        "genes": genes,
        "generation": genome.generation,
    }


def dna_to_genome(
    dna: Dict[str, Any],
    region_id: str,
    generation: Optional[int] = None,
) -> BrainRegionGenome:
    """GeneticSystem DNA dict → BrainRegionGenome（适配层，逆变换）。"""
    loci: Dict[str, Gene] = {}
    for gene in dna.get("genes", []) or []:
        name = gene.get("name")
        if not name:
            continue
        loci[name] = Gene(
            key=name,
            value=int(gene.get("value", 1)),
            step=int(gene.get("step", 1)),
        )
    gen = generation if generation is not None else int(dna.get("generation", 0))
    return BrainRegionGenome(region_id=region_id, gene_loci=loci, generation=gen)


class PopulationEvolutionOrchestrator:
    """单脑区种群级进化闭环（方向3）：精英保留 + 锦标赛退火 + 变异/交叉。

    与 `SelfIncrementalOrchestrator`（单父 ±step）互补：这里维护一个
    `population_size` 的种群，逐代用遗传算子产生子代，按 fitness 截断保留，
    退火温度随世代下降（前期探索、后期利用）。
    """

    def __init__(
        self,
        region_spec: Any,
        budget_params_m: float,
        population_size: int = 6,
        policy: Optional[Dict[str, Any]] = None,
        fitness_fn: Optional[Callable[[BrainRegionGenome], float]] = None,
        audit_fn: Optional[Callable[[str, BrainRegionGenome], bool]] = None,
    ):
        self.region_spec = region_spec
        self.region_id = getattr(region_spec, "region_id", "unknown")
        self.budget_params_m = float(budget_params_m)
        self.population_size = max(2, int(population_size))
        self.policy = policy if policy is not None else load_growth_policy()
        self._fitness_fn = fitness_fn
        # 审计门（§十二）：接受新一代前审计最优个体，失败则保留上一代（不推进架构）
        self._audit_fn = audit_fn
        self.plateau = 0

        self.genetic = GeneticSystem()
        self.inheritance = StableInheritanceSystem()

        self.generation = 0
        self.history: List[Dict[str, Any]] = []

        # 初始种群：由 seed 基因组派生
        seed = self._seed_genome()
        self.population: List[Dict[str, Any]] = [
            genome_to_dna(self._mutate_seed(seed, i), self.region_spec,
                          self.budget_params_m, self._growth_cfg())
            for i in range(self.population_size)
        ]

    # ── 基因组构建 ──

    def _growth_cfg(self) -> Dict[str, Any]:
        return self.policy.get("growth", {}) or {}

    def _mutation_cfg(self) -> Dict[str, Any]:
        return self.policy.get("mutation", {}) or {}

    def _seed_genome(self) -> BrainRegionGenome:
        tunable = getattr(self.region_spec, "tunable_params", None) or {}
        loci = {
            k: Gene(key=k, value=int(v.get("current", v.get("min", 1))),
                    step=int(v.get("step", 1)))
            for k, v in tunable.items()
        }
        return BrainRegionGenome(region_id=self.region_id, gene_loci=loci)

    def _mutate_seed(self, genome: BrainRegionGenome, idx: int) -> BrainRegionGenome:
        """初代多样化：每个个体在绝对边界内按 step 偏移若干位点，避免种群同质。"""
        if idx == 0:
            return genome
        loci = {k: Gene(key=g.key, value=g.value, step=g.step)
                for k, g in genome.gene_loci.items()}
        for key, g in genome.gene_loci.items():
            if random.random() > 0.5:
                continue
            lo, hi = _absolute_bounds(self.region_spec, key, g)
            delta = random.choice([-2, -1, 1, 2]) * g.step
            loci[key] = Gene(key=key,
                             value=max(lo, min(hi, g.value + delta)),
                             step=g.step)
        return BrainRegionGenome(region_id=self.region_id, gene_loci=loci)

    # ── 适应度 ──

    def fitness(self, genome: BrainRegionGenome) -> float:
        if self._fitness_fn is not None:
            return float(self._fitness_fn(genome))
        return float(region_fitness(
            self.region_id, self._params_m(genome), self.budget_params_m, self.policy))

    def _dna_fitness(self, dna: Dict[str, Any]) -> float:
        return self.fitness(dna_to_genome(dna, self.region_id))

    def _params_m(self, genome: BrainRegionGenome) -> float:
        estimate = getattr(self.region_spec, "estimate_params", None)
        if estimate is None:
            return 0.0
        return float(estimate({k: g.value for k, g in genome.gene_loci.items()}))

    # ── 闭环步进 ──

    def step(self) -> Dict[str, Any]:
        """一代进化：精英保留 → 锦标赛选父 → 交叉/变异 → 评估 → 截断保留。"""
        fitnesses = [self._dna_fitness(d) for d in self.population]
        elite_ratio = min(0.5, max(1.0 / self.population_size, 0.2))
        elites = self.inheritance.elite_selection(self.population, fitnesses, elite_ratio)

        temp = self.inheritance.temperature_schedule(
            self.generation,
            float(self.policy.get("selection", {}).get("initial_temperature", 1.0)),
            float(self.policy.get("selection", {}).get("cooling_rate", 0.95)),
        )
        k = int(self.policy.get("selection", {}).get("tournament_k", 3))

        offspring: List[Dict[str, Any]] = list(elites)
        while len(offspring) < self.population_size:
            p1 = self.inheritance.tournament_select_with_temp(self.population, fitnesses, temp, k)
            p2 = self.inheritance.tournament_select_with_temp(self.population, fitnesses, temp, k)
            child = self.genetic.crossover_dna(p1, p2)
            child = self.genetic.mutate_dna(
                child, float(self._mutation_cfg().get("mutation_rate", 0.2)))
            # 约束：交叉/变异后按绝对边界复核，越界钳回 REGISTRY 绝对范围
            child = self._clamp_dna(child)
            child["generation"] = self.generation + 1
            offspring.append(child)

        # 评估并截断到种群规模（能者上庸者下）
        scored = [(d, self._dna_fitness(d)) for d in offspring]
        scored.sort(key=lambda x: x[1], reverse=True)

        prev_best = max(self._dna_fitness(d) for d in self.population)
        best_dna, best_fit = scored[0]

        # 审计门：接受新一代前审计最优个体（失败 → 保留上一代，记 plateau）
        audited = True
        if self._audit_fn is not None:
            audited = bool(self._audit_fn(
                self.region_id, dna_to_genome(best_dna, self.region_id)))
        if audited:
            self.population = [d for d, _ in scored[:self.population_size]]
            self.plateau = 0
        else:
            self.plateau += 1
            best_dna, best_fit = max(
                ((d, self._dna_fitness(d)) for d in self.population),
                key=lambda x: x[1])

        self.generation += 1
        report = {
            "region_id": self.region_id,
            "generation": self.generation,
            "best_fitness": float(best_fit),
            "mean_fitness": float(sum(f for _, f in scored) / len(scored)),
            "temperature": float(temp),
            "population_size": len(self.population),
            "audited": audited,
            "plateau": self.plateau,
            "improved": bool(best_fit > prev_best),
            "best_config": {g["name"]: g["value"] for g in best_dna.get("genes", [])},
        }
        self.history.append(report)
        return report

    def _clamp_dna(self, dna: Dict[str, Any]) -> Dict[str, Any]:
        """按绝对边界复核每个基因，越界钳回 [lo, hi]（REGISTRY 声明的绝对可调范围）。

        `GeneticSystem.mutate_dna` 的 int 变异是 ±10% 随机整数（可能产生 640 等
        越过 max 的值）；此处用 `_absolute_bounds` 锚定绝对范围钳回，保证种群
        不越出合法边界。不强制 step 档位——latent_dim=424 这类连续值对模型同样合法。
        """
        for gene in dna.get("genes", []) or []:
            key = gene.get("name")
            if not key:
                continue
            g = Gene(key=key, value=int(gene.get("value", 1)),
                     step=int(gene.get("step", 1)))
            lo, hi = _absolute_bounds(self.region_spec, key, g)
            gene["value"] = int(max(lo, min(hi, g.value)))
            gene["min"], gene["max"] = int(lo), int(hi)
        return dna

    def best_genome(self) -> BrainRegionGenome:
        """返回当前种群最优个体（BrainRegionGenome）。"""
        best = max(self.population, key=self._dna_fitness)
        return dna_to_genome(best, self.region_id, generation=self.generation)


class WholeBrainPopulationOrchestrator:
    """全脑多脑区种群进化调度器（方向3）：每脑区独立种群、独立进化。"""

    def __init__(
        self,
        region_specs: List[Any],
        budgets: Dict[str, float],
        population_size: int = 6,
        policy: Optional[Dict[str, Any]] = None,
        fitness_fn: Optional[Callable[[BrainRegionGenome], float]] = None,
        audit_fn: Optional[Callable[[str, BrainRegionGenome], bool]] = None,
    ):
        self.policy = policy if policy is not None else load_growth_policy()
        self.regions: Dict[str, PopulationEvolutionOrchestrator] = {
            spec.region_id: PopulationEvolutionOrchestrator(
                spec, budgets.get(spec.region_id, 0.0), population_size,
                self.policy, fitness_fn, audit_fn,
            )
            for spec in region_specs
        }

    def step(self) -> Dict[str, Dict[str, Any]]:
        return {rid: orch.step() for rid, orch in self.regions.items()}


__all__ = [
    "genome_to_dna",
    "dna_to_genome",
    "PopulationEvolutionOrchestrator",
    "WholeBrainPopulationOrchestrator",
]
