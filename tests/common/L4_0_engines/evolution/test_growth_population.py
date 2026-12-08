# -*- coding: utf-8 -*-
"""SIOF 多脑区种群进化（方向3）— 适配层 + 种群闭环 + 复用 GeneticSystem/StableInheritance"""
import sys
import os

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "src"))

from common.L1_0_definitions.types.evolution.growth_genome_types import (
    Gene, BrainRegionGenome,
)
from common.L4_0_engines.evolution.growth_population import (
    genome_to_dna, dna_to_genome,
    PopulationEvolutionOrchestrator, WholeBrainPopulationOrchestrator,
)
from common.L4_0_engines.hardware.whole_brain_auto_scaling import (
    REGISTRY, VisualRegionSpec,
)


def _genome():
    return BrainRegionGenome(region_id="vision", gene_loci={
        "dim": Gene(key="dim", value=128, step=16),
        "steps": Gene(key="steps", value=16, step=2),
    })


def test_adapter_roundtrip():
    """genome→dna→genome 保持位点与值（含 derive_bounds 写入 min/max）。"""
    spec = VisualRegionSpec()
    dna = genome_to_dna(_genome(), spec, 100.0, {"growth_coef": 2.0, "shrink_ratio": 0.5})
    assert isinstance(dna.get("genes"), list) and len(dna["genes"]) == 2
    # 每个基因带 min/max（供 GeneticSystem.mutate_dna 约束）
    assert all("min" in g and "max" in g for g in dna["genes"])
    back = dna_to_genome(dna, "vision")
    assert back.gene_loci["dim"].value == 128
    assert back.gene_loci["steps"].value == 16


def test_population_evolves_and_improves():
    """种群进化：fitness 单调不降（精英保留），种群规模恒定，退火温度下降。"""
    spec = VisualRegionSpec()
    orch = PopulationEvolutionOrchestrator(
        spec, 100.0, population_size=6,
        fitness_fn=lambda g: sum(x.value for x in g.gene_loci.values()),
    )
    r1 = orch.step()
    r2 = orch.step()
    assert r1["population_size"] == 6 and r2["population_size"] == 6
    assert r2["best_fitness"] >= r1["best_fitness"]      # 精英保留 → 不退化
    assert r2["temperature"] < r1["temperature"]         # 退火降温
    # 最优个体可还原为 genome
    best = orch.best_genome()
    assert best.region_id == "vision" and len(best.gene_loci) == 2


def test_population_respects_bounds():
    """变异/交叉后每个基因值仍在 derive_bounds 推导区间内。"""
    spec = VisualRegionSpec()
    orch = PopulationEvolutionOrchestrator(
        spec, 100.0, population_size=5,
        fitness_fn=lambda g: sum(x.value for x in g.gene_loci.values()),
    )
    for _ in range(3):
        orch.step()
    for dna in orch.population:
        for gene in dna["genes"]:
            assert gene["min"] <= gene["value"] <= gene["max"]


def test_whole_brain_population_multi_region():
    """全脑多脑区种群：REGISTRY 9 区各自独立种群，各自进化一步。"""
    budgets = {s.region_id: 100.0 for s in REGISTRY}
    orch = WholeBrainPopulationOrchestrator(
        REGISTRY, budgets, population_size=4,
        fitness_fn=lambda g: sum(x.value for x in g.gene_loci.values()),
    )
    result = orch.step()
    assert len(result) == len(REGISTRY)
    assert all(r["generation"] == 1 for r in result.values())


def test_population_audit_gate_blocks_generation():
    """审计门：审计失败 → 保留上一代种群（不推进架构），记 plateau。"""
    spec = VisualRegionSpec()

    def _deny(_rid, _genome):
        return False

    orch = PopulationEvolutionOrchestrator(
        spec, 100.0, population_size=4,
        fitness_fn=lambda g: sum(x.value for x in g.gene_loci.values()),
        audit_fn=_deny,
    )
    before = [{g["name"]: g["value"] for g in d["genes"]} for d in orch.population]
    r = orch.step()
    assert r["audited"] is False and r["plateau"] == 1
    after = [{g["name"]: g["value"] for g in d["genes"]} for d in orch.population]
    assert before == after  # 审计失败 → 种群未推进
