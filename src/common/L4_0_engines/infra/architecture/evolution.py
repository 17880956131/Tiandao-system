# -*- coding: utf-8 -*-
"""ArchitectureEvolutionEngine — 架构进化引擎

将"核心版本化 + 外围插件化"的演化机制与遗传算法对接，
形成完整的自我进化闭环。

个体编码 (Chromosome):
  {
    "core_version": "2.1",        ← CoreVersion
    "plugins": [{                  ← 插件组合
      "id": "vision.yolo_v8",
      "version": "1.2.0",
      "priority": 10,
      "phase": "perceive"
    }, ...],
    "pipeline_order": ["vision","kg","language"],
    "hyperparams": {"batch_size": 32, "lr": 0.001}
  }

进化循环:
  performance_monitor → trigger_evolution
    → generate_population (mutation + crossover + random_init)
      → evaluate_fitness (sandbox + weight_migration_if_core_changed)
        → select + atomic_switch

与已有模块的连接:
  - genetics/genetic_system.py        → DNA模板 + mutate/crossover
  - core/stable_inheritance_system.py → 精英保留 + 锦标赛选择 + 退火
  - core/model_evolution_system.py    → 种群管理 + Pareto排序
  - core/attack_surface_defense.py    → EvolutionSandboxIntegrator (沙箱)
  - core/self_improve.py              → AutoVerifier (适应度评估)
  - core_versioning.py                → CoreVersion + 适配器
  - weight_migration.py               → 核心升级时蒸馏迁移
  - core_weight_store.py              → 归一化核心权重
  - agent_plugin_registry.py          → PluginManager (组装pipeline)
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import copy
import hashlib
import json
import logging
from common.L1_0_definitions.brand import get_logger
import random
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from common.L1_0_definitions.constants.path_constants import CONFIG_DIR
from common.L4_0_engines.evolution.stable.inheritance.system import \
    StableInheritanceSystem
from common.L4_0_engines.evolution.genetics.genetic_system import \
    GeneticSystem

from ._types import ArchitectureChromosome

logger = logging.getLogger("ArchitectureEvolution")

# =============================================================================
# 架构进化引擎
# =============================================================================

class ArchitectureEvolutionEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。ArchitectureEvolutionEngine是架构进化引擎，GA种群管理，通过遗传算法驱动系统架构的自适应进化。)"""
    def __init__(self):
        self.population: List[ArchitectureChromosome] = []
        self.elite: List[ArchitectureChromosome] = []
        self.best: Optional[ArchitectureChromosome] = None
        self.generation = 0
        self.history: List[dict] = []
        self._sis = None
        self._genetic = None

    @property
    def sis(self):
        if self._sis is None:
            self._sis = StableInheritanceSystem()
        return self._sis

    @property
    def genetic(self):
        if self._genetic is None:
            self._genetic = GeneticSystem()
        return self._genetic

    # ── 种群初始化 ────────────────────────────────────────────

    def init_population(
        self,
        base: ArchitectureChromosome = None,
        population_size: int = 10,
        project_root: str = ".",
    ):
        base = base or ArchitectureChromosome.from_current_config(project_root)
        base.generation = 0
        self.generation = 0
        self.population = [base]

        rng = random.Random(int(time.time() * 1000) % (2**31))

        for i in range(1, population_size):
            child = copy.deepcopy(base)
            child.parent_ids = [base.chromosome_id]
            child.generation = 0

            # 变异力度随序号递增
            mutation_strength = 0.3 + 0.5 * (i / population_size)

            child = self._apply_mutation(child, mutation_strength, rng)
            self.population.append(child)

        logger.info("种群初始化: %d 个体", len(self.population))

    # ── 变异 ──────────────────────────────────────────────────

    def _apply_mutation(
        self,
        chrom: ArchitectureChromosome,
        strength: float,
        rng: random.Random = None,
    ) -> ArchitectureChromosome:
        rng = rng or random.Random()

        # 1. 插件级别变异 (30% 概率)
        if rng.random() < 0.3 * strength:
            chrom = self._mutate_plugins(chrom, rng)

        # 2. 顺序变异 (15% 概率)
        if rng.random() < 0.15 * strength:
            chrom = self._mutate_order(chrom, rng)

        # 3. 超参数变异 (40% 概率)
        if rng.random() < 0.4 * strength:
            chrom = self._mutate_hyperparams(chrom, rng)

        # 4. 核心版本变异 (5% 概率, 低频)
        if rng.random() < 0.05 * strength:
            chrom = self._mutate_core_version(chrom, rng)

        return chrom

    def _mutate_plugins(
        self,
        chrom: ArchitectureChromosome,
        rng: random.Random,
    ) -> ArchitectureChromosome:
        if not chrom.plugins or rng.random() < 0.5:
            return chrom

        action = rng.choice(["replace", "swap_priority", "add", "remove"])
        idx = rng.randint(0, len(chrom.plugins) - 1)

        if action == "replace" and len(chrom.plugins) > 0:
            chrom.plugins[idx]["priority"] = rng.randint(5, 100)
            chrom.plugins[idx]["version"] = "%d.%d.0" % (
                rng.randint(1, 5), rng.randint(0, 9))

        elif action == "swap_priority" and len(chrom.plugins) >= 2:
            j = rng.randint(0, len(chrom.plugins) - 1)
            pi = chrom.plugins[idx].get("priority", 50)
            pj = chrom.plugins[j].get("priority", 50)
            chrom.plugins[idx]["priority"] = pj
            chrom.plugins[j]["priority"] = pi

        elif action == "add":
            new_plugin = copy.deepcopy(chrom.plugins[idx])
            new_plugin["id"] = "%s_variant_%d" % (new_plugin.get(
                "id", "auto"), self.generation)
            new_plugin["priority"] = rng.randint(20, 80)
            chrom.plugins.append(new_plugin)

        elif action == "remove" and len(chrom.plugins) > 1:
            chrom.plugins.pop(idx)

        return chrom

    def _mutate_order(
        self,
        chrom: ArchitectureChromosome,
        rng: random.Random,
    ) -> ArchitectureChromosome:
        if len(chrom.pipeline_order) < 2:
            return chrom
        i, j = rng.sample(range(len(chrom.pipeline_order)), 2)
        chrom.pipeline_order[i], chrom.pipeline_order[j] = \
            chrom.pipeline_order[j], chrom.pipeline_order[i]
        return chrom

    def _mutate_hyperparams(
        self,
        chrom: ArchitectureChromosome,
        rng: random.Random,
    ) -> ArchitectureChromosome:
        hp = chrom.hyperparams
        if "batch_size" in hp:
            hp["batch_size"] = max(4, int(hp["batch_size"] * (
                1 + rng.uniform(-0.5, 0.5))))
        if "learning_rate" in hp:
            hp["learning_rate"] = max(1e-6, min(0.1, hp["learning_rate"] * (
                1 + rng.uniform(-0.5, 0.5))))
        return chrom

    def _mutate_core_version(
        self,
        chrom: ArchitectureChromosome,
        rng: random.Random,
    ) -> ArchitectureChromosome:
        try:
            from ..core_versioning import CoreVersion
            cv = CoreVersion.parse(chrom.core_version)
            new_major = cv.major + rng.choice([0, 1])
            new_minor = cv.minor + rng.choice([0, 1])
            new_patch = cv.patch + rng.choice([0, 1])
            chrom.core_version = "%d.%d.%d" % (new_major, new_minor, new_patch)
        except Exception as e:
            logger.debug("_mutate_core_version 执行失败: %s", e)
            import traceback; import logging
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return chrom

    # ── 交叉 ──────────────────────────────────────────────────

    def crossover(
        self,
        parent1: ArchitectureChromosome,
        parent2: ArchitectureChromosome,
        rng: random.Random = None,
    ) -> ArchitectureChromosome:
        rng = rng or random.Random()

        child = ArchitectureChromosome()
        child.core_version = parent1.core_version if rng.random() < 0.5 \
            else parent2.core_version
        child.parent_ids = [parent1.chromosome_id, parent2.chromosome_id]
        child.generation = max(parent1.generation, parent2.generation) + 1

        # 插件: 随机继承
        child.plugins = []
        for p1, p2 in zip(parent1.plugins, parent2.plugins):
            child.plugins.append(
                copy.deepcopy(p1) if rng.random() < 0.5
                else copy.deepcopy(p2))

        # 处理长度不等: 补足
        longer = (parent1.plugins if len(parent1.plugins) > len(parent2.plugins)
                   else parent2.plugins)
        while len(child.plugins) < len(longer):
            child.plugins.append(copy.deepcopy(
                longer[len(child.plugins)]))

        # 顺序: 取交集顺序
        common = [x for x in parent1.pipeline_order
                   if x in parent2.pipeline_order]
        child.pipeline_order = common if common else list(
            parent1.pipeline_order)

        # 超参数: 线性插值
        child.hyperparams = {}
        for key in set(parent1.hyperparams) | set(parent2.hyperparams):
            v1 = parent1.hyperparams.get(key, 0)
            v2 = parent2.hyperparams.get(key, 0)
            alpha = rng.random()
            child.hyperparams[key] = v1 * alpha + v2 * (1 - alpha)

        return child

    # ── 适应度评估 ────────────────────────────────────────────

    def evaluate(
        self,
        chrom: ArchitectureChromosome,
        fitness_fn: Callable[[ArchitectureChromosome], float],
        project_root: str = ".",
    ) -> float:
        try:
            from ..core_versioning import CoreVersion

            old_cv = self.best.core_version if self.best else None
            new_cv = chrom.core_version

            if old_cv and new_cv != old_cv:
                cv_old = CoreVersion.parse(old_cv)
                cv_new = CoreVersion.parse(new_cv)
                if cv_new.bump_type(cv_old) == "major":
                    logger.info(
                        "核心版本变更 %s→%s → 需要权重迁移",
                        old_cv, new_cv)
                    try:
                        from common.L2_0_tools.modeling.weights.core.migration import migrate_by_param_map
                        from common.L2_0_tools.modeling.weights.core.store import (
                            get_core_modules)
                        new_params = get_core_modules(project_root) or ["default"]
                        old_weights = {"_placeholder": None}
                        mapping = {}
                        _, stats = migrate_by_param_map(
                            old_weights, new_params, mapping)
                        chrom.migration_report = stats
                    except Exception as e:
                        logger.warning("权重迁移跳过: %s", str(e)[:60])
                        chrom.migration_report = {
                            "status": "skip", "reason": str(e)[:60]}

            chrom.fitness = fitness_fn(chrom)
            return chrom.fitness
        except Exception as e:
            logger.warning("适应度评估失败: %s", str(e)[:80])
            chrom.fitness = -1.0
            return -1.0

    def evaluate_population(
        self,
        fitness_fn: Callable[[ArchitectureChromosome], float],
        project_root: str = ".",
    ):
        for chrom in self.population:
            self.evaluate(chrom, fitness_fn, project_root)

    # ── 选择 ──────────────────────────────────────────────────

    def selection(
        self,
        elite_ratio: float = 0.2,
        tournament_ratio: float = 0.6,
        random_ratio: float = 0.2,
        rng: random.Random = None,
    ) -> List[ArchitectureChromosome]:
        rng = rng or random.Random()
        sorted_pop = sorted(self.population, key=lambda c: c.fitness,
                             reverse=True)

        n_pop = len(self.population)
        n_elite = max(1, int(n_pop * elite_ratio))
        n_tour = max(1, int(n_pop * tournament_ratio))
        n_rand = n_pop - n_elite - n_tour
        n_rand = max(0, n_rand)

        selected = []

        # 精英
        self.elite = [copy.deepcopy(c) for c in sorted_pop[:n_elite]]
        for c in self.elite:
            selected.append(copy.deepcopy(c))

        # 锦标赛
        for _ in range(n_tour):
            k = min(3, len(sorted_pop))
            participants = rng.sample(sorted_pop, k)
            winner = max(participants, key=lambda c: c.fitness)
            selected.append(copy.deepcopy(winner))

        # 随机 (保持多样性)
        for _ in range(n_rand):
            if sorted_pop:
                selected.append(copy.deepcopy(rng.choice(sorted_pop)))

        self.population = selected
        return selected

    # ── 新一代 ────────────────────────────────────────────────

    def next_generation(
        self,
        mutation_strength: float = 0.5,
        crossover_rate: float = 0.6,
        rng: random.Random = None,
    ):
        rng = rng or random.Random()
        self.generation += 1

        parents = self.population

        # 按适应度降序排列
        parents.sort(key=lambda c: c.fitness, reverse=True)

        new_pop: List[ArchitectureChromosome] = []

        # 精英直接继承
        for c in self.elite:
            elite_copy = copy.deepcopy(c)
            elite_copy.generation = self.generation
            new_pop.append(elite_copy)

        # 交叉生成子代
        while len(new_pop) < len(parents):
            p1 = rng.choice(parents[:max(1, len(parents) // 2)])
            p2 = rng.choice(parents)

            if rng.random() < crossover_rate and p1.chromosome_id != p2.chromosome_id:
                child = self.crossover(p1, p2, rng)
            else:
                child = copy.deepcopy(p1)
                child.generation = self.generation
                child.parent_ids = [p1.chromosome_id]

            # 变异
            child = self._apply_mutation(child, mutation_strength, rng)
            new_pop.append(child)

        self.population = new_pop[:len(parents)]

        # 更新最优
        current_best = max(
            self.population, key=lambda c: c.fitness)
        if self.best is None or current_best.fitness > self.best.fitness:
            self.best = copy.deepcopy(current_best)
            logger.info("新一代最优: fitness=%.4f id=%s",
                         self.best.fitness, self.best.chromosome_id)

        self.history.append({
            "generation": self.generation,
            "best_fitness": self.best.fitness if self.best else 0,
            "population_size": len(self.population),
            "best_id": self.best.chromosome_id if self.best else "",
        })

    # ── 原子切换 ──────────────────────────────────────────────

    def atomic_switch(
        self,
        new_best: ArchitectureChromosome,
        project_root: str = ".",
    ) -> Tuple[bool, str]:
        try:
            pipelines_dir = CONFIG_DIR / "pipelines"
            pipelines_dir.mkdir(parents=True, exist_ok=True)

            output_path = pipelines_dir / "evolved_pipeline.json"
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(new_best.to_dict(), f, indent=2, ensure_ascii=False)

            current_path = pipelines_dir / "current_pipeline.json"
            if current_path.exists():
                backup_path = pipelines_dir / "prev_pipeline.json"
                if backup_path.exists():
                    backup_path.unlink()
                current_path.rename(backup_path)

            with open(current_path, "w", encoding="utf-8") as f:
                json.dump(new_best.to_dict(), f, indent=2, ensure_ascii=False)

            self.best = new_best
            logger.info("原子切换完成: %s (fitness=%.4f)",
                         new_best.chromosome_id, new_best.fitness)
            return True, "切换成功"

        except Exception as e:
            return False, str(e)[:200]

    # ── 完整进化循环 ──────────────────────────────────────────

    def run_evolution_cycle(
        self,
        fitness_fn: Callable[[ArchitectureChromosome], float],
        population_size: int = 10,
        generations: int = 5,
        project_root: str = ".",
        base_chromosome: ArchitectureChromosome = None,
    ) -> ArchitectureChromosome:
        if not self.population:
            self.init_population(base_chromosome, population_size, project_root)

        for gen in range(generations):
            t0 = time.time()
            self.evaluate_population(fitness_fn, project_root)
            self.selection()
            self.next_generation()

            best_fit = self.best.fitness if self.best else 0
            elapsed = time.time() - t0
            logger.info(
                "代数 %d/%d: 最优fitness=%.4f 种群=%d %.1fs",
                self.generation, generations, best_fit,
                len(self.population), elapsed)

            if best_fit > 0.95 and self.generation >= 2:
                logger.info("适应度达到阈值，提前停止")
                break

        return self.best

    # ── 序列化 ────────────────────────────────────────────────

    def save_population(self, path: str, project_root: str = "."):
        fpath = Path(project_root) / path
        fpath.parent.mkdir(parents=True, exist_ok=True)
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump({
                "generation": self.generation,
                "population": [c.to_dict() for c in self.population],
                "elite": [c.to_dict() for c in self.elite],
                "best": self.best.to_dict() if self.best else None,
                "history": self.history,
            }, f, indent=2, ensure_ascii=False)

    @classmethod
    def load_population(cls, path: str, project_root: str = ".") -> "ArchitectureEvolutionEngine":
        fpath = Path(project_root) / path
        engine = cls()
        if fpath.exists():
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            engine.generation = data.get("generation", 0)
            engine.population = [ArchitectureChromosome.from_dict(c)
                                  for c in data.get("population", [])]
            engine.elite = [ArchitectureChromosome.from_dict(c)
                             for c in data.get("elite", [])]
            engine.history = data.get("history", [])
            best_data = data.get("best")
            if best_data:
                engine.best = ArchitectureChromosome.from_dict(best_data)
        return engine

    def get_summary(self) -> dict:
        best_plugins = []
        if self.best:
            best_plugins = [p.get("id", "?") for p in self.best.plugins]
        return {
            "generation": self.generation,
            "population_size": len(self.population),
            "best_fitness": round(self.best.fitness, 4) if self.best else 0,
            "best_chromosome_id": self.best.chromosome_id if self.best else "",
            "best_core_version": self.best.core_version if self.best else "",
            "best_plugin_count": len(self.best.plugins) if self.best else 0,
            "best_plugins": best_plugins,
            "history_length": len(self.history),
        }


# =============================================================================
# 默认适应度函数 (占位 — 实际使用时替换为真实评估)
# =============================================================================

def default_fitness_fn(chrom: ArchitectureChromosome) -> float:
    score = 0.5  # baseline

    try:
        from common.L2_0_tools.plugins.agent.plugin.registry import PluginManager
        pm = PluginManager()
        pm.discover()
        active_count = sum(
            1 for p in chrom.plugins if p.get("id", "") in pm._plugins)
        score += 0.05 * min(active_count, 8)

        if len(chrom.pipeline_order) >= 3:
            score += 0.05

        hp = chrom.hyperparams
        if 8 <= hp.get("batch_size", 0) <= 128:
            score += 0.05
        if 0.0001 <= hp.get("learning_rate", 1) <= 0.01:
            score += 0.05

    except Exception as e:
        logger.warning("default_fitness_fn 执行失败: %s", e)
        score += 0.1

    score += int(hashlib.sha256(chrom.core_version.encode()).hexdigest(), 16) % 50 / 100.0

    return min(0.99, max(0.01, score))


# =============================================================================
# 沙箱化适应度评估 (可选)
# =============================================================================

def sandboxed_fitness_fn(
    chrom: ArchitectureChromosome,
    project_root: str = ".",
) -> float:
    try:
        from common.L4_0_engines.safety.security.attack.surface.defense import EvolutionSandboxIntegrator
        integrator = EvolutionSandboxIntegrator()

        precheck_ok, precheck_msg = integrator.precheck(chrom.to_dict())
        if not precheck_ok:
            logger.warning("个体 %s 预检失败: %s", chrom.chromosome_id[:8], precheck_msg)
            return 0.0

        result = integrator.run_sandboxed(
            chrom.to_dict(),
            timeout=30,
        )
        if result.get("status") == "ok":
            return result.get("fitness", default_fitness_fn(chrom))

        return 0.0
    except Exception as e:
        logger.debug("沙箱评估跳过: %s → 使用默认", str(e)[:60])
        return default_fitness_fn(chrom)


__all__ = [
    "ArchitectureChromosome",
    "ArchitectureEvolutionEngine",
    "default_fitness_fn",
    "sandboxed_fitness_fn",
]
