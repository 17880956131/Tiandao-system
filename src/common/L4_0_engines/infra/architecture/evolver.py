# -*- coding: utf-8 -*-
"""
架构演化引擎 — 读取架构配置 → 变异 → 沙盒验证 → 评分 → 选优
==============================================================

RSI (递归自我改进) 的核心引擎:
  1. 加载当前 layer5_engines.yaml
  2. 生成 N 个变异体 (population_size)
  3. 每个变异体在沙盒中验证 (SandboxModuleValidator)
  4. 评分 (成功率 + 新颖度 + 紧凑度)
  5. 选优 (top-K 进入下一代)
  6. 迭代 (max_generations)
  7. 导出最佳配置

变异操作:
  - ADD:     从模块注册表中随机选择一个模块，插入到对应层
  - REMOVE:  删除一个非核心模块
  - SWAP:    交换同层两个模块的位置
  - TUNE:    调整 args 或 lr_scale
  - REWIRE:  调整层间连接

用法:
  evolver = ArchitectureEvolver(population_size=20)
  evolver.initialize()
  for gen in range(10):
      evolver.evolve_generation()
  best = evolver.best()
  evolver.export_best("configs/layers/_model_architecture_candidate.yaml")
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import copy
import logging
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

from common.L4_0_engines.infra.recovery.failure.rescue.buffer import FailureRescueBuffer
from ._types import Individual

logger = logging.getLogger(__name__)


class ArchitectureEvolver(BaseModule):
    """架构演化引擎 — 配置驱动模块组合自进化"""

    def __init__(self, config_path: str = None,
                 population_size: int = 20, top_k: int = 5,
                 max_generations: int = 10,
                 enable_bdr: bool = True):
        if config_path is None:
            try:
                from common.L3_0_base.config.config_router import get_config_path
                config_path = get_config_path("layer5_engines", required=False) \
                    or "configs/model/layers/layer5_engines.yaml"
            except Exception as e:
                logger.debug("__init__ 执行失败: %s", e)
                config_path = "configs/model/layers/layer5_engines.yaml"
        self._config_path = config_path
        self._population_size = population_size
        self._top_k = top_k
        self._max_generations = max_generations

        self._original: Dict[str, Any] = {}
        self._population: List[Individual] = []
        self._generation = 0
        self._best: Optional[Individual] = None
        self._hall_of_fame: List[Individual] = []
        self._seen_fingerprints: Set[str] = set()

        # BDR 失败救援缓冲 (对标 MusaCoder Buffered Dynamic Retry)
        self._rescue_buffer = None
        if enable_bdr:
            self._rescue_buffer = FailureRescueBuffer(max_size=50, p_retry=0.15)

        # 评分权重
        self._w_validity = 0.5     # 模块可实例化率
        self._w_novelty = 0.2      # 新颖度（与原配置的差异）
        self._w_compactness = 0.15 # 紧凑度（模块数适中）
        self._w_diversity = 0.15   # 层间多样性

        # 变异概率
        self._p_add = 0.20
        self._p_remove = 0.15
        self._p_swap = 0.20
        self._p_tune = 0.30
        self._p_rewire = 0.15

        # 核心模块（不可删除）
        self._core_modules: Set[str] = set()

    def initialize(self) -> Individual:
        """加载原始配置作为种子个体"""
        self._original = _load_yaml(self._config_path)
        self._core_modules = self._extract_core_modules()
        logger.info("ArchEvolver: 载入 %d 层 %d 模块",
                    len(self._get_layers()), self._count_modules())

        self._population = [self._original_to_individual()]
        self._generation = 0
        self._best = self._population[0]
        return self._population[0]

    def evolve_generation(self,
                          validator=None) -> List[Individual]:
        """演化一代: 变异 → 验证 → 评分 → 选优

        Args:
            validator: SandboxModuleValidator 实例（可选），不传入时跳过沙盒验证
        """
        self._generation += 1

        # 1. 生成子代（变异 + 交叉）
        offspring = []
        while len(offspring) < self._population_size:
            parent = self._select_parent()
            child_config = self._mutate(parent.config)
            child = Individual(
                config=child_config,
                generation=self._generation,
                mutation_history=list(parent.mutation_history),
            )

            fp = child.fingerprint()
            if fp in self._seen_fingerprints:
                continue
            self._seen_fingerprints.add(fp)
            offspring.append(child)

        # 2. 沙盒验证
        for ind in offspring:
            if validator is not None:
                ind.validation_result = validator.test_full_architecture(ind.config)

        # 3. 评分
        for ind in offspring:
            ind.score = self._score(ind)

        # 3.5 BDR 失败救援 — 对标 MusaCoder Buffered Dynamic Retry
        if self._rescue_buffer is not None:
            # 将低分子代加入救援缓冲
            for ind in offspring:
                if ind.score < 0.3 and ind.validation_result:
                    self._rescue_buffer.add_failure(
                        ind.config,
                        score=ind.score,
                        reason="Low score",
                        diagnosis=ind.validation_result.get("diagnosis", "unknown"),
                    )
            # 尝试救援已有失败样本
            rescued = self._rescue_buffer.retry_and_rescue(self, validator)
            for rescued_config, rescued_score in rescued:
                rescued_ind = Individual(
                    config=rescued_config,
                    generation=self._generation,
                    mutation_history=["BDR_RESCUED"],
                )
                rescued_ind.score = rescued_score
                offspring.append(rescued_ind)  # 加入当前代
            if rescued:
                logger.info("ArchEvolver gen=%d BDR rescued=%d", self._generation, len(rescued))

        # 4. 选优
        combined = list(self._population) + offspring
        combined.sort(key=lambda x: x.score, reverse=True)
        self._population = combined[:self._top_k * 2]  # top-2K 进下一代

        # 5. 更新名人堂
        for ind in self._population:
            if not self._best or ind.score > self._best.score:
                self._best = ind
        self._hall_of_fame.append(self._best)

        logger.info("ArchEvolver gen=%d pop=%d best_score=%.4f",
                    self._generation, len(offspring), self._best.score)

        return offspring

    def best(self) -> Optional[Individual]:
        return self._best

    def export_best(self, path: str):
        """导出最优配置到文件"""
        if not self._best:
            return
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self._best.config, f, allow_unicode=True, default_flow_style=False,
                      sort_keys=False)
        logger.info("ArchEvolver: 最优配置导出到 %s (score=%.4f)", path, self._best.score)

    # ═══════════════════════════════════════════════════
    #  变异操作
    # ═══════════════════════════════════════════════════

    def _mutate(self, config: Dict) -> Dict:
        """随机变异"""
        mutated = copy.deepcopy(config)
        r = hash(str(time.time_ns())) % 1000 / 1000.0

        ops = []
        if r < self._p_add:
            self._mutate_add(mutated)
            ops.append("ADD")
        r = hash(str(r)) % 1000 / 1000.0
        if r < self._p_remove:
            self._mutate_remove(mutated)
            ops.append("REMOVE")
        r = hash(str(r)) % 1000 / 1000.0
        if r < self._p_swap:
            self._mutate_swap(mutated)
            ops.append("SWAP")
        r = hash(str(r)) % 1000 / 1000.0
        if r < self._p_tune:
            self._mutate_tune(mutated)
            ops.append("TUNE")
        r = hash(str(r)) % 1000 / 1000.0
        if r < self._p_rewire:
            self._mutate_rewire(mutated)
            ops.append("REWIRE")

        if not ops:
            self._mutate_tune(mutated)  # 至少要有一个变异

        return mutated

    def _mutate_add(self, config: Dict):
        """从同层随机复制一个模块（模拟新增）"""
        layers = self._get_layers_from_config(config)
        if not layers:
            return
        layer_def = layers[hash(str(time.time_ns())) % len(layers)]
        modules = layer_def.get("modules", [])
        if len(modules) < 2 or len(modules) > 20:
            return
        # 随机复制一个模块
        src = copy.deepcopy(modules[hash(str(time.time_ns())) % len(modules)])
        src["name"] = f"{src.get('name', 'module')}_evo_{self._generation}"
        src["trainable"] = True
        src["lr_scale"] = round(src.get("lr_scale", 0.5) * 0.8, 3)
        modules.append(src)

    def _mutate_remove(self, config: Dict):
        """随机删除一个非核心模块"""
        layers = self._get_layers_from_config(config)
        for _ in range(3):
            layer_def = layers[hash(str(time.time_ns())) % len(layers)]
            modules = layer_def.get("modules", [])
            if len(modules) <= 1:
                continue
            idx = hash(str(time.time_ns())) % len(modules)
            if modules[idx].get("name", "") in self._core_modules:
                continue
            modules.pop(idx)
            return

    def _mutate_swap(self, config: Dict):
        """交换同层两个模块位置"""
        layers = self._get_layers_from_config(config)
        layer_def = layers[hash(str(time.time_ns())) % len(layers)]
        modules = layer_def.get("modules", [])
        if len(modules) < 2:
            return
        i, j = hash(str(time.time_ns())) % len(modules), hash(str(time.time_ns())) % len(modules)
        if i == j:
            return
        modules[i], modules[j] = modules[j], modules[i]

    def _mutate_tune(self, config: Dict):
        """微调 args 或 lr_scale"""
        layers = self._get_layers_from_config(config)
        for _ in range(max(1, len(layers) // 2)):
            layer_def = layers[hash(str(time.time_ns())) % len(layers)]
            modules = layer_def.get("modules", [])
            if not modules:
                continue
            mod = modules[hash(str(time.time_ns())) % len(modules)]
            if mod.get("lr_scale"):
                mod["lr_scale"] = round(max(0.05, min(2.0,
                    mod["lr_scale"] * (0.8 + 0.4 * (hash(str(time.time_ns())) % 100) / 100)
                )), 3)
            if mod.get("trainable", False):
                mod["trainable"] = hash(str(time.time_ns())) % 10 > 1  # 80% 保持 trainable

    def _mutate_rewire(self, config: Dict):
        """调整层间连接权重（如果有 connections 节）"""
        connections = config.get("connections", [])
        if not connections:
            return
        conn = connections[hash(str(time.time_ns())) % len(connections)]
        old_w = conn.get("weight", 1.0)
        conn["weight"] = round(max(0.1, min(2.0,
            old_w * (0.7 + 0.6 * (hash(str(time.time_ns())) % 100) / 100)
        )), 3)

    # ═══════════════════════════════════════════════════
    #  评分
    # ═══════════════════════════════════════════════════

    def _score(self, ind: Individual) -> float:
        """评分: 有效性 + 新颖度 + 紧凑度 + 多样性 + PrimeEcho首轮锚定

        PrimeEcho (对标 MusaCoder):
          防止 reward hacking — 不能通过多次重试刷分。
          score = 0.7 * current_score + 0.3 * first_attempt_score
          如果是个体的第一次评估 (generation==1)，则全用当前分数。
        """
        validity = self._score_validity(ind)
        novelty = self._score_novelty(ind)
        compactness = self._score_compactness(ind)
        diversity = self._score_diversity(ind)

        current = (
            self._w_validity * validity
            + self._w_novelty * novelty
            + self._w_compactness * compactness
            + self._w_diversity * diversity
        )

        # PrimeEcho 首轮锚定
        first_attempt = getattr(ind, "_first_attempt_score", None)
        if first_attempt is not None and ind.generation > 1:
            # 0.7 * 当前 + 0.3 * 首轮 — 对标 PrimeEcho
            current = 0.7 * current + 0.3 * first_attempt
        else:
            # 第一次评估 — 记录首轮分数
            ind._first_attempt_score = current

        return current

    def _score_validity(self, ind: Individual) -> float:
        """有效性: 沙盒验证成功率"""
        vr = ind.validation_result
        if vr is None:
            return 0.5  # 未验证，默认中等
        return vr.get("overall_score", 0.0)

    def _score_novelty(self, ind: Individual) -> float:
        """新颖度: 与原始配置的差异"""
        n_modules = self._count_modules(ind.config)
        n_orig = self._count_modules(self._original)
        diff = abs(n_modules - n_orig)
        return min(1.0, diff / max(n_orig, 1))

    def _score_compactness(self, ind: Individual) -> float:
        """紧凑度: 模块数在合理范围（5-15/层）"""
        n_modules = self._count_modules(ind.config)
        n_layers = max(len(self._get_layers()), 1)
        avg_per_layer = n_modules / n_layers
        if 5 <= avg_per_layer <= 15:
            return 1.0
        if avg_per_layer < 3:
            return 0.2
        return max(0.1, 1.0 - abs(avg_per_layer - 10) / 20)

    def _score_diversity(self, ind: Individual) -> float:
        """多样性: 各层模块数不应差异过大"""
        layers = self._get_layers_from_config(ind.config)
        counts = [len(l.get("modules", [])) for l in layers]
        if len(counts) <= 1:
            return 0.5
        mean = sum(counts) / len(counts)
        std = (sum((c - mean) ** 2 for c in counts) / len(counts)) ** 0.5
        return max(0.1, 1.0 - std / max(mean, 1))

    # ═══════════════════════════════════════════════════
    #  遗传算法辅助
    # ═══════════════════════════════════════════════════

    def _select_parent(self) -> Individual:
        """轮盘赌选择（按评分加权）"""
        if not self._population:
            return Individual(config=copy.deepcopy(self._original))
        scores = [max(0.01, ind.score) for ind in self._population]
        total = sum(scores)
        r = (hash(str(time.time_ns())) % 10000) / 10000.0 * total
        cum = 0.0
        for i, s in enumerate(scores):
            cum += s
            if cum >= r:
                return self._population[i]
        return self._population[-1]

    def _original_to_individual(self) -> Individual:
        ind = Individual(config=copy.deepcopy(self._original))
        ind.individual_id = ind.fingerprint()
        self._seen_fingerprints.add(ind.individual_id)
        return ind

    # ═══════════════════════════════════════════════════
    #  配置辅助
    # ═══════════════════════════════════════════════════

    def _get_layers(self) -> List[Dict]:
        return self._get_layers_from_config(self._original)

    def _get_layers_from_config(self, config: Dict) -> List[Dict]:
        model = config.get("model", config)
        return model.get("layers", [])

    def _count_modules(self, config: Optional[Dict] = None) -> int:
        config = config or self._original
        layers = self._get_layers_from_config(config)
        return sum(len(l.get("modules", [])) for l in layers)

    def _extract_core_modules(self) -> Set[str]:
        """提取核心模块名（不可删除）"""
        core = set()
        layers = self._get_layers()
        for layer_def in layers:
            if layer_def.get("is_main_model"):
                continue
            modules = layer_def.get("modules", [])
            for mod in modules:
                if mod.get("is_main_model", False):
                    core.add(mod.get("name", ""))
        # 最小保护: 每层保留第一个模块
        for layer_def in layers:
            modules = layer_def.get("modules", [])
            if len(modules) > 0:
                core.add(modules[0].get("name", ""))
        return core

    def get_statistics(self) -> Dict[str, Any]:
        stats = {
            "generation": self._generation,
            "population": len(self._population),
            "best_score": self._best.score if self._best else 0.0,
            "original_modules": self._count_modules(),
            "best_modules": self._count_modules(self._best.config) if self._best else 0,
            "hall_of_fame_size": len(self._hall_of_fame),
            "seen_fingerprints": len(self._seen_fingerprints),
        }
        if self._rescue_buffer:
            stats["bdr"] = self._rescue_buffer.get_statistics()
        return stats


def _load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


__all__ = ["ArchitectureEvolver", "Individual"]
