# -*- coding: utf-8 -*-
"""[P816] 目标参数进化搜索器（P814 方案生产化——可调用机制，kill switch 默认关）

背景（P814 设计 / P815 前置）：
  第一步（utility target）已落地：目标函数取值由效用信号驱动。
  本线 = 第二步阶段三：把动态目标的标量权重本身当作可进化基因，接 GenePool
  做目标参数进化搜索。基因 g=(β, γ, δ, w_main)：
      β∈[0,1.0]   utility 权重      ← dynamic_target.utility_beta（P811 占位=0）
      γ∈[0,0.5]   curiosity 权重    ← dynamic_target.curiosity_gamma（P810=0）
      δ∈[0,0.3]   reflection 权重   ← dynamic_target.reflection_delta（P811 占位=0）
      w_main∈[0.5,2.0] 主 recon loss 权重（1.0=基线）← generation_loss_weights 行

  fitness = - held_out_recon_mse - λ_div·max(0, final_train_loss - L_div_thresh)
    （更高 fitness=更好；held-out 泛化主信号，发散惩罚防训练爆炸）
  选择：elitism top-1（保留当代最优）；其余 pop-1 后代靠有界变异/标量交叉探索。

[P823 模因层语义澄清——重要] 命名约定 vs 实际语义：
  本文件沿用 "gene / GenePool / 变异 / 交叉" 这套进化计算工程术语（P814 起的工程惯例，
  不重命名以避免大面积改动——P823 用户拍板方案1），但**本线进化的对象不是模型本体**：
    · 模因层（meme，本线进化对象）：β/γ/δ/w_main —— 是"指导训练往哪走"的目标信条
      （utility/curiosity/reflection/主 recon loss 的权重配比），属可在世代间遗传搜索的
      高层策略参数。
    · 基因层（model gene，本线**不经**遗传算子操作）：模型的架构与权重。本搜索器不
      mutate/crossover 任何模型张量权重——extract_gene/inject_gene 那套张量算子是另一条
      未在本接线启用的通路。
    · 表型（phenotype）：由训练产生、随 w_main/γ 等目标信条不同而训练出来的模型本体。
      遗传算子只动"目标信条"，模型本体由训练产生、不作父代杂交。
  一句话：本线进化的是"训什么"（模因），不是"模型本身"（基因/表型）。

接入点（与现有世代机制衔接——P814 §2.4）：
  当代赢家基因 → build_target_vector_metadata() 产出扁平 float dict →
  TrainingGenerationStack.push_training_generation(metadata={"p807_target_vector": vec})，
  与 P807 已落盘的目标向量记录机制完全对齐；target_vector_distance() 自然可算
  世代间目标跃迁。本搜索器不自动挂进训练主循环——是"可调用机制"，实际运行
  待 boot + 拍板（生产不实施，见诚实边界）。

kill switch：enabled=False（默认）→ 当前最佳基因恒为基线（全默认值），
  get_current_target_vector() 返回空 dict（=P807 缺省行，权重 1.0），生产行为零变化。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from systems.evolution_community.gene_pool import GenePool, GeneEntry

logger = logging.getLogger("tianqun.target_param_evolution")

# 基因边界默认值（P814 §2.1——拍板可调；此处为内置缺省，配置可覆盖）
DEFAULT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "beta": (0.0, 1.0),
    "gamma": (0.0, 0.5),
    "delta": (0.0, 0.3),
    "w_main": (0.5, 2.0),
}

# 基线基因（=P807/P810/P811 现状：γ=0 kill switch、β/δ 占位 0、w_main=1.0）
BASELINE_GENE: Dict[str, float] = {
    "beta": 0.0,
    "gamma": 0.0,
    "delta": 0.0,
    "w_main": 1.0,
}


class TargetParamEvolutionSearcher:
    """目标参数进化搜索器——对 (β,γ,δ,w_main) 做有界遗传搜索。

    [P823] 被进化的 (β,γ,δ,w_main) 是模因层目标信条（见模块 docstring 三层语义）；
    本类不 mutate/crossover 模型权重张量——"gene" 为工程泛称，非模型基因。

    生命周期（一次"拍板后手动调用"的搜索循环，非常驻训练线程）：
      1. initialize_population(base_gene)   —— pop 个候选，首个体锚定当前配置
      2. 对每代每个候选：外部跑固定步数训练，回报 (held_out_recon_mse, final_train_loss)
      3. set_fitness(gene, ...)             —— 写 fitness（P297：本类不含训练/优化器）
      4. select_and_evolve()                —— elitism top-1 + 变异/交叉产生下一代
      5. build_target_vector_metadata()    —— 当代赢家 → p807_target_vector dict
      6. push_to_generation_stack(...)      —— 把目标向量写进世代栈 metadata

    本类只做"选择/变异/交叉/fitness 记账"，不跑训练、不建优化器（P145/P297 合规）。
    """

    def __init__(self,
                 enabled: bool = False,
                 pop_size: int = 4,
                 mutation_step: float = 0.15,
                 lambda_div: float = 1.0,
                 div_thresh: float = 1.0,
                 bounds: Optional[Dict[str, Tuple[float, float]]] = None,
                 seed: Optional[int] = None):
        # kill switch：默认 False——未启用时 current_target_vector 恒空（零回归）
        self.enabled = bool(enabled)
        self.pop_size = max(2, int(pop_size))
        self.mutation_step = float(mutation_step)
        self.lambda_div = float(lambda_div)
        self.div_thresh = float(div_thresh)
        self.bounds = dict(bounds) if bounds else dict(DEFAULT_BOUNDS)
        self._seed = seed
        self._rng = None
        if seed is not None:
            try:
                import numpy as _np
                self._rng = _np.random.default_rng(seed)
            except Exception:  # noqa: BLE001 — numpy 不可用退回标准库
                self._rng = None
        self._pool = GenePool(pool_size=max(32, self.pop_size * 8))
        self._generation = 0
        self._current_ids: List[str] = []
        self._best: Optional[GeneEntry] = None

    # ── fitness 定义 ─────────────────────────────────────────────────────

    def fitness_from(self, held_out_recon_mse: float,
                     final_train_loss: float) -> float:
        """fitness = -held_out_recon_mse - λ_div·max(0, final_loss - L_div_thresh)。

        更高 fitness=更好。held-out recon 越低越好；末期 loss 超阈值加发散惩罚。
        """
        div_penalty = self.lambda_div * max(0.0, float(final_train_loss) - self.div_thresh)
        return -float(held_out_recon_mse) - div_penalty

    # ── 种群初始化 / 记账 / 进化 ──────────────────────────────────────────

    def initialize_population(self,
                              base_gene: Optional[Dict[str, float]] = None
                              ) -> List[GeneEntry]:
        """初始化 pop_size 个候选：首个体锚定 base_gene（默认=基线现状），其余边界均匀采样。

        kill switch 关 → 不建群，返回空（调用方按基线处理）。
        """
        if not self.enabled:
            return []
        base = dict(base_gene) if base_gene else dict(BASELINE_GENE)
        # 锚定到边界内（配置值可能越界——clip 后作首个体）
        base = {k: self._clip(k, base.get(k, d)) for k, d in BASELINE_GENE.items()}
        genes: List[GeneEntry] = []
        # 首个体 = 基线锚点（保持连续性——不与现状割裂）
        anchor = GeneEntry(
            instance_id=f"target_gene_gen0_0",
            generation=0, fitness=0.0, parameters=dict(base),
            metadata={"source": "init_anchor"},
        )
        self._pool._genes[anchor.instance_id] = anchor
        genes.append(anchor)
        # 其余 pop-1 个边界均匀采样
        for i in range(1, self.pop_size):
            samp = {k: self._sample(k) for k in BASELINE_GENE}
            g = GeneEntry(
                instance_id=f"target_gene_gen0_{i}",
                generation=0, fitness=0.0, parameters=samp,
                metadata={"source": "init_random"},
            )
            self._pool._genes[g.instance_id] = g
            genes.append(g)
        self._current_ids = [g.instance_id for g in genes]
        self._generation = 0
        return genes

    def _sample(self, name: str) -> float:
        lo, hi = self.bounds[name]
        if self._rng is not None:
            return float(self._rng.uniform(lo, hi))
        import random
        return random.uniform(lo, hi)

    def _clip(self, name: str, v: float) -> float:
        lo, hi = self.bounds[name]
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = float(BASELINE_GENE[name])
        return min(float(hi), max(float(lo), v))

    def set_fitness(self, gene: GeneEntry, held_out_recon_mse: float,
                    final_train_loss: float) -> float:
        """为个体写 fitness（外部评估回报后调用）。返回写入的 fitness。"""
        fit = self.fitness_from(held_out_recon_mse, final_train_loss)
        gene.fitness = float(fit)
        gene.metadata["held_out_recon_mse"] = float(held_out_recon_mse)
        gene.metadata["final_train_loss"] = float(final_train_loss)
        return fit

    def current_population(self) -> List[GeneEntry]:
        return [self._pool.get_gene(i) for i in self._current_ids
                if self._pool.get_gene(i) is not None]

    def select_and_evolve(self) -> Optional[GeneEntry]:
        """elitism top-1 保留当代最优；从优胜者经有界变异/交叉产生 pop-1 后代。

        Returns:
            当代赢家（elitism）；无已评估个体 / kill switch 关 → None。
            后代即下一代 current_population()，_generation 自增。
        """
        if not self.enabled:
            return None
        pop = self.current_population()
        scored = [g for g in pop if g.fitness != 0.0 or g.metadata.get("held_out_recon_mse") is not None]
        # fitness=0.0 可能是合法评估结果——用 metadata 里的 held_out 判定是否已评分
        scored = [g for g in pop if g.metadata.get("held_out_recon_mse") is not None]
        if not scored:
            logger.debug("[P816] 无已评分个体，跳过进化")
            return None
        top = self._pool.get_top_genes(1)
        if not top:
            return None
        elitism = top[0]
        self._best = elitism
        # 下一代 = [elitism] + pop-1 后代
        next_ids = [elitism.instance_id]
        next_gen = self._generation + 1
        # 清理旧个体（保留 elitism——pop_size 内）
        for i in range(1, self.pop_size):
            child_id = f"target_gene_gen{next_gen}_{i}"
            # 2/3 概率变异（单亲本），1/3 概率与第二优交叉
            use_crossover = (len(scored) >= 2) and (
                (self._rng.random() < 0.33) if self._rng is not None
                else (__import__("random").random() < 0.33))
            child = None
            if use_crossover:
                runner_up = sorted(scored, key=lambda g: g.fitness, reverse=True)[1]
                child = self._pool.crossover_scalar_genes(
                    elitism, runner_up, child_id, self.bounds, rng=self._rng)
            if child is None:
                child = self._pool.mutate_scalar_gene(
                    elitism, self.bounds, self.mutation_step, rng=self._rng)
                child.instance_id = child_id
                child.parent_ids = [elitism.instance_id]
                self._pool._genes[child_id] = child
            next_ids.append(child_id)
        self._current_ids = next_ids
        self._generation = next_gen
        self._pool.advance_generation()
        return elitism

    # ── 赢家读出 / 接入世代栈 ─────────────────────────────────────────────

    def best_gene(self) -> Dict[str, float]:
        """当代赢家的标量参数；未运行/kill switch 关 → 基线基因（零回归）。"""
        if not self.enabled or self._best is None:
            return dict(BASELINE_GENE)
        return {k: float(self._best.parameters.get(k, BASELINE_GENE[k]))
                for k in BASELINE_GENE}

    def build_target_vector_metadata(self,
                                     gene: Optional[GeneEntry] = None
                                     ) -> Dict[str, float]:
        """赢家基因 → p807_target_vector 扁平 float dict（接世代栈接口契约）。

        与 TrainingGenerationStack.target_vector_distance() 读取的
        metadata["p807_target_vector"] 形状完全一致（扁平 float dict）。
        kill switch 关 / 未评分 → 空 dict（=P807 缺省行，权重 1.0，零回归）。
        """
        if not self.enabled:
            return {}
        src = gene if gene is not None else self._best
        if src is None or not isinstance(src.parameters, dict):
            return {}
        return {k: float(src.parameters.get(k, BASELINE_GENE[k]))
                for k in BASELINE_GENE}

    def push_to_generation_stack(self, tgs: Any, loss: float = 0.0,
                                 name: str = "target_evolution") -> int:
        """把当代赢家目标向量写进世代栈 metadata（接 P807 记录机制）。

        仅记录目标向量（metadata），不捕获权重——权重由既有
        checkpoint_persist_mixin.push_training_generation 主链路负责；本方法是
        进化搜索侧"把这一代赢家行留痕"的薄封装。任何异常降级返回 0（不阻断）。
        """
        if not self.enabled:
            return 0
        try:
            vec = self.build_target_vector_metadata()
            if not vec:
                return 0
            return int(tgs.push_training_generation(
                name=f"{name}_g{self._generation}",
                weights={"p816_target_vector_marker": float(vec.get("w_main", 1.0))},
                loss=float(loss),
                metadata={"source": "P816_target_param_evolution",
                          "generation": self._generation,
                          "p807_target_vector": vec}))
        except Exception as e:  # noqa: BLE001 — L8 降级
            logger.debug("[P816] 世代栈目标向量留痕降级: %s", e)
            return 0

    def activation_report(self) -> Dict[str, Any]:
        return {
            "module": "TargetParamEvolutionSearcher (P816)",
            "enabled": self.enabled,
            "pop_size": self.pop_size,
            "generation": self._generation,
            "bounds": {k: list(v) for k, v in self.bounds.items()},
            "best_gene": self.best_gene(),
            "best_fitness": (float(self._best.fitness) if self._best else None),
            "current_population": [
                {"id": g.instance_id, "fitness": g.fitness,
                 "params": dict(g.parameters) if isinstance(g.parameters, dict) else None,
                 "source": g.metadata.get("source")}
                for g in self.current_population()],
        }


__all__ = [
    "TargetParamEvolutionSearcher",
    "DEFAULT_BOUNDS",
    "BASELINE_GENE",
]
