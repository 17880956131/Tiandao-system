# -*- coding: utf-8 -*-
"""[P822] 目标参数进化驱动回路 Mixin（P816 搜索器接进生产 epoch 末闭环）

背景：P816 落地 ``TargetParamEvolutionSearcher``（可调用机制，kill switch 默认关）；
P819 把 ``target_evolution.enabled`` 翻真，但 src 无代码构造/调用搜索器——生产不热生效
（P819 最大缺口）。本 Mixin = 把"外部候选训练评估→set_fitness→select_and_evolve→
下一代基因"驱动回路接进 ``WholeBrainTrainingEngine`` 的 epoch 末
（``_persist_training_outputs`` 的 ``push_generation=True`` 分支）。

闭环节奏（每个 epoch = 一个候选评估；pop_size 个 epoch = 一次进化世代）：
  1. epoch 内：``_p822_active_gene()`` 返回当前候选基因 (β,γ,δ,w_main)
     - w_main 经 ``_apply_p807_generation_weight`` 缩放 total_loss（全局 loss 权重）
     - γ 经 ``_apply_p810_curiosity_term`` 覆盖 static ``curiosity_gamma``
  2. epoch 末（push_generation=True）：``_p822_on_epoch_end(final_loss)``
     - ``set_fitness(当前候选, held_out_recon_mse, final_train_loss)``
     - 候选索引 +1；pop_size 耗尽 → ``select_and_evolve()``（elitism top-1）
     - 边界防护：fitness 非有限 / loss 爆炸 → 自动停用搜索器，回退基线基因
     - 返回本代训练所用基因 dict（供世代栈 metadata ``p807_target_vector`` 记录）

kill switch：``target_evolution.enabled=false``（默认）→ 不构造搜索器，
``_p822_active_gene()`` 返回基线 ``{β:0, γ:0, δ:0, w_main:1.0}``，w_main 不缩放（=1.0）、
γ 返回 None（沿用 static ``curiosity_gamma``=0）——生产行为零变化。

诚实边界（不冒充）：
  - held_out_recon_mse 当前无独立验证集接线，以 epoch 末 train loss 作 proxy；
    待独立 held-out 就绪后替换（当前 fitness 信号≈-train_loss-发散罚，非真泛化）。
  - β/δ 当前无 loss 加项消费点（``dynamic_target.utility_beta`` / ``reflection_delta``
    为占位、src 零引用），基因 β/δ 只进目标向量记录，不改 loss；w_main/γ 是活的。
  - 进化状态为进程内内存态，boot 后重新 ``initialize_population``（锚定基线）。

[P823 模因层语义澄清] 本驱动回路"轮转/进化"的候选 (β,γ,δ,w_main) 是**模因层**目标信条
（指导训练的 loss 权重配比），**不是模型本体**。w_main 缩放 total_loss、γ 覆盖
curiosity_gamma——都只是在改"往哪训"，模型架构/权重（基因层）不被本回路变异/杂交，
训练产出的模型本体（表型）由训练本身产生、不作父代基因注入。"基因/进化"为工程术语
（P814 起惯例，P823 拍板不重命名），消除"以为在进化模型本体"的误解。
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, Optional

logger = logging.getLogger("tianqun.target_evolution_driver")

# 基线基因（=P807/P810/P811 现状：γ=0 kill switch、β/δ 占位 0、w_main=1.0）
_BASELINE_GENE: Dict[str, float] = {
    "beta": 0.0, "gamma": 0.0, "delta": 0.0, "w_main": 1.0,
}


class TargetEvolutionDriverMixin:
    """目标参数进化驱动回路（epoch 末接世代完成，P168 Mixin 扩展模式）。

    主类经多继承（MRO）组合本 Mixin 即获得该能力；本类不跑训练、不建优化器
    （P145/P297 合规），只做"候选轮转 + fitness 记账 + 进化触发 + 边界防护"。
    """

    # ── 搜索器 lazy 构造（kill switch 零回归） ──────────────────────────────

    def _p822_get_searcher(self):
        """lazy 构造/缓存搜索器；未启用/构造失败 → None（调用方按基线处理）。"""
        if getattr(self, "_p822_searcher", "unset") != "unset":
            return self._p822_searcher
        self._p822_searcher = None
        try:
            cfg = (self._load_yaml_config() or {}).get("target_evolution", {}) or {}
            if not cfg.get("enabled", False):
                return None
            from systems.evolution_community.target_param_evolution import (
                TargetParamEvolutionSearcher,
            )
            s = TargetParamEvolutionSearcher(
                enabled=True,
                pop_size=int(cfg.get("pop_size", 4)),
                mutation_step=float(cfg.get("mutation_step", 0.15)),
                lambda_div=float(cfg.get("lambda_div", 1.0)),
                div_thresh=float(cfg.get("div_thresh", 1.0)),
                seed=cfg.get("seed", None),
            )
            s.initialize_population()
            self._p822_candidate_index = 0
            self._p822_searcher = s
            logger.info("[P822] 进化驱动回路激活: pop=%d gen=%d 候选数=%d",
                        s.pop_size, s._generation, len(s.current_population()))
        except Exception as e:  # noqa: BLE001 — L8 降级零回归
            logger.warning("[P822] 搜索器构造降级(按基线): %s", e)
            self._p822_searcher = None
        return self._p822_searcher

    # ── 当前候选基因读出（供 loss 管线消费） ────────────────────────────────

    def _p822_active_gene(self) -> Dict[str, float]:
        """当前正在训练的候选基因；未启用/无候选 → 基线（零回归）。"""
        s = self._p822_get_searcher()
        if s is None or not s.enabled:
            return dict(_BASELINE_GENE)
        pop = s.current_population()
        if not pop:
            return dict(_BASELINE_GENE)
        idx = getattr(self, "_p822_candidate_index", 0) % len(pop)
        gene = pop[idx]
        params = getattr(gene, "parameters", {}) or {}
        return {k: float(params.get(k, _BASELINE_GENE[k])) for k in _BASELINE_GENE}

    def _p822_gene_w_main(self) -> float:
        """当前候选 w_main；未启用 → 1.0（零缩放 = 零回归）。"""
        return self._p822_active_gene()["w_main"]

    def _p822_gene_gamma_override(self) -> Optional[float]:
        """当前候选 γ；搜索器未启用 → None（调用方回退 static curiosity_gamma）。"""
        s = self._p822_get_searcher()
        if s is None or not s.enabled:
            return None
        return self._p822_active_gene()["gamma"]

    # ── epoch 末进化步（接世代完成） ────────────────────────────────────────

    def _p822_on_epoch_end(self, final_train_loss: float) -> Dict[str, float]:
        """epoch 末：评估当前候选 fitness → 轮转；pop 耗尽 → select_and_evolve + 边界防护。

        Returns:
            本代训练所用基因 dict（供世代栈 metadata ``p807_target_vector`` 记录）；
            未启用 → 空 dict（调用方按 P807 缺省处理，零回归）。
        """
        s = self._p822_get_searcher()
        if s is None or not s.enabled:
            return {}
        pop = s.current_population()
        if not pop:
            return {}
        idx = getattr(self, "_p822_candidate_index", 0) % len(pop)
        gene = pop[idx]
        gene_vec = {k: float(gene.parameters.get(k, _BASELINE_GENE[k]))
                    for k in _BASELINE_GENE}
        loss = 0.0
        try:
            loss = float(final_train_loss)
            # held_out_recon_mse 诚实 proxy：无独立验证集接线前用 epoch 末 train loss
            s.set_fitness(gene, held_out_recon_mse=loss, final_train_loss=loss)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("[P822] set_fitness 降级: %s", e)
        # 候选轮转
        self._p822_candidate_index = idx + 1
        evolved = False
        winner = None
        if self._p822_candidate_index >= s.pop_size:
            self._p822_candidate_index = 0
            try:
                winner = s.select_and_evolve()
                evolved = True
            except Exception as e:  # noqa: BLE001
                logger.warning("[P822] select_and_evolve 降级: %s", e)
            # 边界防护：fitness 非有限 / loss 爆炸（>10×div_thresh）→ 自动停用回退基线
            try:
                _fit = float(winner.fitness) if winner is not None else 0.0
                _explode = (not math.isfinite(_fit)) or (loss > s.div_thresh * 10.0)
                if _explode:
                    logger.warning(
                        "[P822] 边界防护触发: fit=%s loss=%.4f → 自动停用回退基线",
                        _fit, loss)
                    s.enabled = False
                    self._p822_searcher = None
            except Exception as e:
                logger.debug("_p822_on_epoch_end 操作失败: %s", e)
        if evolved:
            logger.info(
                "[P822] 进化代完成: winner_fit=%s 本代基因=%s 新pop=%d",
                (round(float(winner.fitness), 4) if winner is not None else None),
                gene_vec, len(s.current_population()))
        return gene_vec


__all__ = ["TargetEvolutionDriverMixin"]
