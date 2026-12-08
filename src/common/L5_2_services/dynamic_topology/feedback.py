from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from .base import DynamicTopologyBase
from common.L1_0_definitions.types.system.dynamic_topology_types import StepSnapshot
from common.L3_0_base.base.scheduler.scheduler import BaseScheduler as BaseAdaptiveScheduler
from common.L4_0_engines.infra.topology.dynamic.topology.nodes import AdaptiveDecision
from common.L4_0_engines.cognitive.context.shared_context import SharedContext


class FeedbackCollectorFeedback(DynamicTopologyBase):
    """
    三路信号加权综合：
    1. 训练指标 (loss_delta, 权重 0.40)
    2. Hilbert 状态 (coherence_delta, 权重 0.35)
    3. 模块自报告 (self_score, 权重 0.25)
    """

    def __init__(self, feedback_config: Dict):
        self.config = feedback_config
        self.history: List[StepSnapshot] = []
        self.snapshot_lock = threading.RLock()

    def snapshot(self, step: int, ctx: SharedContext) -> None:
        with self.snapshot_lock:
            snap = StepSnapshot(
                step=step,
                loss=ctx.get_scalar("loss"),
                coherence=ctx.get_scalar("coherence"),
                entropy=ctx.get_scalar("entropy"),
                concepts=len(ctx.get_dict("combined_concepts")),
                node_scores=dict(ctx.module_scores),
            )
            self.history.append(snap)
            ws = self.config.get("window_size", 10)
            if len(self.history) > ws:
                self.history = self.history[-ws:]

    def compute_contribution(self, node_id: str) -> float:
        if len(self.history) < 2:
            return 0.5

        sig_cfg = self.config.get("signals", {})

        loss_score = 0.5
        if "training_metric" in sig_cfg:
            w = sig_cfg["training_metric"].get("weight", 0.4)
            h = self.history
            loss_delta = h[-1].loss - h[-2].loss
            base = abs(h[-2].loss) + 1e-6
            loss_score = max(0.0, min(1.0, 0.5 - (loss_delta / base) * 2.0))
            loss_score *= w

        coh_score = 0.0
        if "hilbert_state" in sig_cfg:
            w = sig_cfg["hilbert_state"].get("weight", 0.35)
            h = self.history
            coh_delta = h[-1].coherence - h[-2].coherence
            coh_score = max(0.0, min(1.0, coh_delta / 2.0))
            coh_score *= w

        self_score = 0.0
        if "module_self_report" in sig_cfg:
            w = sig_cfg["module_self_report"].get("weight", 0.25)
            score = self.history[-1].node_scores.get(node_id, 0.5)
            self_score = float(score) * w

        total = loss_score + coh_score + self_score
        return max(0.0, min(1.0, total))


class AdaptiveScheduler(BaseAdaptiveScheduler):
    """
    根据贡献分数动态调整节点执行决策。

    决策类型：
    - SKIP: 跳过本次执行（贡献 < skip_threshold）
    - DEMOTE: 降低优先级（贡献 < demote_threshold）
    - NORMAL: 正常执行
    - PROMOTE: 提升优先级（贡献 > promote_threshold）
    """

    def __init__(self, feedback_config: Dict, persisted_state: Dict):
        self.config = feedback_config.get("adaptation", {})
        self.promote_t = self.config.get("promote_threshold", 0.70)
        self.demote_t = self.config.get("demote_threshold", 0.30)
        self.skip_t = self.config.get("skip_threshold", 0.10)
        self.hysteresis = self.config.get("hysteresis", 0.05)
        self.max_skip = self.config.get("max_skip_per_step", 3)
        self.recovery_steps = self.config.get("recovery_steps", 5)

        self.scores_history: Dict[str, List[float]] = defaultdict(list)
        self.skip_counts: Dict[str, int] = defaultdict(int)
        self.persisted = persisted_state

        stored_scores = persisted_state.get("module_effectiveness_scores", {})
        for node_id, scores in stored_scores.items():
            if isinstance(scores, list):
                self.scores_history[node_id] = scores[-20:]

    def decide(
        self, node_id: str, contribution: float
    ) -> Tuple[str, float]:
        self.scores_history[node_id].append(contribution)
        if len(self.scores_history[node_id]) > 20:
            self.scores_history[node_id] = self.scores_history[node_id][-20:]

        hist = self.scores_history[node_id]
        smooth = sum(hist) / len(hist) if hist else 0.5

        if self.skip_counts.get(node_id, 0) >= self.recovery_steps:
            self.skip_counts[node_id] = 0
            return AdaptiveDecision.NORMAL, smooth

        if smooth < self.skip_t - self.hysteresis:
            self.skip_counts[node_id] = self.skip_counts.get(node_id, 0) + 1
            return AdaptiveDecision.SKIP, smooth
        elif smooth < self.demote_t:
            return AdaptiveDecision.DEMOTE, smooth
        elif smooth > self.promote_t + self.hysteresis:
            return AdaptiveDecision.PROMOTE, smooth
        else:
            self.skip_counts[node_id] = 0
            return AdaptiveDecision.NORMAL, smooth

    def get_persist_data(self) -> Dict[str, Any]:
        return {
            "module_effectiveness_scores": {
                node_id: scores[-10:]
                for node_id, scores in self.scores_history.items()
                if scores
            }
        }


FeedbackAdaptiveScheduler = AdaptiveScheduler
