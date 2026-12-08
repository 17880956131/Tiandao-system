# -*- coding: utf-8 -*-
"""认知闭环处理器 — 统一闭环主类"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L3_0_base.loop.cognitive import UnifiedCognitiveLoopCognitive as BaseUnifiedCognitiveLoop

import time
from typing import Any, Dict, List, Optional

import numpy as np
from collections import deque

from common.L4_0_engines.cognitive.loop.types import VirtualScreen, DrawCommand
from common.L4_0_engines.cognitive.cognitive_loop_backend import DeviationLevel, FeedbackVerdict


# ═══════════════════════════════════════════════════════
# UnifiedCognitiveLoop — 统一认知闭环
# ═══════════════════════════════════════════════════════
class UnifiedCognitiveLoopCognitiveL5(BaseUnifiedCognitiveLoop):
    """天道统一认知闭环

    ┌──────────────────────────────────────────────────────┐
    │  IMAGINE → DRAW → CHECK → (偏离?) CORRECT → IMAGINE  │
    └──────────────────────────────────────────────────────┘

    IMAGINE: 世界模型在内部推演操作后果 (不输出)
    DRAW:    通过虚拟屏执行操作 (唯一的输出通道)
    CHECK:   比对预测与实际 + CTC序列对齐 + 意图对齐
    CORRECT: 偏离 → 回退checkpoint + 重新计划
    """

    MAX_LOOP_ITERATIONS = 50
    DRIFT_ABORT_THRESHOLD = 0.7

    def __init__(self, goal: str = ""):
        self.screen = VirtualScreen()
        # [P0-B5 联动断点修复] 认知闭环真实后端（替代 pass 占位 WorldModelSimulator/IntentAligner）
        from common.L4_0_engines.cognitive.cognitive_loop_backend import (
            CognitiveLoopBackend,
        )
        self._loop_backend = CognitiveLoopBackend()
        self.world_model = self._loop_backend
        self.feedback = self._loop_backend
        self.aligner = self._loop_backend

        if goal:
            self.aligner.set_goal(goal)

        self._loop_count = 0
        self._correct_count = 0
        self._action_history: List[Dict[str, Any]] = []
        self._drift_history: deque = deque(maxlen=50)

    def execute_cycle(self, intended_action: Dict[str, Any],
                      goal: str = None) -> Dict[str, Any]:
        """完整认知闭环的单个数字周期"""
        if goal and self._loop_count == 0:
            self.aligner.set_goal(goal)

        self._loop_count += 1
        t0 = time.time()

        # ══ 1. IMAGINE — 世界模型内部推演 ══
        current_snapshot = self.screen.snapshot()
        simulation = self.world_model.imagine(current_snapshot, intended_action)
        predicted_canvas = simulation.predicted_screen

        # ══ 2. DRAW — 虚拟屏执行 ══
        command = DrawCommand(
            action_type=intended_action.get("action_type", "tap"),
            params=intended_action.get("params", {}),
        )
        draw_result = self.screen.execute(command)
        actual_canvas = self.screen.snapshot()

        # ══ 3. CHECK — 反馈验证 ══
        verdict = self.feedback.check(
            actual_canvas, predicted_canvas,
            self._action_history[-10:], goal or ""
        )

        # ══ 3b. 意图对齐 — 防止偏离目标 ══
        align_score, align_status = self.aligner.align_step(
            intended_action, actual_canvas
        )
        self._drift_history.append(verdict.drift_score)

        # ══ 4. CORRECT — 偏离修正 ══
        in_warmup = self.feedback._total_checks < self.feedback._warmup_steps
        correction_needed = (not in_warmup) and (
            (verdict.level.value in ("moderate", "severe", "diverged")) or
            (not self.aligner.is_aligned())
        )

        if correction_needed:
            self._correct_count += 1

            if verdict.level == DeviationLevel.DIVERGED or len(self._drift_history) > 5 and sum(
                list(self._drift_history)[-5:]) / 5 > self.DRIFT_ABORT_THRESHOLD:
                return {
                    "status": "aborted",
                    "reason": f"发散已超出阈值 ({verdict.drift_score:.2%})",
                    "verdict": verdict,
                    "loops": self._loop_count,
                }

            # Rollback → 重新尝试
            rolled = self.feedback._checkpoints.rollback()
            if rolled:
                self._action_history = self._action_history[:-1]

            return {
                "status": "corrected",
                "correction_type": verdict.recommended_action,
                "verdict": verdict,
                "alignment_status": align_status,
                "loops": self._loop_count,
            }

        # ══ 5. 记录 ══
        self._action_history.append(intended_action)

        return {
            "status": "ok",
            "screen_state": draw_result,
            "verdict": verdict,
            "prediction_confidence": simulation.confidence,
            "alignment_status": align_status,
            "alignment_score": align_score,
            "loops": self._loop_count,
            "loop_time_ms": (time.time() - t0) * 1000,
        }

    def get_current_deviation(self) -> float:
        if len(self._drift_history) < 3:
            return 0.0
        return float(np.mean(list(self._drift_history)[-5:]))

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "screen": self.screen.stats,
            "world_model": self.world_model.stats,
            "feedback": self.feedback.stats,
            "alignment": self.aligner.stats,
            "loop_count": self._loop_count,
            "corrections": self._correct_count,
            "drift_trend": self.feedback.get_trend(),
        }


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_loop: Optional[UnifiedCognitiveLoopCognitiveL5] = None


def get_cognitive_loop(goal: str = "") -> UnifiedCognitiveLoopCognitiveL5:
    global _default_loop
    if _default_loop is None:
        _default_loop = UnifiedCognitiveLoopCognitiveL5(goal=goal)
    return _default_loop


def _get_virtual_screen():
    global _default_loop
    if _default_loop is not None:
        return _default_loop.screen
    return None
