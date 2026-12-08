# -*- coding: utf-8 -*-
"""Transformer语义桥升级版绘画闭环

在原有 PaintingClosedLoop 的基础上，强制所有状态参数通过
Transformer 语义桥传递，确保"认知与行动之间的通用语义桥梁"。

数据流（升级后）:
  画板 I_t → 光流场 → 差异区域
    ↓
  三线评估器(kG+TF+NN) → 差距分数
    ↓
  StateToLanguageEncoder → NL状态文本
    ↓
  SemanticBridge.encode_state_to_semantic() → 语义向量 Z_t
    ↓  └─ I头提取意图信号 → 调制注意力
    ↓
  SemanticBridge.update_cognitive_matrix(Z_t, cognitive_state)
    ↓
  SemanticBridge.decode_cognitive_to_semantic() → 解码条件
    ↓
  SemanticBridge.decode_semantic_to_action() → NL动作描述
    ↓
  LanguageToActionDecoder → 画板指令
    ↓
  画板修正 → 回到循环

关键约束：
  1. 所有绘画参数必须先转为NL文本
  2. NL文本必须经过Transformer投影(编码+解码)
  3. 认知矩阵只接受语义向量作为输入
  4. 认知矩阵输出必须解码为NL才能转为动作

用法:
  bridge = SemanticBridge(d_model=512, cognitive_dim=240)
  loop = TransformerPaintingClosedLoop(
      target_description="画一个红苹果", bridge=bridge)
  loop.initialize()
  loop.run()
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L3_0_base import BaseModule

try:
    from common.L4_1_models.cognitive.painting.loop import (
        PaintingClosedLoop, PaintingState, PaintingStepResult)
except ImportError:
    PaintingClosedLoop = object
    PaintingState = object
    PaintingStepResult = object

try:
    from common.L4_1_models.cognitive.retrieval.semantic_bridge import SemanticBridge, BridgeResult
except ImportError:
    SemanticBridge = object
    BridgeResult = object

try:
    from common.L4_1_models.cognitive.triple.evaluator import TripleLinePaintingEvaluator
except ImportError:
    TripleLinePaintingEvaluator = object

try:
    from common.L4_1_models.cognitive.painting.convergence.monitor import (
        ConvergenceMonitor,
        ConvergenceReport
    )
except ImportError:
    ConvergenceMonitor = object
    ConvergenceReport = object

logger = logging.getLogger("TransformerPaintingLoop")


class TransformerPaintingClosedLoop(PaintingClosedLoop, BaseModule):
    """Transformer 语义桥升级版绘画闭环

    所有绘画修正状态参数 必须经过 Transformer 语义化处理后
    才能进入认知矩阵，认知矩阵输出也必须经 Transformer 后
    才能转化为控制指令。

    与 PaintingClosedLoop 的关键区别:
      原版: canvas_diff → flow_to_action → actions (直接数值传递)
      升级: canvas_diff → StateToLanguageEncoder → NL →
             SemanticBridge (encode → cognitive → decode) → NL →
             LanguageToActionDecoder → actions
    """

    def __init__(self, target_description: str = "",
                 target_image: np.ndarray = None,
                 canvas_size: Tuple[int, int] = (128, 128),
                 convergence_window: int = 3,
                 convergence_threshold: float = 0.15,
                 max_rounds: int = 30,
                 enable_debug: bool = False,
                 bridge: SemanticBridge = None,
                 use_transformer_pipeline: bool = True):
        super().__init__(target_description, target_image,
                          canvas_size, convergence_window,
                          convergence_threshold, max_rounds, enable_debug)
        BaseModule.__init__(self, name='TransformerPaintingClosedLoop')

        # 语义桥接模块
        self._bridge = bridge or SemanticBridge(d_model=512, cognitive_dim=240)
        self._use_transformer = use_transformer_pipeline

        # 认知矩阵状态 (简化版: 字典表示)
        self._cognitive_state: Dict[str, float] = {
            "energy": 0.6, "attention": 0.5, "entropy": 0.3,
            "painting_gap": 1.0,
        }

        # 画板状态缓存
        self._last_diff: Optional[np.ndarray] = None
        self._last_flow: Optional[np.ndarray] = None
        self._last_triple_scores: Dict[str, float] = {}

        # 语义桥完整执行日志
        self._bridge_results: List[BridgeResult] = []

        # 覆盖PaintingStepResult中的动作来源标记
        self._action_source = "transformer_bridge"

    def step(self) -> PaintingStepResult:
        """升级版单步闭环 — 强制执行Transformer语义桥接

        Returns:
            PaintingStepResult
        """
        if not self._initialized:
            self.initialize()

        state = self._state
        state.round_idx += 1
        t0 = time.perf_counter()

        # 1. 评估当前画布 (与原版相同)
        eval_result = self._evaluator.evaluate(state.canvas, state.round_idx)
        state.gap_total = eval_result.gap_total
        state.gap_history.append(eval_result.gap_total)

        self._last_triple_scores = {
            "kg": eval_result.gap_kg["score"],
            "tf": eval_result.gap_tf["score"],
            "nn": eval_result.gap_nn["score"],
            "total": eval_result.gap_total,
        }
        self._cognitive_state["painting_gap"] = eval_result.gap_total

        # 2. 收敛判定 (与原版相同)
        done = self._check_convergence()
        if done:
            state.phase = "complete"
            return PaintingStepResult(
                canvas=state.canvas.copy(), actions=[], gap=state.gap_total,
                gap_details=eval_result.to_dict(),
                done=True, round_idx=state.round_idx,
                phase=state.phase)

        # 检查上限
        maxed = state.round_idx >= self.max_rounds
        if maxed:
            state.phase = "maxed_out"
            return PaintingStepResult(
                canvas=state.canvas.copy(), actions=[], gap=state.gap_total,
                gap_details=eval_result.to_dict(),
                done=True, round_idx=state.round_idx,
                phase=state.phase)

        # 3. 计算差异区域与光流场 (用于NL编码，不直接驱动动作)
        diff_mask = self._mapper.compute_difference_region(
            state.canvas,
            self.target_image if self.target_image is not None
            else self._generate_target_synthetic())
        self._last_diff = diff_mask.astype(np.float32)

        flow_field = self._mapper.compute_flow_field(
            state.canvas,
            self.target_image if self.target_image is not None
            else self._generate_target_synthetic())
        self._last_flow = flow_field

        # ─── 核心升级：Transformer 语义桥接 ───
        correction_actions = self._step_through_bridge(
            state, eval_result, flow_field, diff_mask)

        # 4. 执行修正动作
        executed = 0
        for action_dict in correction_actions:
            self._apply_action(state.canvas, action_dict)
            state.action_history.append(action_dict)
            executed += 1
        state.total_strokes += executed

        # 5. 停滞检测
        self._detect_stagnation(state.gap_history)

        elapsed = time.perf_counter() - t0
        return PaintingStepResult(
            canvas=state.canvas.copy(),
            actions=correction_actions,
            gap=state.gap_total,
            gap_details=eval_result.to_dict(),
            done=False, round_idx=state.round_idx,
            phase=state.phase,
            elapsed_s=round(elapsed, 3))

    def _step_through_bridge(self, state: PaintingState,
                              eval_result: Any,
                              flow_field: np.ndarray,
                              diff_mask: np.ndarray) -> List[Dict[str, Any]]:
        """核心升级：通过Transformer语义桥处理所有状态

        替代原来的 flow_to_actions() 直接数值映射。
        """
        # 构建绘画状态字典
        painting_state = {
            "canvas_diff": diff_mask,
            "flow_field": flow_field,
            "triple_scores": self._last_triple_scores,
            "performed_actions": state.action_history[-5:]
            if state.action_history else [],
        }

        # 全流程语义桥接
        result = self._bridge.full_pipeline(
            painting_state=painting_state,
            cognitive_state=self._cognitive_state,
            target_description=self.target_description,
            step_idx=state.round_idx,
        )

        self._bridge_results.append(result)
        if len(self._bridge_results) > 50:
            self._bridge_results.pop(0)

        # 更新认知状态
        for key in ("energy", "attention", "entropy"):
            if key in result.updated_cognitive:
                self._cognitive_state[key] = float(
                    result.updated_cognitive[key])

        # 反思触发 → 生成纠错文本 → 重新输入
        if result.is_reflection_triggered:
            logger.warning("语义桥反思触发: %s", result.reflection_text)
            self._stuck_count += 1
            # 反思文本也会被注入到下一轮的状态编码中

        return result.decoded_actions

    def get_bridge_log(self, n: int = 10) -> List[Dict[str, Any]]:
        """获取语义桥执行日志"""
        recent = self._bridge_results[-n:]
        return [{
            "step": i,
            "intent_top1": int(np.argmax(r.intent_signal)),
            "intent_confidence": round(float(np.max(r.intent_signal)), 3),
            "reflection": r.is_reflection_triggered,
            "pool_size": r.pool_sample_count,
            "energy": round(float(
                r.updated_cognitive.get("energy", 0)), 3),
            "gap": round(float(
                r.updated_cognitive.get("painting_gap", 1)), 3),
        } for i, r in enumerate(recent)]

    def get_cognitive_state_for_matrix(self) -> Dict[str, Any]:
        """获取认知矩阵兼容的完整状态字典"""
        return {
            "energy": round(self._cognitive_state.get("energy", 0.5), 4),
            "attention": round(self._cognitive_state.get("attention", 0.5), 4),
            "entropy": round(self._cognitive_state.get("entropy", 0.3), 4),
            "painting_gap": round(
                self._cognitive_state.get("painting_gap", 1.0), 4),
            "painting_progress": round(
                1.0 - self._cognitive_state.get("painting_gap", 1.0), 4),
            "total_strokes": self._state.total_strokes,
            "round_idx": self._state.round_idx,
            "bridge_step": self._bridge._step,
            "experience_pool_size": len(self._bridge._positive_pool),
        }

    def get_bridge_stats(self) -> Dict[str, Any]:
        return {
            "cognitive_state": self.get_cognitive_state_for_matrix(),
            "bridge_info": self._bridge.get_stats(),
            "bridge_log": self.get_bridge_log(5),
            "action_source": self._action_source,
        }

    def reset(self):
        super().reset()
        self._cognitive_state = {
            "energy": 0.6, "attention": 0.5, "entropy": 0.3,
            "painting_gap": 1.0}
        self._last_diff = None
        self._last_flow = None
        self._last_triple_scores = {}
        self._bridge_results = []
        self._bridge.reset()
