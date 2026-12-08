# -*- coding: utf-8 -*-
"""认知状态优化器 — 深度学习思考框架主动优化认知意识矩阵的状态参数

核心目标：让认知矩阵"越用越清晰"——通过学习思考框架的推理能力
         主动优化认知矩阵自身的能量、注意力、熵、意图清晰度。

优化维度（四维认知清晰度评分）：
  1. 能量清晰度 (energy_clarity):  能量是否聚焦于当前任务，而非发散
  2. 注意力聚焦度 (attention_focus): 注意力是否集中于核心要素，而非涣散
  3. 熵秩序度 (entropy_order):    信息熵是否有序——高熵=混乱，低熵=清晰
  4. 意图锐度 (intent_sharpness):  意图向量是否集中在一个主导意图上

优化机制：
  - 清晰度诊断 → 识别当前认知状态中的"模糊"维度
  - 深度思考推理 → CoT生成针对性优化策略
  - 自然梯度更新 → F^{-1}@∇ 稳定更新参数（对抗灾难性遗忘）
  - 对抗熵增 → 当熵过高时主动施加"秩序化"操作
  - 注意力锐化 → 从涣散状态重新聚焦到核心要素

数学：
  clarity_score = w1*energy_clarity + w2*attention_focus + w3*entropy_order + w4*intent_sharpness
  优化目标: max clarity_score
  更新:  θ_{t+1} = θ_t + η * F^{-1} @ ∇_θ clarity

与信息几何模块联动：
  - Fisher矩阵衡量各参数对认知质量的信息贡献
  - 自然梯度沿着黎曼流形更新，保留信息几何结构
  - 优化轨迹记录测地线距离，量化"提升了多少"

用法:
  optimizer = CognitiveStateOptimizer(info_geo=geometry, dt_engine=engine)
  result = optimizer.optimize(cognitive_state, task="画一个红苹果")
  # → {"before_clarity": 0.52, "after_clarity": 0.78, "delta": +0.26, ...}
"""


from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.cognitive.state_optimizer_types import (
    OptimizationStep,
    OptimizeResult
)

import logging
from common.L1_0_definitions.brand import get_logger
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("CogStateOptimizer")


@dataclass
class ClarityReport:
    energy_clarity: float
    attention_focus: float
    entropy_order: float
    intent_sharpness: float
    overall_clarity: float
    components: Dict[str, float] = field(default_factory=dict)
    diagnosis: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall": round(self.overall_clarity, 4),
            "energy": round(self.energy_clarity, 4),
            "attention": round(self.attention_focus, 4),
            "entropy": round(self.entropy_order, 4),
            "intent": round(self.intent_sharpness, 4),
            "diagnosis": self.diagnosis,
            "recommendations": self.recommendations,
        }


class CognitiveStateOptimizer(BaseModule):
    """认知状态优化器 — 用深度推理能力反哺认知矩阵

    四条优化轴：
      Axis 1: 能量聚焦 (boost energy if too low for task)
      Axis 2: 注意力锐化 (concentrate scattered attention)
      Axis 3: 熵秩序化 (reduce entropy if too chaotic)
      Axis 4: 意图清晰化 (sharpen intent distribution)

    每条轴独立诊断 → 综合优化 → 自然梯度更新 → 轨迹追踪
    """

    def __init__(self,
                 info_geometry: Any = None,
                 dt_engine: Any = None,
                 max_steps: int = 5,
                 clarity_threshold: float = 0.55,
                 optimize_threshold: float = 0.80,
                 learning_rate: float = 0.05,
                 energy_floor: float = 0.15,
                 energy_ceiling: float = 0.95,
                 attention_floor: float = 0.10,
                 entropy_ceiling: float = 0.75):
        self.info_geo = info_geometry
        self.dt_engine = dt_engine
        self.max_steps = max_steps
        self.clarity_threshold = clarity_threshold
        self.optimize_threshold = optimize_threshold
        self.lr = learning_rate
        self.energy_floor = energy_floor
        self.energy_ceiling = energy_ceiling
        self.attention_floor = attention_floor
        self.entropy_ceiling = entropy_ceiling

        self._step = 0
        self._trajectory: List[OptimizationStep] = []
        self._clarity_history: List[float] = []
        self._best_clarity = 0.0
        self._best_state: Dict[str, float] = {}

    def diagnose(self, cognitive_state: Dict[str, float],
                  task: str = "",
                  task_importance: float = 0.5) -> ClarityReport:
        """四维认知清晰度诊断

        返回值 0=完全模糊混乱, 1=极度清晰聚焦
        """
        cs = cognitive_state
        energy = cs.get("energy", 0.5)
        attention = cs.get("attention", 0.5)
        entropy = cs.get("entropy", 0.3)
        intent = cs.get("intent", "")

        # 1. 能量清晰度: 高能量 + 对准任务 = 清晰
        #    能量太低(<0.3) 不够完成任务 → 低清晰度
        #    能量太高(>0.9) 焦虑过度 → 略降清晰度
        energy_ideal = 0.6 + task_importance * 0.2
        energy_clarity = max(0.0, 1.0 - abs(energy - energy_ideal) * 2.0)
        energy_clarity = max(0.1, energy_clarity)

        # 2. 注意力聚焦度: 高注意力 = 聚焦, 低注意力 = 涣散
        attention_focus = max(0.05, attention)
        # 注意力需要非线性: 0.3以下几乎无效, 0.7以上非常好
        attention_focus = attention_focus ** 0.6

        # 3. 熵秩序度: 低熵=有序(清晰), 高熵=混乱
        #    反向: 1.0 - normalized_entropy
        entropy_order = max(0.05, 1.0 - entropy / self.entropy_ceiling)
        if entropy > self.entropy_ceiling:
            entropy_order *= 0.3

        # 4. 意图锐度: 有明确意图 + 意图不是unknown = 清晰
        has_intent = bool(intent and intent != "" and intent != "unknown")
        intent_sharpness = 0.85 if has_intent else 0.15
        if has_intent:
            intent_conf = cs.get("intent_confidence", 0.5)
            intent_sharpness = min(0.95, intent_conf * 0.9 + 0.1)

        # 综合清晰度 (加权平均，偏重注意力和熵)
        overall = (0.20 * energy_clarity + 0.35 * attention_focus
                    + 0.30 * entropy_order + 0.15 * intent_sharpness)

        # 诊断
        diagnosis = []
        recommendations = []

        if energy_clarity < 0.35:
            diagnosis.append("能量不足")
            if task_importance > 0.5:
                recommendations.append(
                    "任务重要(%.0f%%), 建议提升认知能量到%.2f以上"
                    % (task_importance * 100, energy_ideal))
            else:
                recommendations.append(
                    "建议适当补充认知能量, 当前能量%.2f偏低" % energy)

        if attention_focus < 0.30:
            diagnosis.append("注意力涣散")
            recommendations.append(
                "注意力分散(%.2f), 建议重新聚焦到核心任务要素" % attention)

        if entropy_order < 0.35:
            diagnosis.append("认知混乱")
            recommendations.append(
                "熵过高(%.2f), 建议用深度思考梳理认知路径, 降低发散度" % entropy)

        if intent_sharpness < 0.40:
            diagnosis.append("意图模糊")
            recommendations.append(
                "意图不明确, 建议重新明确目标或调用意图解析")

        if not diagnosis:
            diagnosis.append("认知状态良好")
            if overall < 0.7:
                recommendations.append("可进一步微调以达更高清晰度")

        return ClarityReport(
            energy_clarity=round(energy_clarity, 4),
            attention_focus=round(attention_focus, 4),
            entropy_order=round(entropy_order, 4),
            intent_sharpness=round(intent_sharpness, 4),
            overall_clarity=round(overall, 4),
            components={
                "energy": round(energy, 4),
                "attention": round(attention, 4),
                "entropy": round(entropy, 4),
                "intent": intent,
            },
            diagnosis=diagnosis,
            recommendations=recommendations,
        )

    def optimize(self,
                  cognitive_state: Dict[str, float],
                  task: str = "",
                  task_importance: float = 0.5,
                  max_steps: int = None,
                  target_clarity: float = None) -> OptimizeResult:
        """核心优化: 提升认知矩阵的状态清晰度

        优化流程:
          1. 诊断当前清晰度 → 识别薄弱维度
          2. 对每个薄弱维度, 计算自然梯度更新方向
          3. 小步多轮迭代, 每轮重新诊断
          4. 直到清晰度达到目标或超过最大轮次

        Args:
            cognitive_state: 当前认知状态 {energy, attention, entropy, ...}
            task: 当前任务描述
            task_importance: 任务重要性 0~1
            max_steps: 最大优化轮次
            target_clarity: 目标清晰度 (默认0.80)

        Returns:
            OptimizeResult
        """
        self._step += 1
        t0 = time.time()
        max_s = max_steps or self.max_steps
        target = target_clarity or self.optimize_threshold

        cs = dict(cognitive_state)
        before_state = dict(cs)

        report = self.diagnose(cs, task, task_importance)
        before_clarity = report.overall_clarity

        if before_clarity >= target:
            return OptimizeResult(
                before_clarity=before_clarity,
                after_clarity=before_clarity,
                optimized_state=cs,
                before_state=before_state,
                clarity_delta=0.0,
                steps_taken=0,
                optimization_report=report,
                trajectory=[],
                summary="认知状态已足够清晰 (%.1f%% ≥ %.1f%%)" % (
                    before_clarity * 100, target * 100),
                elapsed_s=round(time.time() - t0, 4),
            )

        trajectory = []
        current_clarity = before_clarity

        for s_idx in range(max_s):
            cs_array = self._state_to_array(cs)

            # 用深度思考引擎分析当前状态 → 得到优化方向
            strategy_text = self._reason_optimization_strategy(
                report, task, cs)

            # 计算自然梯度更新
            gradient = self._compute_clarity_gradient(cs, report, task)
            nat_grad = self._apply_natural_gradient(
                gradient, cs_array)

            # 更新状态参数
            # 自适应学习率: 清晰度越低 → 步长越大 (快速逃离混乱)
            urgency = max(0.2, 1.0 - current_clarity)
            effective_lr = self.lr * (urgency * 1.5) / (1.0 + s_idx * 0.2)
            updated, changed_dims = self._apply_optimization_update(
                cs, nat_grad, report, effective_lr)

            # 重新诊断
            report = self.diagnose(updated, task, task_importance)
            new_clarity = report.overall_clarity

            step = OptimizationStep(
                step_id=s_idx,
                before_clarity=current_clarity,
                after_clarity=new_clarity,
                delta=round(new_clarity - current_clarity, 4),
                effective_lr=round(effective_lr, 6),
                nat_grad_norm=round(float(np.linalg.norm(nat_grad)), 4),
                updated_dimensions=changed_dims,
                strategy=strategy_text,
                timestamp=time.time(),
            )
            trajectory.append(step)

            current_clarity = new_clarity
            cs = updated

            # 收敛判断
            if new_clarity >= target:
                break
            if len(trajectory) >= 2:
                last_deltas = [s.delta for s in trajectory[-2:]]
                if all(abs(d) < 0.005 for d in last_deltas):
                    break

        after_clarity = current_clarity
        self._clarity_history.append(after_clarity)
        if after_clarity > self._best_clarity:
            self._best_clarity = after_clarity
            self._best_state = dict(cs)
        self._trajectory.extend(trajectory)

        improvement = after_clarity - before_clarity
        if improvement > 0.15:
            summary = "认知清晰度显著提升: %.1f%% → %.1f%% (+%.1f%%)" % (
                before_clarity * 100, after_clarity * 100, improvement * 100)
        elif improvement > 0.05:
            summary = "认知清晰度适度提升: %.1f%% → %.1f%% (+%.1f%%)" % (
                before_clarity * 100, after_clarity * 100, improvement * 100)
        elif improvement > 0:
            summary = "认知清晰度微幅提升: %.1f%% → %.1f%%" % (
                before_clarity * 100, after_clarity * 100)
        elif improvement == 0:
            summary = "认知状态已达最优, 无进一步优化空间"
        else:
            summary = "优化过程中清晰度未改善, 需检查诊断逻辑"

        logger.info("认知状态优化: %.1f%%→%.1f%% (%d步) | %s",
                      before_clarity * 100, after_clarity * 100,
                      len(trajectory), summary)

        return OptimizeResult(
            before_clarity=before_clarity,
            after_clarity=after_clarity,
            optimized_state=cs,
            before_state=before_state,
            clarity_delta=round(improvement, 4),
            steps_taken=len(trajectory),
            optimization_report=report,
            trajectory=trajectory,
            summary=summary,
            elapsed_s=round(time.time() - t0, 4),
        )

    def _state_to_array(self, cs: Dict[str, float]) -> np.ndarray:
        arr = np.zeros(8, dtype=np.float32)
        arr[0] = cs.get("energy", 0.5)
        arr[1] = cs.get("attention", 0.5)
        arr[2] = cs.get("entropy", 0.3)
        arr[3] = cs.get("intent_confidence", 0.5)
        arr[4] = cs.get("painting_gap", 1.0)
        arr[5] = cs.get("painting_progress", 0.0)
        arr[6] = cs.get("task_importance", 0.5)
        arr[7] = cs.get("working_memory_load", 0.3)
        return arr

    def _reason_optimization_strategy(self,
                                       report: ClarityReport,
                                       task: str,
                                       cs: Dict[str, float]) -> str:
        """用深度思考引擎分析当前状态 → 生成优化策略"""
        if self.dt_engine:
            try:
                chain = self.dt_engine.chain_of_thought(
                    goal="优化认知状态: 当前诊断=%s, 任务='%s'" % (
                        "、".join(report.diagnosis), task[:60]),
                    task_type="control",
                    max_steps=3,
                    initial_context=report.to_dict())
                return chain.final_conclusion[:200] if chain.final_conclusion else ""
            except Exception as e:
                logger.debug("_reason_optimization_strategy 执行失败: %s", e)
                import traceback; import logging
                get_logger("cognitive_state_optimizer").debug('skip: %s', traceback.format_exc()[-120:])
        strategies = []
        if "能量不足" in str(report.diagnosis):
            strategies.append("提升认知能量")
        if "注意力涣散" in str(report.diagnosis):
            strategies.append("锐化注意力")
        if "认知混乱" in str(report.diagnosis):
            strategies.append("降低认知熵")
        if "意图模糊" in str(report.diagnosis):
            strategies.append("明确意图方向")
        return " → ".join(strategies) if strategies else "维持现有状态"

    def _compute_clarity_gradient(self, cs: Dict[str, float],
                                   report: ClarityReport,
                                   task: str) -> np.ndarray:
        """计算清晰度相对于各状态参数的梯度

        每个维度的梯度 = 该维度对清晰度的边际贡献方向。
        状态越差 → 梯度越大 (激进逃离混乱)。
        """
        grad = np.zeros(8, dtype=np.float32)
        urgency = max(0.2, 1.0 - report.overall_clarity)

        # energy: 提升能量 → 提高清晰度 (但不过高)
        energy = cs.get("energy", 0.5)
        ideal_e = 0.6 + cs.get("task_importance", 0.5) * 0.2
        if energy < ideal_e:
            gap = max(0.01, ideal_e - energy)
            grad[0] = +0.40 * gap * urgency
        elif energy > 0.92:
            grad[0] = -0.05

        # attention: 提升注意力 → 必定提高清晰度
        attention = cs.get("attention", 0.5)
        if attention < 0.8:
            gap = max(0.01, 0.7 - attention)
            grad[1] = +0.35 * gap * urgency

        # entropy: 降低熵 → 提高清晰度 (强力度)
        entropy = cs.get("entropy", 0.3)
        if entropy > 0.10:
            grad[2] = -0.45 * entropy * urgency

        # intent_confidence: 提升意图置信度 → 提高清晰度
        intent_conf = cs.get("intent_confidence", 0.5)
        if intent_conf < 0.9:
            gap = max(0.01, 0.7 - intent_conf)
            grad[3] = +0.30 * gap * urgency

        # painting_gap: 降低差距 → 提高清晰度
        gap_val = cs.get("painting_gap", 1.0)
        if gap_val > 0.15:
            grad[4] = -0.10 * gap_val

        # working_memory_load: 降低记忆负载 → 提高清晰度
        wm_load = cs.get("working_memory_load", 0.3)
        if wm_load > 0.15:
            grad[7] = -0.20 * wm_load * urgency

        return grad

    def _apply_natural_gradient(self, gradient: np.ndarray,
                                  state_array: np.ndarray) -> np.ndarray:
        """使用信息几何的自然梯度预处理

        自然梯度 = F^{-1} @ ∇Loss
        沿着统计流形的测地线方向更新, 保留信息几何结构
        """
        if self.info_geo is None:
            return gradient

        try:
            F, F_diag = self.info_geo.compute_fisher_information(
                state_array)
            nat_grad = gradient / (F_diag + 1e-8)
            nat_grad = nat_grad / (np.linalg.norm(nat_grad) + 1e-8) * 0.1
            return nat_grad.astype(np.float32)
        except Exception as e:
            logger.warning("_apply_natural_gradient 执行失败: %s", e)
            return gradient * 0.1

    def _apply_optimization_update(self,
                                     cs: Dict[str, float],
                                     nat_grad: np.ndarray,
                                     report: ClarityReport,
                                     lr: float) -> Tuple[Dict[str, float], List[str]]:
        """将自然梯度应用到认知状态参数上

        当清晰度极低(<0.35)时无条件更新（激进优化）。
        当清晰度中等时只在诊断匹配时更新（精准优化）。

        Returns:
            (updated_state, changed_dimensions)
        """
        updated = dict(cs)
        changed = []
        is_critical = report.overall_clarity < 0.35

        # energy更新: 清晰度低或诊断能量不足时立即更新
        old_e = updated.get("energy", 0.5)
        delta_e = nat_grad[0] * lr
        if is_critical or ("能量不足" in str(report.diagnosis) and abs(delta_e) > 0.001):
            new_e = np.clip(old_e + delta_e, self.energy_floor, self.energy_ceiling)
            if abs(new_e - old_e) > 0.003:
                updated["energy"] = round(float(new_e), 4)
                changed.append("energy")

        # attention更新
        old_a = updated.get("attention", 0.5)
        delta_a = nat_grad[1] * lr
        if is_critical or ("注意力涣散" in str(report.diagnosis) and abs(delta_a) > 0.001):
            new_a = np.clip(old_a + delta_a, self.attention_floor, 0.98)
            if abs(new_a - old_a) > 0.003:
                updated["attention"] = round(float(new_a), 4)
                changed.append("attention")

        # entropy更新
        old_en = updated.get("entropy", 0.3)
        delta_en = nat_grad[2] * lr
        if is_critical or ("认知混乱" in str(report.diagnosis) and abs(delta_en) > 0.001):
            new_en = np.clip(old_en + delta_en, 0.02, self.entropy_ceiling)
            if abs(new_en - old_en) > 0.002:
                updated["entropy"] = round(float(new_en), 4)
                changed.append("entropy")

        # intent_confidence更新
        old_ic = updated.get("intent_confidence", 0.5)
        delta_ic = nat_grad[3] * lr
        if is_critical or ("意图模糊" in str(report.diagnosis) and abs(delta_ic) > 0.001):
            new_ic = np.clip(old_ic + delta_ic, 0.1, 0.98)
            if abs(new_ic - old_ic) > 0.003:
                updated["intent_confidence"] = round(float(new_ic), 4)
                changed.append("intent_confidence")

        # painting_gap更新
        old_gap = updated.get("painting_gap", 1.0)
        delta_gap = nat_grad[4] * lr
        if abs(delta_gap) > 0.001:
            new_gap = np.clip(old_gap + delta_gap, 0.01, 1.0)
            if abs(new_gap - old_gap) > 0.002:
                updated["painting_gap"] = round(float(new_gap), 4)
                changed.append("painting_gap")

        # working_memory_load更新
        old_wm = updated.get("working_memory_load", 0.3)
        delta_wm = nat_grad[7] * lr
        if abs(delta_wm) > 0.001:
            new_wm = np.clip(old_wm + delta_wm, 0.05, 0.9)
            if abs(new_wm - old_wm) > 0.002:
                updated["working_memory_load"] = round(float(new_wm), 4)
                changed.append("working_memory_load")

        return updated, changed

    def get_clarity_trend(self, window: int = 10) -> Dict[str, Any]:
        if len(self._clarity_history) < 2:
            return {"trend": "insufficient_data"}
        recent = self._clarity_history[-window:]
        slope = np.polyfit(range(len(recent)), recent, 1)[0] if len(
            recent) >= 2 else 0
        return {
            "trend": "提升中" if slope > 0.005 else (
                "稳定" if abs(slope) <= 0.005 else "下降中"),
            "slope": round(float(slope), 5),
            "current": round(recent[-1], 4),
            "best_ever": round(self._best_clarity, 4),
            "improvement_from_baseline": round(
                recent[-1] - self._clarity_history[0], 4)
            if len(self._clarity_history) >= 2 else 0.0,
        }

    def get_stats(self) -> Dict[str, Any]:
        return {
            "step": self._step,
            "optimizations": len(self._trajectory),
            "best_clarity": round(self._best_clarity, 4),
            "clarity_history": self._clarity_history[-20:],
            "trend": self.get_clarity_trend(),
        }

    def reset(self):
        self._step = 0
        self._trajectory.clear()
        self._clarity_history.clear()
        self._best_clarity = 0.0
        self._best_state = {}
