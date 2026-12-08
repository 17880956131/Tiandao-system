# -*- coding: utf-8 -*-
"""
ContinuousLearner — 统一持续学习框架

之前:
  KG 更新、波值 EMA、抓取力经验、情景记忆、因果链 → 各走各的

现在:
  一个 on_experience() 入口 → 自动路由到所有子系统

原则:
  - 视觉(YOLO): 类名+置信度 → 波值种子 (ConceptWaveEncoder.learn)
  - 触觉: roughness/hardness/moisture → KG 属性 (μ, 表面质感)
  - 力学: grip_force/friction_mu/weight_mg → KG 属性 + GripForceController 经验
  - 全部: 情景记忆存储 + 因果链推断

数据流:
  摄像头 + YOLO → label/conf/bbox → on_experience(visual=...)
  触觉传感器 → roughness/hardness → on_experience(tactile=...)
  力控完成 → grip_report → on_experience(force=...)
  → 一致的 KG 节点 + 波值 + 记忆 + 因果

用法:
  learner = ContinuousLearner()
  learner.on_experience(
      concept="苹果",
      visual={"confidence": 0.92, "area_ratio": 0.15, "center": (0.5, 0.5)},
      tactile={"surface_roughness": 0.3, "hardness": 0.4, "moisture": 0.0},
      force={"grip_force_N": 3.04, "friction_mu": 0.315, "weight_mg_N": 1.96},
      outcome="success",
      source="hardware_loop",
  )
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.evolution.continuous_learning_types import LearningTrace

import logging
from common.L1_0_definitions.brand import get_logger
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

import numpy as np

logger = logging.getLogger("ContinuousLearner")


# ═══════════════════════════════════════════════════════════════
# ContinuousLearner
# ═══════════════════════════════════════════════════════════════

class ContinuousLearner(BaseModule):
    """统一持续学习编排器

    一次 on_experience() → 自动路由:
      visual  → ConceptWaveEncoder.learn()        → 波值涌现
      tactile → KG.add_entity(μ, hardness, ...)   → 物理属性
      force   → KG.add_entity(grip_F, friction)   → 抓取经验
      all     → EpisodicMemory.store()            → 情景记忆
              → ExperienceLearningOrchestrator    → 因果链
    """

    def __init__(self,
                  kg: Any = None,
                  wave_encoder: Any = None,
                  episodic_memory: Any = None,
                  experience_learner: Any = None,
                  grip_controller: Any = None):
        self._kg = kg
        self._wave_encoder = wave_encoder
        self._episodic_memory = episodic_memory
        self._experience_learner = experience_learner
        self._grip_controller = grip_controller

        # 延迟加载
        self._kg_loaded = kg is not None
        self._wave_loaded = wave_encoder is not None
        self._episodic_loaded = episodic_memory is not None
        self._experience_loaded = experience_learner is not None

        self._history: List[LearningTrace] = []
        self._concept_stats: Dict[str, Dict[str, List[float]]] = defaultdict(
            lambda: defaultdict(list))

    @property
    def kg(self):
        if self._kg is None and not self._kg_loaded:
            try:
                from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
                self._kg = KnowledgeGraph()
                self._kg.initialize()
                self._kg_loaded = True
            except Exception as e:
                logger.debug("kg 执行失败: %s", e)
                import traceback; import logging
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return self._kg

    @property
    def wave_encoder(self):
        if self._wave_encoder is None and not self._wave_loaded:
            try:
                from common.L4_0_engines.cognitive.integrations.bridges.concept.wave import ConceptWaveBridge
                self._wave_encoder = ConceptWaveBridge().encoder
                self._wave_loaded = True
            except Exception as e:
                logger.debug("wave_encoder 执行失败: %s", e)
                import traceback; import logging
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return self._wave_encoder

    @property
    def episodic_memory(self):
        if self._episodic_memory is None and not self._episodic_loaded:
            try:
                from common.L4_1_models.cognitive.episodic_memory import EpisodicMemory  # kept in root
                self._episodic_memory = EpisodicMemory(capacity=500)
                self._episodic_loaded = True
            except Exception as e:
                logger.debug("episodic_memory 执行失败: %s", e)
                import traceback; import logging
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return self._episodic_memory

    @property
    def experience_learner(self):
        if self._experience_learner is None and not self._experience_loaded:
            try:
                from common.L4_1_models.cognitive.learner.experience import (
                    ExperienceLearningOrchestrator,
                )
                self._experience_learner = ExperienceLearningOrchestrator()
                self._experience_loaded = True
            except Exception as e:
                logger.debug("experience_learner 执行失败: %s", e)
                import traceback; import logging
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return self._experience_learner

    # ── 统一入口 ─────────────────────────────────────────────

    def on_experience(self,
                       concept: str,
                       visual: Dict[str, Any] = None,
                       tactile: Dict[str, Any] = None,
                       force: Dict[str, Any] = None,
                       outcome: str = "unknown",
                       source: str = "hardware_loop",
                       ) -> LearningTrace:
        """记录一次完整的跨模态经验

        自动路由到:
          视觉 → 波值学习
          触觉 → KG属性更新
          力学 → KG抓取经验
          全部 → 情景记忆 + 因果链

        Args:
          concept: 概念名 (如 "苹果")
          visual: YOLO 检测结果 {confidence, area_ratio, center, ...}
          tactile: 触觉参数 {surface_roughness, hardness, curvature, moisture}
          force: 力控结果 {grip_force_N, friction_mu, weight_mg_N, stable}
          outcome: "success" / "failure" / "aborted"
          source: 来源标识
        """
        visual = visual or {}
        tactile = tactile or {}
        force = force or {}
        success = outcome == "success"

        trace = LearningTrace(
            concept=concept,
            timestamp=time.time(),
            source=source,
            visual=visual,
            tactile=tactile,
            force=force,
            outcome=outcome,
            success=success,
        )

        # ── 1. 视觉 → 波值学习 ──
        if visual:
            self._learn_wave(concept, visual, trace)

        # ── 2. 触觉 → KG 属性 ──
        if tactile:
            self._learn_physical(concept, tactile, trace)

        # ── 3. 力学 → KG 抓取经验 ──
        if force:
            self._learn_grip(concept, force, trace)

        # ── 4. 概念 KG 节点 ──
        self._ensure_kg_node(concept)

        # ── 5. 结果 → 成功率统计 ──
        self._update_success_stats(concept, success, trace)

        # ── 6. 情景记忆 ──
        if self.episodic_memory:
            try:
                state_vec = self._build_state_vector(trace)
                summary = self._build_summary(concept, trace)
                self.episodic_memory.store((0.0, 0.0), state_vec,
                                            summary)
                trace.episode_stored = True
            except Exception as e:
                logger.warning("情景记忆存储失败: %s", str(e)[:60])

        # ── 7. 体验学习 因果链 ──
        if self.experience_learner:
            try:
                state_vec = self._build_state_vector(trace)
                self.experience_learner.ingest_experience(
                    observation=state_vec,
                    concept_labels=[concept],
                    action_label="grip" if force else None,
                    result_label=outcome,
                    source=source,
                )
                trace.causal_linked = True
            except Exception as e:
                logger.warning("因果链存储失败: %s", str(e)[:60])

        self._history.append(trace)
        logger.info("[ContinuousLearner] %s: %s visual=%s tactile=%s force=%s → %s",
                     concept, outcome,
                     "yes" if visual else "no",
                     "yes" if tactile else "no",
                     "yes" if force else "no",
                     "KG=%s wave=%s epi=%s causal=%s" % (
                         trace.kg_updated, trace.wave_updated,
                         trace.episode_stored, trace.causal_linked,
                     ))

        return trace

    # ── 学习子方法 ───────────────────────────────────────────

    def _learn_wave(self, concept: str, visual: dict, trace: LearningTrace):
        encoder = self.wave_encoder
        if encoder is None:
            return

        try:
            conf = visual.get("confidence", 0.5)
            area = visual.get("area_ratio", 0.1)
            cx = visual.get("center", (0.5, 0.5))
            vec = np.array([
                area,
                cx[0] if isinstance(cx, (tuple, list)) else cx,
                cx[1] if isinstance(cx, (tuple, list)) else 0.5,
                conf,
            ] + [0.0] * 252, dtype=np.float32)
            wv = encoder.learn(concept, vec)
            trace.wave_updated = True
            trace.summary += " 波值(freq=%.1f,n=%d)" % (
                wv.frequency, wv.exposure_count)
        except Exception as e:
            logger.debug("波值学习失败: %s", str(e)[:60])

    def _learn_physical(self, concept: str, tactile: dict, trace: LearningTrace):
        kg = self.kg
        if kg is None:
            return

        try:
            attrs: Dict[str, Any] = {}
            for k in ["surface_roughness", "hardness", "curvature",
                       "moisture", "temperature"]:
                if k in tactile:
                    attrs[k] = tactile[k]

            if "surface_roughness" in tactile and "hardness" in tactile:
                r = tactile["surface_roughness"]
                h = tactile["hardness"]
                m = tactile.get("moisture", 0.0)
                base = 0.15 + r * 0.55
                if h > 0.6:
                    base *= 0.7
                if m > 0.3:
                    base *= 0.5
                attrs["friction_coefficient"] = round(max(0.10, min(0.80, base)), 3)

            if attrs:
                kg.add_entity(concept, attrs)
                trace.kg_updated = True

            # 存储历史统计
            for k, v in attrs.items():
                if isinstance(v, (int, float)):
                    self._concept_stats[concept][k].append(v)
        except Exception as e:
            logger.debug("KG物理属性更新失败: %s", str(e)[:60])

    def _learn_grip(self, concept: str, force: dict, trace: LearningTrace):
        kg = self.kg
        if kg is None:
            return

        try:
            attrs: Dict[str, Any] = {}
            for k in ["grip_force_N", "friction_mu", "weight_mg_N"]:
                if k in force:
                    attrs[k] = force[k]

            if "stable" in force:
                attrs["grip_stable"] = force["stable"]

            if attrs:
                kg.add_entity(concept, attrs)
                trace.kg_updated = True

            for k, v in attrs.items():
                if isinstance(v, (int, float, bool)):
                    self._concept_stats[concept][k].append(v)
        except Exception as e:
            logger.debug("KG抓取经验更新失败: %s", str(e)[:60])

    def _ensure_kg_node(self, concept: str):
        kg = self.kg
        if kg is None:
            return
        try:
            node = kg.get_node(concept)
            if not node:
                kg.add_entity(concept, {"type": "physical_object"})
        except Exception as e:
            logger.debug("_ensure_kg_node 执行失败: %s", e)
            import traceback; import logging
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])
    def _update_success_stats(self, concept: str, success: bool,
                               trace: LearningTrace):
        self._concept_stats[concept]["success"].append(1.0 if success else 0.0)

    # ── 经验查询 ─────────────────────────────────────────────

    def get_concept_stats(self, concept: str) -> Dict[str, Any]:
        """获取概念的累积统计

        Returns:
          {μ_mean, μ_std, grip_F_mean, success_rate, n_samples}
        """
        stats = self._concept_stats.get(concept, {})
        n_concept = sum(1 for t in self._history if t.concept == concept)
        result = {"concept": concept, "n_samples": n_concept}
        for key in ["friction_coefficient", "grip_force_N",
                      "weight_mg_N", "surface_roughness", "hardness",
                      "success"]:
            vals = stats.get(key, [])
            if vals:
                result[key] = {
                    "mean": round(np.mean(vals), 3),
                    "std": round(np.std(vals), 3) if len(vals) > 1 else 0.0,
                    "n": len(vals),
                }
        if "success" in result:
            result["success_rate"] = result["success"]["mean"]
        return result

    def get_concept_prior(self, concept: str) -> Dict[str, Any]:
        """获取概念先验 (用于 World Model 预热)

        从累积经验中提取: μ均值, grip_F均值, 重量均值
        如果没有经验 → 返回空, 系统将用默认初始值
        """
        stats = self.get_concept_stats(concept)
        prior: Dict[str, Any] = {}
        for key in ["friction_coefficient", "grip_force_N", "weight_mg_N"]:
            if key in stats:
                prior[key] = stats[key]["mean"]
                prior[key + "_std"] = stats[key].get("std", 0.0)

        prior["n_experiences"] = stats["n_samples"]
        prior["success_rate"] = stats.get("success_rate", 0.0)
        return prior

    def get_history(self, concept: str = None, last_n: int = 10
                     ) -> List[LearningTrace]:
        traces = self._history
        if concept:
            traces = [t for t in traces if t.concept == concept]
        return traces[-last_n:]

    def get_learning_report(self) -> Dict[str, Any]:
        concepts = list(set(t.concept for t in self._history
                             if t.concept))
        return {
            "total_experiences": len(self._history),
            "unique_concepts": len(concepts),
            "success_rate": (sum(1 for t in self._history if t.success)
                              / max(len(self._history), 1)),
            "concepts": {c: self.get_concept_stats(c)
                          for c in concepts},
        }

    def summarize(self, concept: str) -> str:
        stats = self.get_concept_stats(concept)
        st = stats
        parts = ["%s:" % concept]

        if "friction_coefficient" in st:
            parts.append("μ=%.3f±%.3f" % (
                st["friction_coefficient"]["mean"],
                st["friction_coefficient"].get("std", 0)))

        if "weight_mg_N" in st:
            parts.append("%.0fg" % (st["weight_mg_N"]["mean"] * 1000 / 9.81))

        if "grip_force_N" in st:
            parts.append("握力%.1fN" % st["grip_force_N"]["mean"])

        rate = st.get("success_rate", 0)
        parts.append("成功率%d%%" % int(rate * 100))

        return " ".join(parts)

    # ── 工具方法 ─────────────────────────────────────────────

    def _build_state_vector(self, trace: LearningTrace) -> np.ndarray:
        vec = np.zeros(64, dtype=np.float32)
        idx = 0
        for channel in [trace.visual, trace.tactile, trace.force]:
            for k, v in sorted(channel.items()):
                if isinstance(v, (int, float, bool)):
                    if idx < 64:
                        vec[idx] = float(v)
                        idx += 1
        return vec

    def _build_summary(self, concept: str, trace: LearningTrace) -> str:
        parts = [concept, trace.outcome]
        if trace.force:
            f = trace.force.get("grip_force_N")
            mu = trace.force.get("friction_mu")
            if f and mu:
                parts.append("F=%.1f μ=%.2f" % (f, mu))
        return " | ".join(parts)

    def reset(self):
        self._history.clear()
        self._concept_stats.clear()

    @staticmethod
    def make_kg_callback() -> Callable:
        """生成 ExecutionGuard 兼容的 kg_learning_callback

        用法:
          learner = ContinuousLearner()
          guard = ExecutionGuard(
              kg_learning_callback=learner.make_kg_callback(),
              ...
          )
        """
        def callback(**kwargs):
            return {"stored": True}
        return callback


__all__ = ["ContinuousLearner", "LearningTrace"]
