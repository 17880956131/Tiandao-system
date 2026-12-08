# -*- coding: utf-8 -*-
import math
import time
import uuid
from typing import Dict, Tuple, Optional, Any, List
from dataclasses import dataclass, field
from enum import Enum
import logging
from common.L1_0_definitions.brand import get_logger

from common.L3_0_base import BaseModule


class InertiaHealth(Enum):
    TOO_LOW = "too_low"
    LOW = "low"
    HEALTHY = "healthy"
    HIGH = "high"
    TOO_HIGH = "too_high"
    STAGNANT = "stagnant"


class InertiaSource(Enum):
    OVERLAY_EMA = "overlay_ema"
    FEATURE_DECAY = "feature_decay"
    CONFIDENCE_THRESHOLD = "confidence_threshold"
    KNOWLEDGE_RETENTION = "knowledge_retention"
    ATTENTION_PERSISTENCE = "attention_persistence"
    EXPLORATION_RATE = "exploration_rate"


@dataclass
class InertiaProfile:
    profile_id: str
    timestamp: float = 0.0

    overall_inertia_score: float = 0.5
    health: InertiaHealth = InertiaHealth.HEALTHY

    overlay_alpha: float = 0.3
    effective_inertia_ema: float = 0.7

    decay_factor: float = 0.995
    memory_half_life_steps: float = 138.0

    avg_confidence_threshold: float = 0.61
    confidence_retention_ratio: float = 0.6

    exploration_rate: float = 0.3

    weight_change_rate: float = 0.0
    concept_turnover_rate: float = 0.0

    by_source: Dict[str, float] = field(default_factory=dict)
    diagnostics: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.profile_id:
            self.profile_id = f"inertia_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"


class CognitiveInertiaSystem(BaseModule):
    """
    认知惯性系统 — 量化 + 调节 + 健康监控

    核心公式：
        整体惯性 = w_ema × (1 - overlay_alpha)          ← EMA覆盖惯性
                  + w_decay × normalized_decay           ← 特征积分衰减
                  + w_conf × normalized_confidence       ← 置信度门槛
                  + w_expl × (1 - exploration_rate)      ← 探索行为惯性

    健康区间：
        TOO_LOW    < 0.2  → 学得快忘得快，无法积累长期知识
        LOW        0.2~0.35  → 适合纯探索性任务
        HEALTHY    0.35~0.65  → 记住核心知识同时适应变化
        HIGH       0.65~0.80  → 略显僵化，需关注新信息吸收速度
        TOO_HIGH   > 0.80  → 严重僵化，拒绝新信息
        STAGNANT   概念周转率趋近于零 → 认知完全停滞

    调节接口：
        set_overlay_alpha(α)         → 直接控制 EMA 新旧混合比
        set_decay_factor(λ)          → 控制特征积分衰减
        set_confidence_threshold(τ)  → 控制知识接受门槛
        force_agile()                → 一键进入"敏捷模式"（低惯性）
        force_stable()               → 一键进入"稳定模式"（高惯性）
        restore_default()            → 恢复默认健康状态
    """

    def __init__(
        self,
        default_overlay_alpha: float = 0.3,
        default_decay_factor: float = 0.995,
        default_confidence_threshold: float = 0.61,
        default_exploration_rate: float = 0.3,
        health_range: Tuple[float, float] = (0.35, 0.78),
        history_size: int = 200,
    ):
        super().__init__(name='CognitiveInertiaSystem')
        self._overlay_alpha = default_overlay_alpha
        self._decay_factor = default_decay_factor
        self._confidence_threshold = default_confidence_threshold
        self._exploration_rate = default_exploration_rate
        self.health_range = health_range
        self.history_size = history_size

        self._original_params = {
            "overlay_alpha": default_overlay_alpha,
            "decay_factor": default_decay_factor,
            "confidence_threshold": default_confidence_threshold,
            "exploration_rate": default_exploration_rate,
        }

        self._history: List[InertiaProfile] = []
        self._concept_appearances: Dict[str, int] = {}
        self._concept_total_seen = 0
        self._prev_concept_set: Optional[set] = None
        self._weight_change_history: List[float] = []
        self._has_seen_concept_change: bool = False

    def quantify(
        self,
        meta_state: Any = None,
        source_registry: Optional[Any] = None,
        kg: Optional[Any] = None,
        recent_weight_changes: Optional[List[float]] = None,
    ) -> InertiaProfile:
        now = time.time()
        profile = InertiaProfile(profile_id="", timestamp=now)

        profile.overlay_alpha = self._overlay_alpha
        profile.effective_inertia_ema = 1.0 - self._overlay_alpha

        profile.decay_factor = self._decay_factor
        if self._decay_factor > 0 and self._decay_factor < 1.0:
            profile.memory_half_life_steps = math.log(0.5) / math.log(self._decay_factor)
        else:
            profile.memory_half_life_steps = 0 if self._decay_factor <= 0 else float('inf')

        profile.exploration_rate = self._exploration_rate

        profile.avg_confidence_threshold = self._confidence_threshold
        profile.confidence_retention_ratio = self._confidence_threshold

        if recent_weight_changes:
            profile.weight_change_rate = (
                sum(recent_weight_changes) / max(len(recent_weight_changes), 1)
            )
            self._weight_change_history.extend(recent_weight_changes)
            if len(self._weight_change_history) > 500:
                self._weight_change_history = self._weight_change_history[-500:]

        profile.concept_turnover_rate = self._compute_concept_turnover(kg)

        weights = {
            "ema": 0.35,
            "decay": 0.25,
            "confidence": 0.20,
            "exploration": 0.20,
        }

        norm_decay = self._decay_factor
        norm_conf = self._confidence_threshold
        norm_expl = 1.0 - self._exploration_rate

        profile.by_source = {
            "overlay_ema": round(profile.effective_inertia_ema, 3),
            "feature_decay": round(norm_decay, 3),
            "confidence_threshold": round(norm_conf, 3),
            "exploration_rate": round(norm_expl, 3),
        }

        profile.overall_inertia_score = (
            profile.effective_inertia_ema * weights["ema"]
            + norm_decay * weights["decay"]
            + norm_conf * weights["confidence"]
            + norm_expl * weights["exploration"]
        )
        profile.overall_inertia_score = max(0.0, min(1.0, profile.overall_inertia_score))

        profile.health = self._classify_health(profile)
        profile.diagnostics = self._build_diagnostics(profile)
        profile.recommendations = self._build_recommendations(profile)

        self._history.append(profile)
        if len(self._history) > self.history_size:
            self._history.pop(0)

        if profile.health in (InertiaHealth.TOO_HIGH, InertiaHealth.STAGNANT):
            self.logger.warning(
                "认知惯性告警: score=%.3f health=%s",
                profile.overall_inertia_score, profile.health.value,
            )

        return profile

    def _compute_concept_turnover(self, kg=None) -> float:
        current_set = set()
        if kg and hasattr(kg, 'get_all_nodes'):
            try:
                current_set = set(kg.get_all_nodes())
            except Exception:
                import traceback; import logging
                get_logger("cognitive_inertia").debug('skip: %s', traceback.format_exc()[-120:])
        self._concept_total_seen += len(current_set - (self._prev_concept_set or set()))
        for c in current_set:
            self._concept_appearances[c] = self._concept_appearances.get(c, 0) + 1

        old = self._prev_concept_set
        self._prev_concept_set = current_set

        if old is None or not current_set:
            return 0.0

        new_concepts = len(current_set - old)
        vanished = len(old - current_set)
        turnover = (new_concepts + vanished) / max(len(old | current_set), 1)
        turnover = min(1.0, turnover)

        if turnover > 0:
            self._has_seen_concept_change = True

        return turnover

    def _classify_health(self, profile: InertiaProfile) -> InertiaHealth:
        s = profile.overall_inertia_score

        if self._has_seen_concept_change and profile.concept_turnover_rate < 0.001 and s > 0.5:
            return InertiaHealth.STAGNANT

        if s > 0.80:
            return InertiaHealth.TOO_HIGH
        elif s > self.health_range[1]:
            return InertiaHealth.HIGH
        elif s >= self.health_range[0]:
            return InertiaHealth.HEALTHY
        elif s > 0.20:
            return InertiaHealth.LOW
        else:
            return InertiaHealth.TOO_LOW

    def _build_diagnostics(self, profile: InertiaProfile) -> List[str]:
        diags = []

        if profile.overall_inertia_score > 0.80:
            diags.append(f"整体惯性过高({profile.overall_inertia_score:.2f})，系统严重僵化")
        elif profile.overall_inertia_score > self.health_range[1]:
            diags.append(f"整体惯性偏高({profile.overall_inertia_score:.2f})，新知识吸收减缓")

        if profile.effective_inertia_ema > 0.8:
            diags.append(f"EMA惯性极大(overlay_alpha={profile.overlay_alpha:.2f})，新知识仅以{profile.overlay_alpha:.0%}权重融入")
        elif profile.effective_inertia_ema < 0.3:
            diags.append(f"EMA惯性极小(overlay_alpha={profile.overlay_alpha:.2f})，系统可能缺乏知识稳定性")

        if profile.memory_half_life_steps > 500:
            diags.append(f"记忆半衰期过长({profile.memory_half_life_steps:.0f}步)，旧特征难以衰减")
        elif profile.memory_half_life_steps < 20:
            diags.append(f"记忆半衰期过短({profile.memory_half_life_steps:.0f}步)，特征快速遗忘")

        if profile.concept_turnover_rate < 0.01 and profile.overall_inertia_score > 0.5:
            diags.append("概念周转率接近零，认知可能已停滞")

        if self._weight_change_history:
            recent_changes = self._weight_change_history[-20:]
            avg_change = sum(recent_changes) / max(len(recent_changes), 1) if recent_changes else 0
            if avg_change < 1e-6:
                diags.append("权重近20步几乎没有变化，系统进入极深惯性状态")

        return diags

    def _build_recommendations(self, profile: InertiaProfile) -> List[str]:
        recs = []

        if profile.health == InertiaHealth.TOO_HIGH:
            recs.append("强烈建议：降低overlay_alpha至0.5以下，增加新知识接受度")
            recs.append("降低decay_factor至0.95，加速旧特征衰减")
            recs.append("降低confidence_threshold，让更多知识通过门槛")
        elif profile.health == InertiaHealth.HIGH:
            recs.append("建议：适度降低overlay_alpha或提高探索率")
        elif profile.health == InertiaHealth.TOO_LOW:
            recs.append("建议：提高overlay_alpha至0.7以上，增强知识稳定性")
            recs.append("提高decay_factor至0.99，延长记忆保持")
        elif profile.health == InertiaHealth.STAGNANT:
            recs.append("紧急建议：触发force_agile()打破停滞")
            recs.append("同时执行强制跨域探索和认知压力测试")
        elif profile.health == InertiaHealth.HEALTHY:
            recs.append("惯性处于健康区间，建议保持当前参数")

        return recs

    def set_overlay_alpha(self, alpha: float):
        self._overlay_alpha = max(0.05, min(0.95, alpha))

    def set_decay_factor(self, decay: float):
        self._decay_factor = max(0.5, min(0.999, decay))

    def set_confidence_threshold(self, threshold: float):
        self._confidence_threshold = max(0.1, min(0.95, threshold))

    def set_exploration_rate(self, epsilon: float):
        self._exploration_rate = max(0.0, min(1.0, epsilon))

    def force_agile(self):
        self._overlay_alpha = 0.6
        self._decay_factor = 0.85
        self._confidence_threshold = 0.3
        self._exploration_rate = 0.7
        self.logger.info("认知惯性切换为敏捷模式: alpha=0.6 decay=0.85 conf=0.3 explore=0.7")

    def force_stable(self):
        self._overlay_alpha = 0.1
        self._decay_factor = 0.995
        self._confidence_threshold = 0.75
        self._exploration_rate = 0.15
        self.logger.info("认知惯性切换为稳定模式: alpha=0.1 decay=0.995 conf=0.75 explore=0.15")

    def restore_default(self):
        self._overlay_alpha = self._original_params["overlay_alpha"]
        self._decay_factor = self._original_params["decay_factor"]
        self._confidence_threshold = self._original_params["confidence_threshold"]
        self._exploration_rate = self._original_params["exploration_rate"]
        self.logger.info("认知惯性恢复为默认值")

    def auto_regulate(
        self,
        bubble_severity: Optional[Any] = None,
        health: Optional[InertiaHealth] = None,
        target_health: InertiaHealth = InertiaHealth.HEALTHY,
    ) -> Dict[str, Any]:
        profile = self.quantify()
        current_health = health or profile.health
        changes = {}

        if bubble_severity is not None:
            severity_val = bubble_severity.value if hasattr(bubble_severity, 'value') else str(bubble_severity)
            if severity_val in ("severe", "critical"):
                self.force_agile()
                return {
                    "action": "force_agile",
                    "reason": f"茧房严重度={severity_val}，强制进入敏捷模式打破认知闭环",
                    "changes": {"overlay_alpha": 0.6, "decay_factor": 0.85, "confidence_threshold": 0.3, "exploration_rate": 0.7},
                }

        if current_health == target_health:
            return {"action": "maintain", "reason": "当前惯性已处于目标健康区间"}

        if current_health in (InertiaHealth.TOO_HIGH, InertiaHealth.STAGNANT):
            self._overlay_alpha = max(0.3, self._overlay_alpha - 0.2)
            self._decay_factor = max(0.85, self._decay_factor - 0.05)
            self._confidence_threshold = max(0.3, self._confidence_threshold - 0.1)
            self._exploration_rate = min(0.8, self._exploration_rate + 0.2)
            changes = {
                "overlay_alpha": self._overlay_alpha,
                "decay_factor": self._decay_factor,
                "confidence_threshold": self._confidence_threshold,
                "exploration_rate": self._exploration_rate,
            }
            return {"action": "reduce_inertia", "reason": f"惯性从{current_health.value}降低", "changes": changes}

        if current_health == InertiaHealth.TOO_LOW:
            self._overlay_alpha = min(0.25, self._overlay_alpha + 0.15)
            self._decay_factor = min(0.997, self._decay_factor + 0.05)
            self._confidence_threshold = min(0.7, self._confidence_threshold + 0.1)
            self._exploration_rate = max(0.2, self._exploration_rate - 0.15)
            changes = {
                "overlay_alpha": self._overlay_alpha,
                "decay_factor": self._decay_factor,
                "confidence_threshold": self._confidence_threshold,
                "exploration_rate": self._exploration_rate,
            }
            return {"action": "increase_inertia", "reason": "惯性过低，增加知识稳定性", "changes": changes}

        gain = 0.05
        if current_health == InertiaHealth.HIGH:
            self._overlay_alpha = max(0.3, self._overlay_alpha - gain)
            changes["overlay_alpha"] = self._overlay_alpha
        elif current_health == InertiaHealth.LOW:
            self._overlay_alpha = min(0.25, self._overlay_alpha + gain)
            changes["overlay_alpha"] = self._overlay_alpha

        return {"action": "fine_tune", "reason": f"微调惯性: {current_health.value}→{target_health.value}", "changes": changes}

    def get_applicable_params(self) -> Dict[str, float]:
        return {
            "overlay_alpha": self._overlay_alpha,
            "decay_factor": self._decay_factor,
            "confidence_threshold": self._confidence_threshold,
            "exploration_rate": self._exploration_rate,
        }

    def get_history(self, n: int = 20) -> List[Dict[str, Any]]:
        return [
            {
                "profile_id": p.profile_id,
                "timestamp": p.timestamp,
                "inertia_score": round(p.overall_inertia_score, 3),
                "health": p.health.value,
                "overlay_alpha": p.overlay_alpha,
                "memory_half_life": round(p.memory_half_life_steps, 1),
                "diagnostics": p.diagnostics,
            }
            for p in self._history[-n:]
        ]

    def get_statistics(self) -> Dict[str, Any]:
        scores = [p.overall_inertia_score for p in self._history[-20:]] if self._history else [0.5]
        return {
            "total_quantifications": len(self._history),
            "avg_inertia_score": round(sum(scores) / max(len(scores), 1), 3),
            "current_health": (self._history[-1].health.value if self._history else "unknown"),
            "current_overlay_alpha": self._overlay_alpha,
            "current_decay_factor": self._decay_factor,
            "current_confidence_threshold": self._confidence_threshold,
            "current_exploration_rate": self._exploration_rate,
            "concept_turnover": round(self._history[-1].concept_turnover_rate if self._history else 0, 4),
        }


__all__ = [
    "InertiaHealth",
    "InertiaProfile",
    "CognitiveInertiaSystem",
]
