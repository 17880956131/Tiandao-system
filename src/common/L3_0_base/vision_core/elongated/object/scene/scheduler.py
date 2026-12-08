from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SceneProfile:
    profile_id: str = ""
    timestamp: float = 0.0
    n_objects: int = 0
    mean_aspect_ratio: float = 1.0
    median_aspect_ratio: float = 1.0
    p95_aspect_ratio: float = 1.0
    elongated_fraction: float = 0.0
    scene_complexity: float = 0.5
    should_enable_strip: bool = False
    confidence: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "id": self.profile_id[:12],
            "objects": self.n_objects,
            "mean_ar": round(self.mean_aspect_ratio, 2),
            "median_ar": round(self.median_aspect_ratio, 2),
            "p95_ar": round(self.p95_aspect_ratio, 2),
            "elongated_pct": round(self.elongated_fraction * 100, 1),
            "complexity": round(self.scene_complexity, 2),
            "enable_strip": self.should_enable_strip,
            "confidence": round(self.confidence, 3),
        }


@dataclass
class SchedulerDecision:
    decision_id: str = ""
    enable_strip_rcnn: bool = False
    primary_detector: str = "yolo"
    fallback_strip: bool = False
    fusion_strategy: str = "none"
    fusion_weights: Dict[str, float] = field(default_factory=dict)
    reason: str = ""
    profile_snapshot: Optional[SceneProfile] = None
    decision_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "id": self.decision_id[:12],
            "strip": self.enable_strip_rcnn,
            "primary": self.primary_detector,
            "fusion": self.fusion_strategy,
            "fusion_w": {
                k: round(v, 3) for k, v in self.fusion_weights.items()
            },
            "reason": self.reason[:100],
        }


class ElongatedObjectSceneScheduler:

    ENABLE_THRESHOLD_ELONGATED_FRACTION = 0.15
    ENABLE_THRESHOLD_MEAN_AR = 2.0
    ENABLE_THRESHOLD_P95_AR = 4.0
    ENABLE_THRESHOLD_CONFIDENCE = 0.3

    HYSTERESIS_ON_THRESHOLD = 0.12
    HYSTERESIS_OFF_THRESHOLD = 0.08

    FUSION_YOLO_WEIGHT = 0.55
    FUSION_STRIP_WEIGHT = 0.45

    def __init__(self, strip_plugin: Any = None,
                   yolo_detector: Any = None,
                   spatialclaw_kernel: Any = None,
                   enable_by_default: bool = False,
                   smoothing_window: int = 5,
                   cooldown_ms: float = 2000.0):
        self._strip_plugin = strip_plugin
        self._yolo = yolo_detector
        self._spatialclaw = spatialclaw_kernel
        self.enable_by_default = enable_by_default
        self.smoothing_window = smoothing_window
        self.cooldown_ms = cooldown_ms

        self._strip_enabled = enable_by_default
        self._scene_profiles: List[SceneProfile] = []
        self._decisions: List[SchedulerDecision] = []
        self._total_decisions = 0
        self._last_toggle_time = 0.0
        self._total_strip_enabled = 0
        self._total_strip_disabled = 0

    def analyze_scene(self, current_detections: List[Dict] = None,
                        yolo_result: Any = None,
                        image_array: np.ndarray = None,
                        metadata: Dict = None) -> SchedulerDecision:
        self._total_decisions += 1
        did = hashlib.md5(
            f"sched_{self._total_decisions}_{time.time_ns()}".encode(),
        ).hexdigest()[:12]
        t0 = time.time() * 1000

        boxes = current_detections or []

        aspect_ratios: List[float] = []
        for box in boxes:
            w = box.get("w", box.get("width", 1))
            h = box.get("h", box.get("height", 1))
            ratio = max(w, h) / max(min(w, h), 1)
            aspect_ratios.append(ratio)

        if yolo_result:
            if hasattr(yolo_result, "boxes"):
                for b in yolo_result.boxes:
                    bw = getattr(b, "w", getattr(b, "width", 1))
                    bh = getattr(b, "h", getattr(b, "height", 1))
                    aspect_ratios.append(max(bw, bh) / max(min(bw, bh), 1))
            elif isinstance(yolo_result, dict):
                for b in yolo_result.get("boxes", []):
                    bw = b.get("w", b.get("width", 1))
                    bh = b.get("h", b.get("height", 1))
                    aspect_ratios.append(max(bw, bh) / max(min(bw, bh), 1))

        if not aspect_ratios and image_array is not None:
            h, w = image_array.shape[:2] if len(image_array.shape) >= 2 else (1, 1)
            aspect_ratios.append(w / max(h, 1))

        if not aspect_ratios:
            aspect_ratios = [1.0]

        arr = np.array(aspect_ratios)
        mean_ar = float(np.mean(arr))
        median_ar = float(np.median(arr))
        p95_ar = float(np.percentile(arr, 95))
        elongated_count = np.sum(arr > 2.5)
        elongated_fraction = elongated_count / max(len(arr), 1)

        scene_complexity = self._estimate_complexity(boxes)

        should_enable = self._decide_enable(
            mean_ar, p95_ar, elongated_fraction, scene_complexity,
        )

        confidence = self._compute_decision_confidence(
            elongated_fraction, scene_complexity, len(aspect_ratios),
        )

        profile = SceneProfile(
            profile_id=did,
            timestamp=time.time(),
            n_objects=len(aspect_ratios),
            mean_aspect_ratio=mean_ar,
            median_aspect_ratio=median_ar,
            p95_aspect_ratio=p95_ar,
            elongated_fraction=elongated_fraction,
            scene_complexity=scene_complexity,
            should_enable_strip=should_enable,
            confidence=confidence,
            metadata=metadata or {},
        )
        self._scene_profiles.append(profile)

        if should_enable != self._strip_enabled:
            self._toggle_strip(should_enable)

        fusion_strategy = "none"
        fusion_weights: Dict[str, float] = {}
        primary = "yolo"

        if should_enable:
            primary = "fusion"
            fusion_strategy = "weighted_nms"
            fusion_weights = self._compute_fusion_weights(
                elongated_fraction, scene_complexity,
            )
        elif elongated_fraction > 0.05:
            primary = "yolo"
            fusion_strategy = "strip_as_fallback"
            fusion_weights = {"yolo": 0.85, "strip": 0.15}

        reason = self._compose_reason(
            should_enable, elongated_fraction, mean_ar, p95_ar, scene_complexity,
        )

        decision = SchedulerDecision(
            decision_id=did,
            enable_strip_rcnn=should_enable,
            primary_detector=primary,
            fallback_strip=fusion_strategy == "strip_as_fallback",
            fusion_strategy=fusion_strategy,
            fusion_weights=fusion_weights,
            reason=reason,
            profile_snapshot=profile,
            decision_ms=time.time() * 1000 - t0,
            metadata={"scene_objects": len(aspect_ratios)},
        )

        self._decisions.append(decision)
        return decision

    def _estimate_complexity(self, boxes: List[Dict]) -> float:
        if not boxes:
            return 0.5

        n_boxes = len(boxes)
        density = n_boxes

        class_variety = len(set(
            b.get("class_name", b.get("class", "?")) for b in boxes
        ))
        class_variety_norm = min(1.0, class_variety / 10.0)

        return min(1.0, (density * 0.6 + class_variety_norm * 0.4) / 30)

    def _decide_enable(self, mean_ar: float, p95_ar: float,
                         elongated_fraction: float,
                         scene_complexity: float) -> bool:
        if self.enable_by_default:
            return True

        if self._strip_enabled:
            return elongated_fraction >= self.HYSTERESIS_OFF_THRESHOLD

        signals = 0
        if elongated_fraction >= self.ENABLE_THRESHOLD_ELONGATED_FRACTION:
            signals += 1
        if mean_ar >= self.ENABLE_THRESHOLD_MEAN_AR:
            signals += 1
        if p95_ar >= self.ENABLE_THRESHOLD_P95_AR:
            signals += 1

        return signals >= 2

    def _compute_decision_confidence(self, elongated_fraction: float,
                                        scene_complexity: float,
                                        n_objects: int) -> float:
        base = 0.5

        if elongated_fraction > 0.3:
            base += 0.25
        elif elongated_fraction > 0.15:
            base += 0.15
        elif elongated_fraction > 0.05:
            base += 0.05

        if n_objects > 20:
            base += 0.10
        elif n_objects > 10:
            base += 0.05

        if scene_complexity > 0.7:
            base += 0.05

        return min(1.0, base)

    def _toggle_strip(self, enable: bool):
        now = time.time() * 1000
        if now - self._last_toggle_time < self.cooldown_ms:
            return

        self._strip_enabled = enable
        self._last_toggle_time = now

        if enable:
            self._total_strip_enabled += 1
        else:
            self._total_strip_disabled += 1

        if self._strip_plugin and enable:
            health = self._strip_plugin.health_check()
            if health.get("status") != "healthy":
                logger.warning("Strip R-CNN 未就绪, 跳过启用")
                self._strip_enabled = False

    def _compute_fusion_weights(self, elongated_fraction: float,
                                   complexity: float) -> Dict[str, float]:
        strip_weight = min(0.70, 0.35 + elongated_fraction * 0.5)
        strip_weight += complexity * 0.1
        strip_weight = min(0.70, strip_weight)
        yolo_weight = 1.0 - strip_weight

        return {"yolo": round(yolo_weight, 3), "strip": round(strip_weight, 3)}

    def _compose_reason(self, enable: bool, elongated_pct: float,
                          mean_ar: float, p95_ar: float,
                          complexity: float) -> str:
        if enable:
            return (
                f"细长目标占比 {elongated_pct:.1%} (mean_AR={mean_ar:.1f}, "
                f"P95={p95_ar:.1f}) → 启用Strip R-CNN"
            )
        if elongated_pct > 0.05:
            return (
                f"细长目标占比 {elongated_pct:.1%} (不满阈值 {self.ENABLE_THRESHOLD_ELONGATED_FRACTION:.0%}) "
                f"→ YOLO为主, Strip作为fallback"
            )
        return (
            f"场景正常 (AR={mean_ar:.1f}) → YOLO专用"
        )

    def get_current_state(self) -> Dict[str, Any]:
        recent_profiles = self._scene_profiles[-10:]
        return {
            "strip_enabled": self._strip_enabled,
            "total_decisions": self._total_decisions,
            "times_enabled": self._total_strip_enabled,
            "times_disabled": self._total_strip_disabled,
            "recent_elongated_pct": [
                round(p.elongated_fraction, 3) for p in recent_profiles
            ],
            "last_decision": (
                self._decisions[-1].to_dict() if self._decisions else None
            ),
            "cooldown_active": (
                (time.time() * 1000 - self._last_toggle_time) < self.cooldown_ms
            ),
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            **self.get_current_state(),
            "thresholds": {
                "elongated_fraction": self.ENABLE_THRESHOLD_ELONGATED_FRACTION,
                "mean_ar": self.ENABLE_THRESHOLD_MEAN_AR,
                "p95_ar": self.ENABLE_THRESHOLD_P95_AR,
                "hysteresis_on": self.HYSTERESIS_ON_THRESHOLD,
                "hysteresis_off": self.HYSTERESIS_OFF_THRESHOLD,
            },
            "fusion_defaults": {
                "yolo": self.FUSION_YOLO_WEIGHT,
                "strip": self.FUSION_STRIP_WEIGHT,
            },
        }


__all__ = [
    "ElongatedObjectSceneScheduler",
    "SceneProfile",
    "SchedulerDecision",
]
