from __future__ import annotations

from common.L3_0_base import BaseModule
import logging
from common.L1_0_definitions.brand import get_logger
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L3_0_base.base.module.system_registry import get_system

_logger = get_logger("touch_cognitive_bridge")

SENSATION_LABELS_CN = {
    "gentle_touch": "轻触",
    "firm_press": "按压",
    "heavy_impact": "重压",
    "smooth_glide": "滑动",
    "rough_scrape": "摩擦",
    "tap_tap": "敲击",
    "long_hold": "长按",
    "brush_stroke": "拂过",
}

SENSATION_FEEL_CN = {
    "gentle_touch": "轻柔",
    "firm_press": "坚实",
    "heavy_impact": "沉重",
    "smooth_glide": "顺滑",
    "rough_scrape": "粗糙",
    "tap_tap": "轻快",
    "long_hold": "执着",
    "brush_stroke": "轻盈",
}

EMOTION_SENSATION_MAP = {
    "gentle_touch": [("平静", 0.85), ("好奇", 0.40)],
    "firm_press": [("好奇", 0.70), ("平静", 0.45)],
    "heavy_impact": [("愤怒", 0.55), ("悲伤", 0.40)],
    "smooth_glide": [("喜悦", 0.70), ("平静", 0.55)],
    "rough_scrape": [("愤怒", 0.50), ("悲伤", 0.35)],
    "tap_tap": [("好奇", 0.65), ("喜悦", 0.45)],
    "long_hold": [("爱情", 0.55), ("平静", 0.50)],
    "brush_stroke": [("平静", 0.65), ("爱情", 0.45)],
}

SENSATION_NARRATIVE = {
    "gentle_touch": "感受到了轻柔的触碰，像是羽毛拂过皮肤。",
    "firm_press": "有力量的按压带来了明确的接触感，表面似乎在回应。",
    "heavy_impact": "沉重的压力让感知变得强烈，触觉信号密集涌入。",
    "smooth_glide": "指尖滑过光滑的表面，纹理均匀而流畅。",
    "rough_scrape": "粗糙的摩擦感传来，表面有不规则的颗粒感。",
    "tap_tap": "轻快的敲击节奏让注意力聚集在接触点上。",
    "long_hold": "持续按压中感受到表面的温度和微小的形变反馈。",
    "brush_stroke": "轻盈的拂动引发了微弱的触觉涟漪。",
}


def classify_touch_sensation(points, trail, gesture, pressure_grid) -> str:
    if not points and not trail:
        return "gentle_touch"

    forces = [p.get("force", 0.0) for p in points if "force" in p]
    avg_force = sum(forces) / len(forces) if forces else 0.0

    if gesture in ("swipe_left", "swipe_right", "swipe_up", "swipe_down"):
        dx = abs(trail[-1]["x"] - trail[0]["x"]) if len(trail) >= 2 else 0
        dy = abs(trail[-1]["y"] - trail[0]["y"]) if len(trail) >= 2 else 0
        speed = (dx + dy) * len(trail) / 20.0 if len(trail) > 0 else 0
        if speed > 0.06:
            return "rough_scrape" if avg_force > 0.5 else "smooth_glide"
        return "brush_stroke"

    if gesture == "tap":
        if avg_force > 0.6:
            return "heavy_impact"
        return "tap_tap"

    types = [p.get("type", "") for p in points]
    if "start" in types and "end" not in types:
        time_since_start = len(trail) * 0.05
        if time_since_start > 0.8 or len(trail) > 30:
            return "long_hold"
        if avg_force > 0.5:
            return "firm_press"
        return "gentle_touch"

    return "gentle_touch"


def build_touch_feature_vector(points, trail, gesture, sensation) -> np.ndarray:
    vec = np.zeros(256, dtype=np.float32)

    forces = [p.get("force", 0.3) for p in points if "force" in p]
    avg_force = sum(forces) / len(forces) if forces else 0.3

    trail_len = min(len(trail), 256)
    trail_speed = 0.0
    if trail_len >= 2:
        dx = trail[-1]["x"] - trail[0]["x"]
        dy = trail[-1]["y"] - trail[0]["y"]
        trail_speed = (dx * dx + dy * dy) ** 0.5 / max(trail_len, 1)

    vec[0] = min(avg_force * 1.5, 1.0)
    vec[1] = min(trail_speed * 40, 1.0)
    vec[2] = 1.0 if gesture in ("swipe_left", "swipe_right") else 0.0
    vec[3] = 1.0 if gesture in ("swipe_up", "swipe_down") else 0.0
    vec[4] = 1.0 if gesture == "tap" else 0.0
    vec[5] = 1.0 if len(points) > 0 else 0.0
    vec[6] = min(len(trail) / 60.0, 1.0)
    vec[7] = 0.5 + avg_force * 0.3

    sensation_idx = hash(sensation) % 240 + 8
    vec[sensation_idx % 256] = 0.7

    si_chars = sum(ord(c) for c in sensation) % 200 + 8
    vec[si_chars % 256] = 0.5

    return vec


def sensation_to_emotion_label(sensation: str) -> List[Tuple[str, float]]:
    return EMOTION_SENSATION_MAP.get(sensation, [("平静", 0.50)])


def sensation_to_narrative(sensation: str) -> str:
    return SENSATION_NARRATIVE.get(sensation, "触觉感知到了一种不易描述的接触。")


class TouchCognitiveBridge(BaseModule):
    def __init__(self):
        self._last_sensation: str = "gentle_touch"
        self._last_emotion: str = "平静"
        self._last_emotion_conf: float = 0.5
        self._last_narrative: str = ""
        self._cycle_count: int = 0
        self._sensation_history: List[str] = []

    def process_touch(self,
                      points: List[Dict],
                      trail: List[Dict],
                      gesture: str,
                      pressure_grid: List[List[float]],
                      ) -> Dict[str, Any]:
        self._cycle_count += 1

        sensation = classify_touch_sensation(points, trail, gesture, pressure_grid)
        self._last_sensation = sensation
        self._sensation_history.append(sensation)
        if len(self._sensation_history) > 20:
            self._sensation_history = self._sensation_history[-20:]

        feel_text = SENSATION_FEEL_CN.get(sensation, "未知")
        label_text = SENSATION_LABELS_CN.get(sensation, sensation)

        feature_vec = build_touch_feature_vector(points, trail, gesture, sensation)

        emotions = sensation_to_emotion_label(sensation)
        self._last_emotion = emotions[0][0]
        self._last_emotion_conf = emotions[0][1]

        narrative = sensation_to_narrative(sensation)
        self._last_narrative = narrative

        try:
            from common.L4_0_engines.api.core_modules.stream_server_core import STATE
            with STATE.get("touch_lock", __import__("threading").Lock()):
                ts = STATE.get("touch_state", {})
                if isinstance(ts, dict):
                    ts["sensation"] = sensation
                    ts["sensation_label"] = label_text
                    ts["sensation_feel"] = feel_text
                    ts["emotion"] = self._last_emotion
                    ts["emotion_conf"] = self._last_emotion_conf
                    ts["narrative"] = narrative
                    ts["feature_vec"] = feature_vec.tolist()[:16]
        except Exception as e:
            _logger.warning("process_touch 执行失败: %s", e)

        if self._cycle_count % 10 == 0:
            try:
                self._inject_to_consciousness(feature_vec, sensation, narrative)
            except Exception as e:
                _logger.warning("意识注入失败: %s", e)

        return {
            "sensation": sensation,
            "sensation_label": label_text,
            "sensation_feel": feel_text,
            "emotion": self._last_emotion,
            "emotion_conf": round(self._last_emotion_conf, 2),
            "narrative": narrative,
            "cycle": self._cycle_count,
            "feature_preview": feature_vec.tolist()[:8],
        }

    def _inject_to_consciousness(self, feature_vec, sensation, narrative):
        try:
            system = get_system()
            orch = getattr(system, "learn_orchestrator", None) if system else None
            if orch is None:
                return
            conscious = getattr(orch, "_consciousness", None)
            if conscious is not None:
                conscious.update(feature_vec)

            if self._cycle_count % 30 == 0 and sensation != self._sensation_history[0] if self._sensation_history else True:
                orch.run_learn_cycle(
                    goal=f"触觉感知: {SENSATION_LABELS_CN.get(sensation, sensation)}",
                    source_type="explore",
                    sensory_input=feature_vec,
                    user_instruction=narrative,
                )
                _logger.info("[触觉→认知] 感觉=%s 情绪=%s 注入256D特征+学习循环",
                             sensation, self._last_emotion)
        except Exception as e:
            _logger.warning("[触觉→认知] 注入跳过: %s", e)


TOUCH_BRIDGE = TouchCognitiveBridge()


def get_touch_cognitive_bridge() -> TouchCognitiveBridge:
    return TOUCH_BRIDGE
