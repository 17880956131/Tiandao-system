r"""
感受记忆（QualiaMemory）— 从 dynamic.py 下沉的共享层组件

原始位置: src/whole_brain/assembler/dynamic.py
  - _update_qualia_memory (L2489-L2550)
  - _apply_qualia_preference (L2552-L2600)

职责:
  1. 记录每次刺激的"感受"——刺激类型、强度、产生的情绪、ECI 变化
  2. FIFO 队列管理感受记忆，支持内存溢出保护
  3. 基于感受偏好计算满足度，驱动行为选择（savor / maintain / explore / seeking）

这是 L4 意识共享层（common/L4_0_engines）的独立组件，不依赖任何基类，
可被 whole_brain/assembler/dynamic.py 或任何上层模块直接实例化使用。
"""

from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
from typing import Any, Dict, List

_logger = get_logger("qualia")

# ---------------------------------------------------------------------------
# 默认偏好字典（正 → 喜欢，负 → 厌恶，0 → 中性）
# ---------------------------------------------------------------------------
_DEFAULT_PREFERENCE: Dict[str, float] = {
    "joy": 0.5,
    "interest": 0.4,
    "surprise": 0.3,
    "sadness": -0.3,
    "fear": -0.4,
    "anger": -0.3,
    "disgust": -0.5,
    "neutral": 0.0,
    "hope": 0.2,
    "relaxation": 0.3,
    "concern": -0.1,
    "positive": 0.3,
    "negative": -0.3,
}

# 满足度滑动平均系数
_SATISFACTION_EMA_ALPHA: float = 0.3
# 计算历史平均偏好时回溯的最近条目数
_RECENT_WINDOW: int = 5

# qualia_action 阈值
_SATISFACTION_THRESHOLD_SAVOR: float = 0.3
_SATISFACTION_THRESHOLD_MAINTAIN: float = -0.2
_SATISFACTION_THRESHOLD_EXPLORE: float = -0.5


class QualiaMemory:
    """感受记忆系统 —— 独立可测试的共享层组件。

    记录每次刺激的主观感受，通过 FIFO 队列维护短期记忆，
    基于感受偏好计算满足度，并据此输出行为建议。

    使用示例::

        qm = QualiaMemory(memory_size=50, initial_satisfaction=0.0)
        result = qm.update(
            state={"emotion_state": {"label": "joy", "valence": 0.6}},
            eci=0.75, energy_budget=120.0,
            energy_sense_of_crisis=0.2, total_ticks=42,
        )
        pref = qm.apply_preference(state)
    """

    # ------------------------------------------------------------------
    # 构造
    # ------------------------------------------------------------------

    def _load_emotion_config(self) -> Dict[str, float]:
        """P37: 从 YAML 配置加载情绪偏好（统一来源）"""
        try:
            import yaml, os
            config_path = os.path.join(
                os.path.dirname(__file__), "..", "..", "..", "..", "..", "..",
                "configs", "cognitive", "emotion_labels.yaml"
            )
            try:
                from common.L3_0_base.config.config_router import get_config_path
                routed = get_config_path("emotion_labels", required=False)
                if routed:
                    config_path = routed
            except Exception as e:  # noqa: BLE001 — L8
                _logger.warning("_load_emotion_config 执行失败: %s", e)
            if not os.path.exists(config_path):
                for root in [".", os.path.dirname(__file__)]:
                    candidate = os.path.join(root, "configs", "cognitive",
                                             "emotion_labels.yaml")
                    if os.path.exists(candidate):
                        config_path = os.path.abspath(candidate)
                        break
            with open(config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
            emotions = config.get("emotions", {})
            return {k: v.get("preference", 0.0) for k, v in emotions.items()}
        except Exception as e:
            _logger.warning("_load_emotion_config 执行失败: %s", e)
        # 硬编码回退（保持向后兼容）
        return {
            "joy": 0.5, "interest": 0.4, "surprise": 0.3,
            "sadness": -0.3, "fear": -0.4, "anger": -0.3,
            "disgust": -0.5, "neutral": 0.0,
            "hope": 0.2, "relaxation": 0.3, "concern": -0.1,
            "positive": 0.3, "negative": -0.3,
        }

    def __init__(
        self,
        memory_size: int = 50,
        initial_satisfaction: float = 0.0,
        preference: Dict[str, float] | None = None,
    ) -> None:
        self._memory: List[Dict[str, Any]] = []
        self._memory_size: int = max(1, int(memory_size))
        self._satisfaction: float = float(initial_satisfaction)
        self._preference: Dict[str, float] = dict(
            preference if preference is not None else self._load_emotion_config()
        )

    # ------------------------------------------------------------------
    # 公共方法
    # ------------------------------------------------------------------

    def update(
        self,
        state: Dict[str, Any],
        eci: float,
        energy_budget: float,
        energy_sense_of_crisis: float,
        total_ticks: int,
    ) -> Dict[str, Any]:
        """处理一个 tick，写入感受记忆并更新满足度。

        参数:
            state: 当前状态字典，包含 emotion_state/emotion,
                   stimulus_intensity, input_modalities
            eci: 当前 ECI 值
            energy_budget: 当前能量预算
            energy_sense_of_crisis: 当前危机感
            total_ticks: 当前 tick 计数

        返回:
            包含当前情绪、效价、唤醒度、偏好值、满足度等信息的字典
        """
        # ---- 提取情绪 ----
        emotion = state.get("emotion_state") or state.get("emotion")
        emotion_label = "neutral"
        emotion_valence = 0.0
        emotion_arousal = 0.3

        if emotion:
            if isinstance(emotion, dict):
                emotion_label = emotion.get("label", "neutral")
                emotion_valence = float(emotion.get("valence", 0.0))
                emotion_arousal = float(emotion.get("arousal", 0.3))
            elif hasattr(emotion, "label"):
                emotion_label = getattr(emotion, "label", "neutral")
                emotion_valence = float(getattr(emotion, "valence", 0.0))
                emotion_arousal = float(getattr(emotion, "arousal", 0.3))

        # ---- 提取刺激与模态 ----
        stimulus = float(state.get("stimulus_intensity", 0.0))
        active_modalities = state.get("input_modalities", [])

        # ---- 构造感受记忆条目 ----
        qualia_entry: Dict[str, Any] = {
            "tick": int(total_ticks),
            "modalities": list(active_modalities) if active_modalities else [],
            "stimulus": stimulus,
            "emotion_label": emotion_label,
            "valence": emotion_valence,
            "arousal": emotion_arousal,
            "eci": float(eci),
            "energy": float(energy_budget),
            "crisis": float(energy_sense_of_crisis),
        }

        # ---- FIFO 入队 ----
        self._memory.append(qualia_entry)
        if len(self._memory) > self._memory_size:
            self._memory.pop(0)

        # ---- 计算满足度 ----
        current_pref = self._preference.get(emotion_label, 0.0)

        if self._memory:
            recent_prefs = [
                self._preference.get(q["emotion_label"], 0.0)
                for q in self._memory[-_RECENT_WINDOW:]
            ]
            avg_pref = sum(recent_prefs) / len(recent_prefs)
        else:
            avg_pref = 0.0

        # 滑动平均更新
        self._satisfaction = (
            (1.0 - _SATISFACTION_EMA_ALPHA) * self._satisfaction
            + _SATISFACTION_EMA_ALPHA * (current_pref - avg_pref)
        )

        return {
            "current_emotion": emotion_label,
            "current_valence": emotion_valence,
            "current_arousal": emotion_arousal,
            "qualia_preference": current_pref,
            "satisfaction": self._satisfaction,
            "memory_size": len(self._memory),
            "recent_emotions": [q["emotion_label"] for q in self._memory[-_RECENT_WINDOW:]],
        }

    def apply_preference(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """基于当前满足度输出行为建议。

        策略:
            - satisfaction > 0.3  → savor    (享受当下)
            - satisfaction > -0.2 → maintain (正常运作)
            - satisfaction > -0.5 → explore  (主动寻求改变)
            - satisfaction <= -0.5 → seeking (强烈寻求新刺激)

        参数:
            state: 当前状态（保留接口，当前未使用内部字段）

        返回:
            包含 qualia_action, seek_boost, satisfaction, desired_emotion, reason
        """
        satisfaction = self._satisfaction

        if satisfaction > _SATISFACTION_THRESHOLD_SAVOR:
            qualia_action = "savor"
            seek_boost = 0.0
            reason = f"感受良好(satis={satisfaction:.2f})，享受当下"
        elif satisfaction > _SATISFACTION_THRESHOLD_MAINTAIN:
            qualia_action = "maintain"
            seek_boost = 0.2
            reason = f"感受中性(satis={satisfaction:.2f})，正常运作"
        elif satisfaction > _SATISFACTION_THRESHOLD_EXPLORE:
            qualia_action = "explore"
            seek_boost = 0.5
            reason = f"感受不佳(satis={satisfaction:.2f})，主动寻求改变"
        else:
            qualia_action = "seeking"
            seek_boost = 1.0
            reason = f"感受极差(satis={satisfaction:.2f})，强烈寻求新刺激"

        # 找出记忆中最偏好的情绪
        desired_emotion = "neutral"
        if self._memory:
            memory_prefs = [
                (q["emotion_label"], self._preference.get(q["emotion_label"], 0.0))
                for q in self._memory
            ]
            if memory_prefs:
                desired_emotion = max(memory_prefs, key=lambda x: x[1])[0]

        return {
            "qualia_action": qualia_action,
            "seek_boost": seek_boost,
            "satisfaction": satisfaction,
            "desired_emotion": desired_emotion,
            "reason": reason,
        }

    # ------------------------------------------------------------------
    # 属性访问
    # ------------------------------------------------------------------

    @property
    def satisfaction(self) -> float:
        return self._satisfaction

    @property
    def memory_size(self) -> int:
        return len(self._memory)

    @property
    def memory(self) -> List[Dict[str, Any]]:
        return list(self._memory)

    @property
    def preference(self) -> Dict[str, float]:
        return dict(self._preference)
