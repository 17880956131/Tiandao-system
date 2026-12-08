# -*- coding: utf-8 -*-
"""桌宠流式形象表达映射 — 认知状态/回复语义 → 前端表现型表情与姿态。

背景:
  后端情绪标签体系（emotion_labels.yaml: joy/interest/... 学术标签, 含 valence/arousal）
  与前端 EMOTIONS（calm/happy/serious/curious/sleepy/laugh 表现型, 驱动眼睛颜色/光晕）
  + 姿态（idle/talk/laugh/think/wave/sleep/heart）不直接对应。

本模块把「认知状态 / 回复语义」推导成前端可直接渲染的表现型表情与姿态，
供流式生成器（chat.py / dashboard.py）下发 motion / emotion SSE 事件。

设计原则:
  - 零阻塞: 仅在流式生成器里做一次轻量纯函数推导。
  - L8 降级: 任何异常 → {'mood':'calm','pose':'idle','intensity':0.5}，原行为零回归。
"""

from typing import Any, Dict, Optional
import logging
_logger = logging.getLogger(__name__)

# 学术情绪标签 → 前端表现型表情（valence/arousal 维度聚类）
_ACADEMIC_TO_MOOD: Dict[str, str] = {
    # 正性
    "joy": "happy",
    "positive": "happy",
    "hope": "happy",
    "interest": "curious",
    "surprise": "curious",
    "relaxation": "calm",
    # 中性
    "neutral": "calm",
    "calm": "calm",
    # 负性
    "sadness": "serious",
    "fear": "serious",
    "anger": "serious",
    "disgust": "serious",
    "concern": "serious",
    "negative": "serious",
}

# 前端可渲染表情（白名单）
_VALID_MOODS = {"calm", "happy", "serious", "curious", "sleepy", "laugh"}
# 前端可渲染姿态（白名单；'talk' 由 text 事件在流中自行触发，此处只做特殊动作）
_VALID_POSES = {"idle", "talk", "laugh", "think", "wave", "sleep", "heart"}

# 关键词 → 姿态（回复语义驱动的特殊动作）
_POSE_KEYWORDS = (
    ("laugh", ("哈哈", "呵呵", "笑死", "笑哭", "哈哈哈哈", "😂", "😄", "😆", "哈哈哈")),
    ("think", ("思考", "想想", "让我想", "让我想想", "嗯…", "嗯...", "纠结", "琢磨", "犹豫")),
    ("sleep", ("困", "好困", "累", "睡觉", "晚安", "休息", "想睡")),
    ("heart", ("爱你", "喜欢你", "比心", "❤", "❤️", "么么", "抱抱", "亲亲")),
    ("wave", ("你好", "您好", "嗨", "hello", "hi", "再见", "拜拜", "欢迎")),
)

_DEFAULT: Dict[str, Any] = {"mood": "calm", "pose": "idle", "intensity": 0.5}


def _clamp01(v: Any, default: float = 0.5) -> float:
    if v is None:
        return default
    try:
        v = float(v)
    except (TypeError, ValueError) as e:
        _logger.warning("_clamp01 执行失败: %s", e)
        return default
    return 0.0 if v < 0 else (1.0 if v > 1 else v)


def _academic_to_mood(label: Optional[str]) -> Optional[str]:
    if not label:
        return None
    k = str(label).strip().lower()
    return _ACADEMIC_TO_MOOD.get(k)


def _mood_from_vea(valence: Optional[float], arousal: Optional[float]) -> str:
    """valence/arousal → 表现型表情（后端通用 fallback，无学术标签时使用）。"""
    v = _clamp01((float(valence) + 1) / 2) if valence is not None else 0.5  # [-1,1]→[0,1]
    a = _clamp01(arousal)
    if a >= 0.65:
        return "happy" if v >= 0.5 else "serious"
    if v >= 0.7:
        return "happy"
    if v <= 0.3:
        return "serious"
    if a <= 0.22:
        return "sleepy"
    return "calm"


def _pose_from_text(text: str) -> str:
    t = (text or "").strip().lower()
    if not t:
        return "idle"
    for pose, keys in _POSE_KEYWORDS:
        for k in keys:
            if k in t:
                return pose
    return "idle"


def derive_expression(
    text: str = "",
    *,
    emotion: Optional[Dict[str, Any]] = None,
    valence: Optional[float] = None,
    arousal: Optional[float] = None,
    energy: Optional[float] = None,
) -> Dict[str, Any]:
    """把认知状态/回复语义推导为前端表达信号（mood / pose / intensity）。

    Args:
        text: 回复文本（驱动特殊姿态与语义表情）。
        emotion: 后端结构化情绪 dict（可含 label/valence/arousal）。
        valence/arousal: 效价/唤醒度标量（作为 fallback 或强度）。
        energy: 认知能量（用于增强强度，可选）。

    Returns:
        前端可直接消费的 {mood, pose, intensity, valence, arousal}；
        异常时返回安全默认值 {'mood':'calm','pose':'idle','intensity':0.5}。
    """
    try:
        label = None
        if isinstance(emotion, dict):
            label = emotion.get("label") or emotion.get("emotion") or emotion.get("mood")
            valence = emotion.get("valence", valence)
            arousal = emotion.get("arousal", arousal)

        mood = _academic_to_mood(label)
        if mood is None:
            mood = _mood_from_vea(valence, arousal)
        if mood is None:
            mood = "calm"
        # 正性学术标签兜底入 happy 而非 curious（如 joy→happy 而非 curious）
        if label in ("joy", "positive", "hope") and mood == "curious":
            mood = "happy"

        pose = _pose_from_text(text)
        if pose == "laugh" and mood == "calm":
            mood = "happy"

        en = _clamp01(energy, default=0.5)
        ar = _clamp01(arousal, default=0.3)
        intensity = round(max(0.1, min(1.0, 0.5 + ar * 0.4 + en * 0.1)), 3)

        if mood not in _VALID_MOODS:
            mood = "calm"
        if pose not in _VALID_POSES:
            pose = "idle"

        return {"mood": mood, "pose": pose, "intensity": intensity,
                "valence": valence, "arousal": arousal}
    except Exception as e:  # noqa: BLE001 — L8 降级
        _logger.debug("derive_expression 执行失败: %s", e)
        return dict(_DEFAULT)


# ═════════ 面部神经丛 → 肌肉群激活向量（P460 面部运动，对齐 VRM blendshape） ═════════
# 面部神经丛不再只输出 6 个离散 mood，而是"表情肌群"的连续激活（每个 blendshape 一个 0-1），
# 可混合（happy+surprised）、可连续演化（强度随 intensity 缩放）——驱动 VRM 面部"移动"。
MUSCLE_GROUPS = [
    "fcl_all_joy", "fcl_mth_up", "fcl_mth_large", "fcl_eye_joy",
    "fcl_all_angry", "fcl_brw_angry", "fcl_mth_angry",
    "fcl_all_surprised", "fcl_brw_surprised", "fcl_eye_surprised",
    "fcl_eye_close", "fcl_mth_small",
]

_MOOD_MUSCLES: Dict[str, Dict[str, float]] = {
    "calm":    {"fcl_eye_close": 0.2, "fcl_mth_small": 0.1},
    "happy":   {"fcl_all_joy": 0.8, "fcl_mth_up": 0.7, "fcl_eye_joy": 0.6, "fcl_mth_large": 0.3},
    "laugh":   {"fcl_all_joy": 0.9, "fcl_mth_up": 0.8, "fcl_eye_joy": 0.8, "fcl_mth_large": 0.8},
    "serious": {"fcl_all_angry": 0.4, "fcl_brw_angry": 0.6, "fcl_mth_angry": 0.4, "fcl_mth_small": 0.3},
    "curious": {"fcl_all_surprised": 0.5, "fcl_brw_surprised": 0.7, "fcl_eye_surprised": 0.5},
    "sleepy":  {"fcl_eye_close": 0.8, "fcl_mth_small": 0.6},
}


def derive_muscle_activations(
    text: str = "",
    *,
    emotion: Optional[Dict[str, Any]] = None,
    valence: Optional[float] = None,
    arousal: Optional[float] = None,
    energy: Optional[float] = None,
) -> Dict[str, float]:
    """把认知状态推导为「肌肉群激活向量」（连续 0-1，对齐 VRM blendshape）。

    复用 derive_expression 定 mood + intensity，再展开为每个表情肌的连续激活。
    返回 {blendshape_key: 0.0~1.0}；异常返回全零（中性脸，L8 降级）。
    """
    try:
        # ① 解析 mood + intensity（支持直接 mood 标签 + 学术标签 + valence/arousal）
        mood = None
        intensity = None
        if isinstance(emotion, dict):
            raw = emotion.get("mood") or emotion.get("emotion") or emotion.get("label")
            if raw and str(raw).strip().lower() in _VALID_MOODS:
                mood = str(raw).strip().lower()
        if mood is None:
            base = derive_expression(text, emotion=emotion, valence=valence,
                                     arousal=arousal, energy=energy)
            mood = base.get("mood", "calm")
            intensity = float(base.get("intensity", 0.5) or 0.5)
        if intensity is None:
            en = _clamp01(energy, default=0.5)
            ar = _clamp01(arousal, default=0.3)
            intensity = round(max(0.1, min(1.0, 0.5 + ar * 0.4 + en * 0.1)), 3)
        # ② mood → 肌肉群激活 + 连续强度缩放
        activations = {g: 0.0 for g in MUSCLE_GROUPS}
        for g, a in (_MOOD_MUSCLES.get(mood) or {}).items():
            activations[g] = float(a)
        for g in MUSCLE_GROUPS:
            activations[g] = round(max(0.0, min(1.0, activations[g] * (0.5 + intensity))), 3)
        return activations
    except Exception as e:  # noqa: BLE001 — L8 降级
        _logger.debug("derive_muscle_activations 执行失败: %s", e)
        return {g: 0.0 for g in MUSCLE_GROUPS}


def animate_muscles(base_muscles: Optional[Dict[str, float]], t: float = 0.0,
                    blink_enabled: bool = True, breath_enabled: bool = True) -> Dict[str, float]:
    """给肌肉群激活向量叠加时序动态（面部"移动"）：眨眼 + 呼吸 + 微表情抖动。

    base_muscles: derive_muscle_activations 的基础激活（情绪姿态）。
    t: 当前时间（秒），驱动周期性动态。
    返回叠加时序后的肌肉向量（仍 0-1）；调用方按帧调用（前端 rAF / 后端时序帧）即可产生动画。
    """
    import math
    m = dict(base_muscles or {})
    if blink_enabled:
        # 眨眼：约 4s 一次，闭眼脉冲约占 5% 周期
        phase = (t % 4.0) / 4.0
        blink = 0.9 if phase < 0.05 else 0.0
        m["fcl_eye_close"] = max(m.get("fcl_eye_close", 0.0), blink)
    if breath_enabled:
        # 呼吸：约 3s 周期，嘴轻微开合（0.05~0.25）
        breath = 0.10 + 0.10 * (1 + math.sin(2 * math.pi * t / 3.0)) / 2
        m["fcl_mth_small"] = max(m.get("fcl_mth_small", 0.0), round(breath, 3))
    # 微表情：低幅噪声，避免"死脸"（确定性，同 t 可复现）
    for g in MUSCLE_GROUPS:
        if g in ("fcl_eye_close", "fcl_mth_small"):
            continue
        v = m.get(g, 0.0)
        if v > 0.01:
            jitter = 0.03 * math.sin(2 * math.pi * t * 0.7 + hash(g) % 100)
            m[g] = round(max(0.0, min(1.0, v + jitter)), 3)
    return {g: round(max(0.0, min(1.0, m.get(g, 0.0))), 3) for g in MUSCLE_GROUPS}
