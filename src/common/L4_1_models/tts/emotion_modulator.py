# -*- coding: utf-8 -*-
"""
TTS 情感调制器 — 意识状态 → 波值情感参数
==========================================

与 SelfGeneratedAvatar 联动：
  avatar 生成的是"视觉形象"
  emotion_modulator 生成的是"声音表情"
  → 两者都从同一认知状态读数，保证视听一致

参考 Duix.Avatar 的 "文本→TTS→口型同步" 管线中的情感驱动层。
"""


from __future__ import annotations

from common.L3_0_base import BaseModule
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional, Tuple

import numpy as np

from common.L3_0_base.models_cognitive.self.avatar import SelfGeneratedAvatar
from common.L1_0_definitions.types.modeling.tts_emotion_types import Emotion


@dataclass
class EmotionProfile:
    """情感参数 → 波值调制的映射"""
    emotion: Emotion
    pitch_shift: float = 0.0
    speed: float = 1.0
    vibrato: float = 0.0
    volume_boost: float = 0.0
    brightness: float = 0.5
    roughness: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "emotion": self.emotion.value,
            "pitch_shift": round(self.pitch_shift, 3),
            "speed": round(self.speed, 3),
            "vibrato": round(self.vibrato, 3),
            "volume_boost": round(self.volume_boost, 3),
            "brightness": round(self.brightness, 3),
        }


_SPECTRAL_EMOTIONS: Dict[Emotion, dict] = {
    Emotion.NEUTRAL:   {"pitch_shift": 0.0, "speed": 1.0, "vibrato": 0.0,
                        "volume_boost": 0.0, "brightness": 0.5, "roughness": 0.0},
    Emotion.HAPPY:     {"pitch_shift": 0.15, "speed": 1.15, "vibrato": 0.3,
                        "volume_boost": 0.1, "brightness": 0.75, "roughness": 0.0},
    Emotion.SAD:       {"pitch_shift": -0.1, "speed": 0.85, "vibrato": 0.5,
                        "volume_boost": -0.1, "brightness": 0.3, "roughness": 0.05},
    Emotion.ANGRY:     {"pitch_shift": 0.05, "speed": 1.2, "vibrato": 0.1,
                        "volume_boost": 0.15, "brightness": 0.7, "roughness": 0.1},
    Emotion.SURPRISED: {"pitch_shift": 0.25, "speed": 1.3, "vibrato": 0.4,
                        "volume_boost": 0.05, "brightness": 0.6, "roughness": 0.0},
    Emotion.CURIOUS:   {"pitch_shift": 0.08, "speed": 1.05, "vibrato": 0.2,
                        "volume_boost": 0.0, "brightness": 0.55, "roughness": 0.0},
    Emotion.FATIGUED:  {"pitch_shift": -0.05, "speed": 0.7, "vibrato": 0.15,
                        "volume_boost": -0.15, "brightness": 0.25, "roughness": 0.02},
}


class EmotionModulator(BaseModule):
    """TTS 情感调制器

    从认知状态读数自动选择情感，输出波值调制参数。
    与 SelfGeneratedAvatar 读同一数据源保证视听一致。

    用法:
      emod = EmotionModulator()
      state = avatar.read_consciousness(system)
      profile = emod.derive_emotion(state)
      wave = {freq * (1+profile.pitch_shift), amp * (1+profile.volume_boost), ...}
    """

    def __init__(self):
        self._history: list = []
        self._current_emotion = Emotion.NEUTRAL

    def derive_emotion(self, avatar_state=None, system=None) -> EmotionProfile:
        """从认知状态推导情感

        Args:
            avatar_state: AvatarState 对象（避免重复读取系统）
            system: TiandaoSystem 实例
        """
        if avatar_state is None:
            sa = SelfGeneratedAvatar()
            avatar_state = sa.read_consciousness(system)

        energy = avatar_state.energy
        coherence = avatar_state.coherence
        entropy = avatar_state.entropy

        emotion = self._map_to_emotion(energy, coherence, entropy)
        params = _SPECTRAL_EMOTIONS[emotion].copy()

        # 熵微调粗糙度
        params["roughness"] = min(1.0, params["roughness"] + entropy * 0.1)

        # 相干性微调亮度
        params["brightness"] = min(1.0, params["brightness"] + (coherence - 0.5) * 0.2)

        profile = EmotionProfile(emotion=emotion, **params)
        self._current_emotion = emotion
        self._history.append(profile)
        self._history = self._history[-50:]
        return profile

    def apply_to_wave(self, wave: Dict[str, float],
                      profile: EmotionProfile) -> Dict[str, float]:
        """将情感参数应用到波值字典"""
        mod = dict(wave)
        if "freq" in mod:
            mod["freq"] *= (1.0 + profile.pitch_shift)
        if "amp" in mod:
            mod["amp"] *= (1.0 + profile.volume_boost)
        if "energy" in mod:
            mod["energy"] *= (1.0 + profile.volume_boost * 0.5)
        mod["_emotion"] = profile.emotion.value
        mod["_speed"] = profile.speed
        return mod

    def apply_to_audio(self, audio: np.ndarray, sample_rate: int,
                       profile: EmotionProfile) -> np.ndarray:
        """将情感参数应用到原始音频波形 (pitch shift + speed + volume)"""
        if audio is None or len(audio) == 0:
            return audio

        mod = audio.copy().astype(np.float32)

        # 音量
        mod *= (1.0 + profile.volume_boost)

        # 语速 (拉伸/压缩)
        if abs(profile.speed - 1.0) > 0.01:
            new_len = int(len(mod) / max(profile.speed, 0.3))
            indices = np.linspace(0, len(mod) - 1, new_len)
            mod = np.interp(indices, np.arange(len(mod)), mod)

        # 基础音高偏移 (重采样)
        if abs(profile.pitch_shift) > 0.005:
            scale = 1.0 / (1.0 + profile.pitch_shift)
            new_len = int(len(mod) * scale)
            indices = np.linspace(0, len(mod) - 1, new_len)
            mod = np.interp(indices, np.arange(len(mod)), mod)
            if len(mod) < len(audio):
                mod = np.pad(mod, (0, len(audio) - len(mod)))

        mod = np.clip(mod, -1.0, 1.0)
        return mod.astype(audio.dtype)

    def _map_to_emotion(self, energy: float, coherence: float,
                        entropy: float) -> Emotion:
        """能量+相干性+熵 → 情感类别"""
        if energy < 0.15:
            return Emotion.FATIGUED
        if entropy > 0.7 and coherence < 0.3:
            return Emotion.SURPRISED
        if energy > 0.7 and coherence > 0.6:
            return Emotion.HAPPY
        if energy > 0.5 and coherence < 0.3:
            return Emotion.ANGRY
        if energy < 0.3 and coherence > 0.4:
            return Emotion.SAD
        if entropy > 0.5 and 0.3 < energy < 0.6:
            return Emotion.CURIOUS
        return Emotion.NEUTRAL

    @property
    def current_emotion(self) -> str:
        return self._current_emotion.value

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "current_emotion": self.current_emotion,
            "history": [p.emotion.value for p in self._history[-10:]],
        }


__all__ = ["EmotionModulator", "EmotionProfile", "Emotion"]
