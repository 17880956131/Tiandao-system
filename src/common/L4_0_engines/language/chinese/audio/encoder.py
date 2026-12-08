"""
中文声学特征编码器 — 音(Audio) → 认知波值

核心理念:
  中文的"苹果" — 听到发音(píngguǒ)，通过声学特征(MFCC风格)映射到认知状态。

中文声韵特征:
  - 声调 (tone): 一声(55)→高稳频率, 二声(35)→上升频率, 三声(214)→低频深谷, 四声(51)→急剧下降
  - 音节节奏 (syllable rhythm): 双字词→两段能量脉冲
  - 辅音特征 (initial): 爆破音→高频突刺, 鼻音→低频共振
  - 元音特征 (final): 开口度→频谱宽度

输出: CognitiveWaveState (带声调调制的能量/频率/熵)
"""

from __future__ import annotations
import hashlib
import logging
import math
from typing import Dict, List, Tuple

import numpy as np
from common.L2_0_tools.importer.dynamic import inject_locals

inject_locals(globals(), "core.wave_monitor", "CognitiveWaveState")

logger = logging.getLogger(__name__)


class AudioSemanticEncoder:
    """
    音→认知波值: 模拟MFCC声学特征提取, 将音频特征映射到认知状态。
    """

    TONE_MODULATION = {
        1: {"energy": +0.05, "entropy": -0.05, "coherence": +0.10},
        2: {"energy": +0.10, "entropy": 0.00, "fluctuation": +0.10},
        3: {"energy": -0.05, "entropy": +0.05, "fluctuation": +0.15},
        4: {"energy": -0.02, "entropy": -0.02, "fluctuation": -0.10},
        0: {"energy": +0.00, "entropy": -0.02},
    }

    CONSONANT_FEATURES = {
        "b": {"freq_peak": 0.6,  "energy_boost": 0.05},
        "p": {"freq_peak": 0.8,  "energy_boost": 0.08},
        "m": {"freq_peak": 0.3,  "energy_boost": 0.02},
        "d": {"freq_peak": 0.7,  "energy_boost": 0.06},
        "t": {"freq_peak": 0.85, "energy_boost": 0.09},
        "n": {"freq_peak": 0.4,  "energy_boost": 0.03},
        "l": {"freq_peak": 0.5,  "energy_boost": 0.04},
        "g": {"freq_peak": 0.65, "energy_boost": 0.06},
        "k": {"freq_peak": 0.82, "energy_boost": 0.08},
        "h": {"freq_peak": 0.9,  "energy_boost": 0.04},
        "j": {"freq_peak": 0.75, "energy_boost": 0.05},
        "q": {"freq_peak": 0.88, "energy_boost": 0.07},
        "x": {"freq_peak": 0.85, "energy_boost": 0.03},
        "zh": {"freq_peak": 0.7, "energy_boost": 0.05},
        "ch": {"freq_peak": 0.82,"energy_boost": +0.07},
        "sh": {"freq_peak": 0.88,"energy_boost": +0.02},
        "r": {"freq_peak": 0.55, "energy_boost": +0.04},
        "z": {"freq_peak": 0.68, "energy_boost": +0.05},
        "c": {"freq_peak": 0.80, "energy_boost": +0.07},
        "s": {"freq_peak": 0.87, "energy_boost": +0.02},
    }

    VOWEL_BRIGHTNESS = {
        "a": 0.8, "o": 0.55, "e": 0.65, "i": 0.9,
        "u": 0.3, "v": 0.45,
        "ai": 0.85, "ei": 0.7, "ao": 0.6, "ou": 0.5,
        "an": 0.55, "en": 0.5, "ang": 0.5, "eng": 0.5,
        "ong": 0.4, "ia": 0.85, "ie": 0.8, "iu": 0.7,
        "in": 0.6, "ing": 0.55, "ian": 0.7, "uan": 0.55,
    }

    def __init__(self, sample_rate: int = 16000, n_mfcc: int = 13):
        self._sample_rate = sample_rate
        self._n_mfcc = n_mfcc

    def encode_pinyin(self, pinyin: str, tone: int = 0) -> Tuple["CognitiveWaveState", Dict[str, float]]:
        pinyin_lower = pinyin.lower().strip()
        tone = max(0, min(4, tone))

        h = int(hashlib.md5(f"audio_{pinyin}_{tone}".encode()).hexdigest(), 16)
        rng = np.random.RandomState(h % (2**31))

        features = self._extract_acoustic_features(pinyin_lower, tone, rng)
        tone_mod = self.TONE_MODULATION.get(tone, {})

        energy = max(0.0, min(1.0,
            0.55 + features["energy_boost"] + tone_mod.get("energy", 0.0) + rng.random() * 0.05))
        entropy = max(0.0, min(1.0,
            0.25 - features["brightness"] * 0.1 + tone_mod.get("entropy", 0.0) + rng.random() * 0.05))
        attention = max(0.0, min(1.0,
            0.65 + features["freq_peak"] * 0.15 + rng.random() * 0.05))
        coherence = max(0.0, min(1.0,
            0.60 + tone_mod.get("coherence", 0.0) + (1 - features["freq_peak"]) * 0.2))

        spectrum = np.zeros(16, dtype=np.float32)
        peak_bin = int(features["freq_peak"] * 15)
        for i in range(16):
            dist = abs(i - peak_bin)
            spectrum[i] = math.exp(-dist * dist / (2 * 1.5)) * (0.5 + rng.random() * 0.5)
        spectrum = spectrum / (np.sum(spectrum) + 1e-8)

        wave = CognitiveWaveState(
            energy=float(energy), entropy=float(entropy),
            attention=float(attention),
            dominant_freq_x=float(0.5 + tone_mod.get("fluctuation", 0.0)),
            dominant_freq_y=float(features["freq_peak"]),
            fluctuation_amplitude=float(0.4 + tone_mod.get("fluctuation", 0.0)),
            fluctuation_frequency=float(0.45 + features["energy_boost"] * 0.5),
            phase_shift=float(tone * 0.15),
            coherence=float(coherence),
            frequency_spectrum=spectrum,
            source="audio_encoder",
            object_label=f"{pinyin}(tone={tone})",
            metadata={"modality": "audio", "pinyin": pinyin, "tone": tone,
                      "features": features},
        )
        return wave, features

    def encode_word(self, syllables: List[Tuple[str, int]]) -> Tuple["CognitiveWaveState", List[Dict]]:
        if not syllables:
            return self.encode_pinyin("", 0)

        waves = []
        all_features = []
        for pinyin, tone in syllables:
            wave, feat = self.encode_pinyin(pinyin, tone)
            waves.append(wave)
            all_features.append(feat)

        if len(waves) == 1:
            return waves[0], all_features

        avg_energy = sum(w.energy for w in waves) / len(waves)
        avg_entropy = sum(w.entropy for w in waves) / len(waves)
        avg_attention = sum(w.attention for w in waves) / len(waves)
        avg_phase = sum(w.phase_shift for w in waves) / len(waves)
        avg_coh = sum(w.coherence for w in waves) / len(waves)

        avg_spectrum = np.mean([w.frequency_spectrum for w in waves
                                if w.frequency_spectrum is not None], axis=0)

        label = "".join(f"{p}({t})" for p, t in syllables)
        merged = CognitiveWaveState(
            energy=float(avg_energy), entropy=float(avg_entropy),
            attention=float(avg_attention),
            dominant_freq_x=float(waves[0].dominant_freq_x),
            dominant_freq_y=float(waves[0].dominant_freq_y),
            fluctuation_amplitude=float(waves[-1].fluctuation_amplitude),
            fluctuation_frequency=float(waves[0].fluctuation_frequency),
            phase_shift=float(avg_phase), coherence=float(avg_coh),
            frequency_spectrum=avg_spectrum.astype(np.float32),
            source="audio_word_encoder",
            object_label=label,
            metadata={"modality": "audio", "syllables": syllables},
        )
        return merged, all_features

    def _extract_acoustic_features(self, pinyin: str, tone: int,
                                   rng: np.random.RandomState) -> Dict[str, float]:
        initial, final = self._split_pinyin(pinyin)
        cons_feat = self.CONSONANT_FEATURES.get(initial, {"freq_peak": 0.5, "energy_boost": 0.05})
        brightness = self.VOWEL_BRIGHTNESS.get(final, 0.6)
        return {
            "initial": initial, "final": final,
            "freq_peak": cons_feat["freq_peak"],
            "energy_boost": cons_feat["energy_boost"],
            "brightness": brightness,
            "syllable_length": len(pinyin),
        }

    @staticmethod
    def _split_pinyin(pinyin: str) -> Tuple[str, str]:
        initials = ["zh", "ch", "sh", "b", "p", "m", "f", "d", "t",
                    "n", "l", "g", "k", "h", "j", "q", "x", "r", "z", "c", "s"]
        pinyin_lower = pinyin.lower()
        for init in initials:
            if pinyin_lower.startswith(init):
                return init, pinyin_lower[len(init):]
        return "", pinyin_lower
