"""
中文字形编码器 — 形(Glyph) → 认知波值 + 象形联想

从汉字字形特征映射到认知状态:
  - 笔画多 (如"鹰") → 能量↑ 熵↑ (复杂处理)
  - 笔画少 (如"一") → 能量↓ 熵↓ (简单处理)
  - 包围结构 (如"国") → 注意力集中在内部
  - 横笔多 (如"三") → 频率偏水平方向
  - 纵笔多 (如"川") → 频率偏垂直方向
  - 对称 (如"中") → coherence↑ 熵↓

象形联想 (pictographic):
  "山" 的字形像山 → 激活与山峰图像相近的视觉频率分量
  "水" 的字形象水流 → 激活流动性的频率模式
  "口" 的字形象方形 → 与方形视觉模式对齐
"""

from __future__ import annotations
import hashlib
import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
from common.L2_0_tools.importer.dynamic import inject_locals

inject_locals(globals(), "core.wave_monitor", "CognitiveWaveState")

logger = logging.getLogger(__name__)


@dataclass
class GlyphFeatures:
    """汉字字形特征"""

    character: str
    stroke_count: int
    stroke_complexity: float
    horizontal_ratio: float
    vertical_ratio: float
    symmetry: float
    enclosure: float
    pictographic_score: float
    visual_shape_hint: str

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


class GlyphSemanticEncoder:
    """
    形→认知波值: 从汉字字形特征映射到认知状态。

    象形联想 (pictographic):
      "山" 的字形像山 → 激活与山峰图像相近的视觉频率分量
      "水" 的字形象水流 → 激活流动性的频率模式
      "口" 的字形象方形 → 与方形视觉模式对齐
    """

    CHARACTER_FEATURES: Dict[str, Dict[str, Any]] = {
        "山": {"strokes": 3, "complexity": 0.25, "horiz": 0.33, "vert": 0.67,
               "symmetry": 0.8, "enclosure": 0.0, "pictographic": 0.9,
               "hint": "山峰形状"},
        "水": {"strokes": 4, "complexity": 0.30, "horiz": 0.25, "vert": 0.75,
               "symmetry": 0.5, "enclosure": 0.0, "pictographic": 0.85,
               "hint": "流动水滴"},
        "火": {"strokes": 4, "complexity": 0.30, "horiz": 0.5, "vert": 0.5,
               "symmetry": 0.6, "enclosure": 0.0, "pictographic": 0.85,
               "hint": "火焰闪烁"},
        "日": {"strokes": 4, "complexity": 0.30, "horiz": 0.5, "vert": 0.5,
               "symmetry": 0.7, "enclosure": 0.9, "pictographic": 0.8,
               "hint": "太阳圆形"},
        "月": {"strokes": 4, "complexity": 0.30, "horiz": 0.5, "vert": 0.5,
               "symmetry": 0.4, "enclosure": 0.7, "pictographic": 0.8,
               "hint": "弯月弧形"},
        "木": {"strokes": 4, "complexity": 0.30, "horiz": 0.5, "vert": 0.5,
               "symmetry": 0.6, "enclosure": 0.0, "pictographic": 0.8,
               "hint": "树干树枝"},
        "口": {"strokes": 3, "complexity": 0.20, "horiz": 0.5, "vert": 0.5,
               "symmetry": 0.9, "enclosure": 1.0, "pictographic": 0.75,
               "hint": "方形开口"},
        "田": {"strokes": 5, "complexity": 0.35, "horiz": 0.4, "vert": 0.4,
               "symmetry": 0.8, "enclosure": 0.9, "pictographic": 0.85,
               "hint": "格子田地"},
        "目": {"strokes": 5, "complexity": 0.35, "horiz": 0.4, "vert": 0.6,
               "symmetry": 0.8, "enclosure": 0.9, "pictographic": 0.8,
               "hint": "眼睛形状"},
        "心": {"strokes": 4, "complexity": 0.35, "horiz": 0.25, "vert": 0.25,
               "symmetry": 0.4, "enclosure": 0.0, "pictographic": 0.7,
               "hint": "心脏轮廓"},
        "人": {"strokes": 2, "complexity": 0.15, "horiz": 0.0, "vert": 1.0,
               "symmetry": 0.8, "enclosure": 0.0, "pictographic": 0.85,
               "hint": "人体站姿"},
        "大": {"strokes": 3, "complexity": 0.22, "horiz": 0.33, "vert": 0.67,
               "symmetry": 0.8, "enclosure": 0.0, "pictographic": 0.75,
               "hint": "张开双臂"},
        "天": {"strokes": 4, "complexity": 0.28, "horiz": 0.33, "vert": 0.67,
               "symmetry": 0.7, "enclosure": 0.0, "pictographic": 0.7,
               "hint": "天穹覆盖"},
        "子": {"strokes": 3, "complexity": 0.25, "horiz": 0.5, "vert": 0.5,
               "symmetry": 0.5, "enclosure": 0.0, "pictographic": 0.7,
               "hint": "婴儿襁褓"},
        "女": {"strokes": 3, "complexity": 0.25, "horiz": 0.33, "vert": 0.67,
               "symmetry": 0.3, "enclosure": 0.0, "pictographic": 0.7,
               "hint": "女性姿态"},
        "苹": {"strokes": 8, "complexity": 0.55, "horiz": 0.5, "vert": 0.5,
               "symmetry": 0.4, "enclosure": 0.0, "pictographic": 0.4,
               "hint": "草头植物"},
        "果": {"strokes": 8, "complexity": 0.55, "horiz": 0.4, "vert": 0.4,
               "symmetry": 0.7, "enclosure": 0.0, "pictographic": 0.5,
               "hint": "树上果实"},
        "国": {"strokes": 8, "complexity": 0.60, "horiz": 0.3, "vert": 0.3,
               "symmetry": 0.7, "enclosure": 1.0, "pictographic": 0.25,
               "hint": "围起来的疆域"},
        "学": {"strokes": 8, "complexity": 0.60, "horiz": 0.4, "vert": 0.6,
               "symmetry": 0.4, "enclosure": 0.0, "pictographic": 0.2,
               "hint": "双手捧书"},
        "中": {"strokes": 4, "complexity": 0.25, "horiz": 0.33, "vert": 0.67,
               "symmetry": 0.95, "enclosure": 0.0, "pictographic": 0.5,
               "hint": "旗杆中心"},
        "文": {"strokes": 4, "complexity": 0.30, "horiz": 0.5, "vert": 0.5,
               "symmetry": 0.3, "enclosure": 0.0, "pictographic": 0.35,
               "hint": "交叉纹路"},
        "明": {"strokes": 8, "complexity": 0.50, "horiz": 0.5, "vert": 0.5,
               "symmetry": 0.5, "enclosure": 0.0, "pictographic": 0.3,
               "hint": "日月明亮"},
        "花": {"strokes": 7, "complexity": 0.50, "horiz": 0.33, "vert": 0.33,
               "symmetry": 0.3, "enclosure": 0.0, "pictographic": 0.55,
               "hint": "草头开花"},
    }

    def extract_glyph_features(self, char: str) -> GlyphFeatures:
        if char in self.CHARACTER_FEATURES:
            feat = self.CHARACTER_FEATURES[char]
        else:
            h = int(hashlib.md5(f"glyph_{char}".encode()).hexdigest(), 16)
            rng = np.random.RandomState(h % (2**31))
            feat = {
                "strokes": 3 + rng.randint(0, 12),
                "complexity": 0.2 + rng.random() * 0.5,
                "horiz": rng.random(),
                "vert": rng.random(),
                "symmetry": rng.random() * 0.5,
                "enclosure": 0.0,
                "pictographic": rng.random() * 0.3,
                "hint": "未知象形",
            }

        return GlyphFeatures(
            character=char,
            stroke_count=feat["strokes"],
            stroke_complexity=feat["complexity"],
            horizontal_ratio=feat["horiz"],
            vertical_ratio=feat["vert"],
            symmetry=feat["symmetry"],
            enclosure=feat["enclosure"],
            pictographic_score=feat["pictographic"],
            visual_shape_hint=feat["hint"],
        )

    def encode_glyph(self, char: str) -> Tuple["CognitiveWaveState", GlyphFeatures]:
        gf = self.extract_glyph_features(char)
        h = int(hashlib.md5(f"glyph_wave_{char}".encode()).hexdigest(), 16)
        rng = np.random.RandomState(h % (2**31))

        energy = max(0.0, min(1.0,
            0.5 + gf.stroke_complexity * 0.3 + rng.random() * 0.05))
        entropy = max(0.0, min(1.0,
            0.2 + gf.stroke_complexity * 0.4 - gf.symmetry * 0.15 + rng.random() * 0.05))
        attention = max(0.0, min(1.0,
            0.6 + gf.enclosure * 0.25 + (1 - gf.stroke_complexity) * 0.15))

        if gf.pictographic_score > 0.5:
            energy += gf.pictographic_score * 0.05
            entropy += gf.pictographic_score * 0.03

        spectrum = np.zeros(16, dtype=np.float32)
        h_ratio = gf.horizontal_ratio / (gf.horizontal_ratio + gf.vertical_ratio + 1e-6)
        peak = int(h_ratio * 12) + 2
        for i in range(16):
            dist = abs(i - peak)
            spectrum[i] = math.exp(-dist * dist / 8.0) * (0.4 + rng.random() * 0.6)
        spectrum = spectrum / (np.sum(spectrum) + 1e-8)

        wave = CognitiveWaveState(
            energy=float(energy), entropy=float(entropy),
            attention=float(attention),
            dominant_freq_x=float(gf.horizontal_ratio),
            dominant_freq_y=float(gf.vertical_ratio),
            fluctuation_amplitude=float(0.35 + gf.stroke_complexity * 0.2),
            fluctuation_frequency=float(0.4 + gf.stroke_complexity * 0.3),
            phase_shift=float((1 - gf.symmetry) * 0.1),
            coherence=float(0.55 + gf.symmetry * 0.3),
            frequency_spectrum=spectrum,
            source="glyph_encoder",
            object_label=char,
            metadata={
                "modality": "glyph", "character": char,
                "glyph_features": gf.to_dict(),
                "pictographic_hint": gf.visual_shape_hint,
            },
        )
        return wave, gf

    def encode_word(self, word: str) -> Tuple["CognitiveWaveState", List[GlyphFeatures]]:
        chars = list(word)
        if len(chars) == 1:
            wave, gf = self.encode_glyph(chars[0])
            return wave, [gf]

        gfs = []
        waves = []
        for ch in chars:
            w, gf = self.encode_glyph(ch)
            waves.append(w)
            gfs.append(gf)

        avg = CognitiveWaveState(
            energy=float(np.mean([w.energy for w in waves])),
            entropy=float(np.mean([w.entropy for w in waves])),
            attention=float(np.mean([w.attention for w in waves])),
            dominant_freq_x=float(np.mean([w.dominant_freq_x for w in waves])),
            dominant_freq_y=float(np.mean([w.dominant_freq_y for w in waves])),
            fluctuation_amplitude=float(np.mean([w.fluctuation_amplitude for w in waves])),
            fluctuation_frequency=float(np.mean([w.fluctuation_frequency for w in waves])),
            phase_shift=float(np.mean([w.phase_shift for w in waves])),
            coherence=float(np.mean([w.coherence for w in waves])),
            frequency_spectrum=np.mean(
                [w.frequency_spectrum for w in waves
                 if w.frequency_spectrum is not None], axis=0).astype(np.float32),
            source="glyph_word_encoder",
            object_label=word,
            metadata={"modality": "glyph", "word": word,
                      "char_count": len(chars)},
        )
        return avg, gfs
