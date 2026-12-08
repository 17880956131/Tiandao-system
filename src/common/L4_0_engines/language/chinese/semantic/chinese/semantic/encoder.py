"""
中文语义概念编码器 — 意(Semantic) → 认知波值

从知识图谱概念节点和属性编码认知状态。

概念属性→认知映射:
  - "可食"=True → energy↑ (生存相关激励)
  - "危险"=True → entropy↑ attention↑ (警觉状态)
  - "可动"=True → energy↑ entropy↑ (动态预期)
  - "大" → attention↑ energy↑ (尺寸显著性)
  - 颜色属性 → 频谱中对应频率分量增强
"""

from __future__ import annotations
import hashlib
import logging
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
from common.L2_0_tools.importer.dynamic import inject_locals

inject_locals(globals(), "core.wave_monitor", "CognitiveWaveState")
inject_locals(globals(), "core.concept_label_bridge", "ConceptLabelRegistry")

logger = logging.getLogger(__name__)


class SemanticConceptEncoder:
    """
    意→认知波值: 从知识图谱概念节点和属性编码认知状态。
    """

    ATTRIBUTE_EFFECTS = {
        "可食":    {"energy": +0.10, "attention": +0.05},
        "危险":    {"energy": +0.05, "entropy": +0.15, "attention": +0.15},
        "可动":    {"energy": +0.08, "entropy": +0.05},
        "四条腿":  {"energy": +0.03, "entropy": +0.02},
        "有翅膀":  {"energy": +0.05, "entropy": +0.03},
        "会飞":    {"energy": +0.08, "entropy": +0.05},
        "可骑":    {"energy": +0.05, "attention": +0.03},
        "有轮子":  {"energy": +0.03, "entropy": +0.02},
        "透明":    {"entropy":  -0.05, "coherence": +0.05},
        "可开":    {"energy": +0.03, "attention": +0.05},
        "可坐":    {"energy": -0.02, "entropy":  -0.03},
        "可躺":    {"energy": -0.05, "entropy":  -0.05},
        "室内":    {"entropy":  -0.05},
        "可读":    {"energy": -0.02, "entropy":  -0.05, "attention": +0.05},
        "可装水":  {"energy": +0.02, "attention": +0.03},
    }

    COLOR_SPECTRUM_PEAKS = {
        "红": 2, "橙": 3, "黄": 4, "绿": 5,
        "蓝": 7, "紫": 8, "黑": 0, "白": 15,
    }

    def __init__(self, registry: Optional["ConceptLabelRegistry"] = None):
        self._registry = registry

    def encode(self, concept_id: str) -> Tuple["CognitiveWaveState", Dict[str, Any]]:
        h = int(hashlib.md5(f"semantic_{concept_id}".encode()).hexdigest(), 16)
        rng = np.random.RandomState(h % (2**31))

        attrs: Dict[str, Any] = {}
        category = "object"
        if self._registry:
            concept = self._registry.get_concept(concept_id)
            if concept:
                attrs = concept.attributes
                category = concept.category

        energy_base = 0.6
        entropy_base = 0.25
        attention_base = 0.7

        attr_effects: Dict[str, Dict[str, float]] = {}
        for attr_name, attr_value in attrs.items():
            if attr_name in self.ATTRIBUTE_EFFECTS and attr_value:
                effect = self.ATTRIBUTE_EFFECTS[attr_name]
                energy_base += effect.get("energy", 0.0)
                entropy_base += effect.get("entropy", 0.0)
                attention_base += effect.get("attention", 0.0)
                attr_effects[attr_name] = dict(effect)

        energy = max(0.0, min(1.0, energy_base + rng.random() * 0.04))
        entropy = max(0.0, min(1.0, entropy_base + rng.random() * 0.04))
        attention = max(0.0, min(1.0, attention_base + rng.random() * 0.04))

        spectrum = np.ones(16, dtype=np.float32) * 0.03
        colors = attrs.get("颜色", [])
        if colors:
            for color in colors if isinstance(colors, list) else [colors]:
                peak = self.COLOR_SPECTRUM_PEAKS.get(color, 8)
                for i in range(16):
                    dist = abs(i - peak)
                    spectrum[i] += math.exp(-dist * dist / 2.0) * 0.15

        spectrum = spectrum / (np.sum(spectrum) + 1e-8)

        wave = CognitiveWaveState(
            energy=float(energy), entropy=float(entropy),
            attention=float(attention),
            dominant_freq_x=float(0.5 + rng.random() * 0.1),
            dominant_freq_y=float(0.5 + rng.random() * 0.1),
            fluctuation_amplitude=float(0.4 + rng.random() * 0.1),
            fluctuation_frequency=float(0.45 + rng.random() * 0.1),
            phase_shift=float(rng.random() * 0.05),
            coherence=float(0.6 + rng.random() * 0.15),
            frequency_spectrum=spectrum,
            source="semantic_encoder",
            object_label=concept_id,
            metadata={
                "modality": "semantic", "concept_id": concept_id,
                "category": category, "attributes": attrs,
                "attribute_effects": attr_effects,
            },
        )
        return wave, attr_effects
