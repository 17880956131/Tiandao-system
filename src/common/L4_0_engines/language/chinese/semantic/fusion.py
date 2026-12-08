"""
中文多模态语义融合 — 顶层编排: 音+形+意+象→融合波值+概念收敛验证

流程:
  1. 输入: 拼音+声调, 汉字文字, 概念ID (三者至少一个)
  2. 各编码器独立编码 → 各自生成 CognitiveWaveState
  3. 对齐器评估四模态余弦相似度
  4. 动态融合: 依各模态置信度加权求和
  5. 概念收敛验证: 与 PrototypeConvergenceTracker 比对

用法:
  fusion = ChineseSemanticFusion(registry, tracker)
  result = fusion.fuse(
      pinyin=[("ping",2),("guo",3)],  # 音频
      text="苹果",                     # 字形
      concept_id="apple",             # 意义
  )
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from common.L2_0_tools.importer.dynamic import inject_locals

from common.L4_0_engines.language.chinese.audio.encoder import AudioSemanticEncoder
from common.L4_0_engines.language.chinese.glyph.encoder import GlyphSemanticEncoder
from common.L4_0_engines.language.chinese.semantic.chinese.semantic.encoder import SemanticConceptEncoder
from common.L4_0_engines.language.chinese.multimodal.aligner import (
    ChineseMultimodalAligner, AlignmentResult, ModalityVector,
)

inject_locals(globals(), "core.wave_monitor", "CognitiveWaveState")
inject_locals(globals(), "core.prototype_convergence", "PrototypeConvergenceTracker")
inject_locals(globals(), "core.concept_label_bridge", "ConceptLabelRegistry")

logger = logging.getLogger(__name__)


@dataclass
class MultimodalConceptResult:
    """四模态融合后的完整概念表示"""

    concept_id: str
    concept_label: str
    fused_wave: "CognitiveWaveState"
    modality_waves: Dict[str, "CognitiveWaveState"]
    alignment: AlignmentResult
    fusion_weights: Dict[str, float]
    convergence_verified: bool
    pictographic_activated: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "concept_id": self.concept_id,
            "concept_label": self.concept_label,
            "fused_energy": round(self.fused_wave.energy, 4),
            "fused_entropy": round(self.fused_wave.entropy, 4),
            "fused_attention": round(self.fused_wave.attention, 4),
            "modalities": list(self.modality_waves.keys()),
            "alignment_score": self.alignment.alignment_score,
            "is_convergent": self.alignment.is_convergent,
            "fusion_weights": self.fusion_weights,
            "pictographic_activated": self.pictographic_activated,
        }


class ChineseSemanticFusion:
    """
    中文多模态语义融合 — 顶层编排: 音+形+意+象→融合波值+概念收敛验证。
    """

    def __init__(self,
                 registry: Optional["ConceptLabelRegistry"] = None,
                 tracker: Optional["PrototypeConvergenceTracker"] = None):
        self._audio = AudioSemanticEncoder()
        self._glyph = GlyphSemanticEncoder()
        self._semantic = SemanticConceptEncoder(registry)
        self._aligner = ChineseMultimodalAligner(tracker)
        self._tracker = tracker
        self._registry = registry

    def fuse(self,
             pinyin: Optional[List[Tuple[str, int]]] = None,
             text: Optional[str] = None,
             concept_id: Optional[str] = None,
             ) -> MultimodalConceptResult:
        modality_waves: Dict[str, "CognitiveWaveState"] = {}
        modality_vectors: Dict[str, ModalityVector] = {}
        confidences: Dict[str, float] = {}

        if pinyin:
            audio_wave, audio_feats = self._audio.encode_word(pinyin)
            modality_waves["audio"] = audio_wave
            confidences["audio"] = 0.85
            modality_vectors["audio"] = ModalityVector(
                modality="audio", concept_id=concept_id or "unknown",
                wave=audio_wave, vector=audio_wave.to_vector(),
                confidence=0.85,
                metadata={"pinyin": pinyin, "features": audio_feats})

        if text:
            glyph_wave, glyph_feats = self._glyph.encode_word(text)
            modality_waves["glyph"] = glyph_wave
            gf_confidence = 0.8
            modality_vectors["glyph"] = ModalityVector(
                modality="glyph", concept_id=concept_id or text,
                wave=glyph_wave, vector=glyph_wave.to_vector(),
                confidence=gf_confidence,
                metadata={"text": text, "glyph_features": (
                    glyph_feats[0] if glyph_feats else None)})
            confidences["glyph"] = gf_confidence

        if concept_id:
            sem_wave, sem_effects = self._semantic.encode(concept_id)
            modality_waves["semantic"] = sem_wave
            confidences["semantic"] = 0.9
            modality_vectors["semantic"] = ModalityVector(
                modality="semantic", concept_id=concept_id,
                wave=sem_wave, vector=sem_wave.to_vector(),
                confidence=0.9,
                metadata={"concept_id": concept_id,
                          "attribute_effects": sem_effects})

        alignment = self._aligner.align(
            modality_vectors.get("audio"),
            modality_vectors.get("glyph"),
            modality_vectors.get("semantic"),
        )

        total_conf = sum(confidences.values())
        if total_conf > 0:
            weights = {k: v / total_conf for k, v in confidences.items()}
        else:
            weights = {}

        fused_energy = 0.0
        fused_entropy = 0.0
        fused_attention = 0.0
        for mod, w in weights.items():
            wv = modality_waves[mod]
            fused_energy += wv.energy * w
            fused_entropy += wv.entropy * w
            fused_attention += wv.attention * w

        if modality_waves:
            first = next(iter(modality_waves.values()))
            fused_wave = CognitiveWaveState(
                energy=fused_energy, entropy=fused_entropy,
                attention=fused_attention,
                dominant_freq_x=first.dominant_freq_x,
                dominant_freq_y=first.dominant_freq_y,
                fluctuation_amplitude=first.fluctuation_amplitude,
                fluctuation_frequency=first.fluctuation_frequency,
                phase_shift=first.phase_shift,
                coherence=first.coherence,
                source="multimodal_fusion",
                object_label=concept_id or text or "unknown",
                metadata={
                    "modalities": list(modality_waves.keys()),
                    "fusion_weights": weights,
                    "alignment_score": alignment.alignment_score,
                },
            )
        else:
            fused_wave = CognitiveWaveState(
                source="multimodal_fusion_empty")

        convergence_verified = False
        if self._tracker and concept_id:
            proto = self._tracker.get_prototype(concept_id)
            if proto is not None:
                fused_vec = fused_wave.to_vector()
                sim = self._aligner.compute_similarity(
                    fused_vec[:len(proto)], proto)
                convergence_verified = sim > 0.7

        pictographic = "pictographic" in alignment.vectors

        return MultimodalConceptResult(
            concept_id=concept_id or "unknown",
            concept_label=(
                self._registry.get_primary_label(concept_id, "zh")
                if self._registry and concept_id else concept_id or text or "unknown"),
            fused_wave=fused_wave,
            modality_waves=modality_waves,
            alignment=alignment,
            fusion_weights=weights,
            convergence_verified=convergence_verified,
            pictographic_activated=pictographic,
        )

    def encode_all_modalities(self, object_name: str,
                              concept_id: Optional[str] = None,
                              tone_map: Optional[Dict[str, int]] = None
                              ) -> MultimodalConceptResult:
        if tone_map is None:
            tone_map = self._infer_tones(object_name)

        chars = list(object_name)
        syllables = []
        for ch in chars:
            tone = tone_map.get(ch, 1)
            pinyin = self._char_to_pinyin(ch)
            syllables.append((pinyin, tone))

        if concept_id is None and self._registry:
            cid = self._registry.lookup(object_name, lang="zh")
            if cid:
                concept_id = cid

        return self.fuse(
            pinyin=syllables if syllables else None,
            text=object_name,
            concept_id=concept_id or object_name,
        )

    @staticmethod
    def _infer_tones(chars: str) -> Dict[str, int]:
        tone_table = {
            "苹": 2, "果": 3, "山": 1, "水": 3, "火": 3,
            "木": 4, "日": 4, "月": 4, "口": 3, "田": 2,
            "目": 4, "心": 1, "人": 2, "大": 4, "天": 1,
            "子": 3, "女": 3, "国": 2, "学": 2, "中": 1,
            "文": 2, "明": 2, "花": 1, "狗": 3, "猫": 1,
            "鸟": 3, "鱼": 2, "马": 3, "门": 2, "窗": 1,
            "桌": 1, "椅": 3, "床": 2, "书": 1, "车": 1,
            "球": 2, "红": 2, "蓝": 2, "绿": 4, "黄": 2,
            "黑": 1, "白": 2, "圆": 2, "方": 1, "梨": 2,
            "香": 1, "蕉": 1, "葡": 2, "萄": 2, "西": 1,
            "瓜": 1, "橙": 2,
        }
        result = {}
        for ch in chars:
            result[ch] = tone_table.get(ch, 1)
        return result

    @staticmethod
    def _char_to_pinyin(ch: str) -> str:
        table = {
            "苹": "ping", "果": "guo", "山": "shan", "水": "shui",
            "火": "huo", "木": "mu", "日": "ri", "月": "yue",
            "口": "kou", "田": "tian", "目": "mu", "心": "xin",
            "人": "ren", "大": "da", "天": "tian", "子": "zi",
            "女": "nv", "国": "guo", "学": "xue", "中": "zhong",
            "文": "wen", "明": "ming", "花": "hua", "狗": "gou",
            "猫": "mao", "鸟": "niao", "鱼": "yu", "马": "ma",
            "门": "men", "窗": "chuang", "桌": "zhuo", "椅": "yi",
            "床": "chuang","书": "shu", "车": "che", "球": "qiu",
            "红": "hong", "蓝": "lan", "绿": "lv", "黄": "huang",
            "黑": "hei", "白": "bai", "圆": "yuan", "方": "fang",
            "梨": "li", "香": "xiang", "蕉": "jiao", "葡": "pu",
            "萄": "tao", "西": "xi", "瓜": "gua", "橙": "cheng",
        }
        return table.get(ch, ch.lower())

    def export_state(self) -> Dict[str, Any]:
        return {
            "audio_encoder": "AudioSemanticEncoder",
            "glyph_encoder": "GlyphSemanticEncoder",
            "semantic_encoder": "SemanticConceptEncoder",
            "aligner": "ChineseMultimodalAligner",
            "supported_characters": len(self._char_to_pinyin.__func__(None)),
        }
