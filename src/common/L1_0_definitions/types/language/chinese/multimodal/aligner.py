"""
中文多模态对齐器 — 四模态余弦相似度 + 象形联想构建

验证四个模态(音/形/意/象形)是否收敛到同一概念:
  对同一概念, 四种模态的编码向量应该高度相似。
  通过余弦相似度矩阵评估对齐度。

象形联想:
  glyph编码器产生的pictographic_score会额外激活一个"视觉形状分量",
  该分量与semantic编码器中物体的视觉形状属性对齐。
"""
from __future__ import annotations
import hashlib
import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
try:
    from common.L2_0_tools.importer.dynamic import inject_locals
except ImportError:
    inject_locals = lambda g, n, c: None

try:
    inject_locals(globals(), "core.wave_monitor", "CognitiveWaveState")
    inject_locals(globals(), "core.prototype_convergence", "PrototypeConvergenceTracker")
except Exception as e:
    logger.debug("模块操作失败: %s", e)

logger = logging.getLogger(__name__)


@dataclass
class ModalityVector:
    """一个模态的编码结果"""
    modality: str
    concept_id: str
    wave: "CognitiveWaveState"
    vector: np.ndarray
    confidence: float
    metadata: Dict[str, Any]


@dataclass
class MultimodalAlignmentResult:
    """四模态对齐结果"""
    concept_id: str
    concept_label: str
    vectors: Dict[str, ModalityVector]
    pairwise_similarities: Dict[str, Dict[str, float]]
    alignment_score: float
    is_convergent: bool
    dominant_modality: str
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "concept_id": self.concept_id,
            "concept_label": self.concept_label,
            "modalities_present": list(self.vectors.keys()),
            "pairwise_similarities": self.pairwise_similarities,
            "alignment_score": self.alignment_score,
            "is_convergent": self.is_convergent,
            "dominant_modality": self.dominant_modality,
            "detail": self.detail,
        }


class ChineseMultimodalAligner:
    """
    四模态对比对齐器 — 验证四个模态(音/形/意/象形)是否收敛到同一概念。
    """

    ALIGNMENT_THRESHOLD = 0.7
    MODALITY_PAIRS = [
        ("audio", "glyph"), ("audio", "semantic"),
        ("glyph", "semantic"), ("audio", "pictographic"),
        ("glyph", "pictographic"),
    ]

    def __init__(self, tracker: Optional["PrototypeConvergenceTracker"] = None):
        self._tracker = tracker

    def compute_similarity(self, vec_a: np.ndarray,
                           vec_b: np.ndarray) -> float:
        na = np.linalg.norm(vec_a) + 1e-8
        nb = np.linalg.norm(vec_b) + 1e-8
        return float(np.dot(vec_a, vec_b) / (na * nb))

    def align(self, audio_vec: Optional[ModalityVector],
              glyph_vec: Optional[ModalityVector],
              semantic_vec: Optional[ModalityVector]) -> MultimodalAlignmentResult:
        vectors: Dict[str, ModalityVector] = {}
        if audio_vec is not None:
            vectors["audio"] = audio_vec
        if glyph_vec is not None:
            vectors["glyph"] = glyph_vec
            if glyph_vec.metadata.get("glyph_features"):
                gf = glyph_vec.metadata["glyph_features"]
                if hasattr(gf, 'pictographic_score') and gf.pictographic_score > 0.4:
                    picto = self._build_pictographic_vector(glyph_vec, semantic_vec)
                    if picto is not None:
                        vectors["pictographic"] = picto
        if semantic_vec is not None:
            vectors["semantic"] = semantic_vec

        concept_id = semantic_vec.concept_id if semantic_vec else (
            audio_vec.concept_id if audio_vec else "unknown")

        pairwise: Dict[str, Dict[str, float]] = {}
        sims = []
        modalities = list(vectors.keys())
        for i in range(len(modalities)):
            for j in range(i + 1, len(modalities)):
                mi, mj = modalities[i], modalities[j]
                sim = self.compute_similarity(
                    vectors[mi].vector, vectors[mj].vector)
                if mi not in pairwise:
                    pairwise[mi] = {}
                pairwise[mi][mj] = round(sim, 4)
                if mj not in pairwise:
                    pairwise[mj] = {}
                pairwise[mj][mi] = round(sim, 4)
                sims.append(sim)

        alignment_score = float(np.mean(sims)) if sims else 0.0
        is_convergent = alignment_score > self.ALIGNMENT_THRESHOLD

        dominant = max(vectors, key=lambda m: vectors[m].confidence)

        if is_convergent:
            detail = f"四模态对齐良好 ({len(modalities)}模态, 平均相似度={alignment_score:.3f})"
        elif alignment_score > 0.5:
            detail = f"部分对齐 ({len(modalities)}模态, 平均相似度={alignment_score:.3f}), 建议增加交互样本"
        else:
            detail = f"对齐不足 ({len(modalities)}模态, 平均相似度={alignment_score:.3f}), 需要更多跨模态训练"

        return MultimodalAlignmentResult(
            concept_id=concept_id,
            concept_label=concept_id,
            vectors=vectors,
            pairwise_similarities=pairwise,
            alignment_score=round(alignment_score, 4),
            is_convergent=is_convergent,
            dominant_modality=dominant,
            detail=detail,
        )

    def _build_pictographic_vector(self, glyph_vec: ModalityVector,
                                   semantic_vec: Optional[ModalityVector]
                                   ) -> Optional[ModalityVector]:
        gf = glyph_vec.metadata.get("glyph_features")
        if gf is None:
            return None
        hint_hash = int(hashlib.md5(
            f"picto_{getattr(gf, 'visual_shape_hint', 'default')}".encode()
        ).hexdigest(), 16)
        rng = np.random.RandomState(hint_hash % (2**31))

        base = glyph_vec.vector.copy()
        if semantic_vec is not None:
            base = base * 0.4 + semantic_vec.vector * 0.6
        noise = rng.randn(len(base)).astype(np.float32) * 0.05
        picto_vec = base + noise
        picto_vec = picto_vec / (np.linalg.norm(picto_vec) + 1e-8)

        return ModalityVector(
            modality="pictographic",
            concept_id=glyph_vec.concept_id,
            wave=glyph_vec.wave,
            vector=picto_vec,
            confidence=getattr(gf, 'pictographic_score', 0.5),
            metadata={"source": "pictographic_alignment",
                      "hint": getattr(gf, 'visual_shape_hint', '')},
        )


__all__ = ["ModalityVector", "MultimodalAlignmentResult", "ChineseMultimodalAligner"]
