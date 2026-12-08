"""
中文多模态语义编码器 — Re-export Shell

拆分历史:
  - chinese_audio_encoder.py      → AudioSemanticEncoder (音)
  - chinese_glyph_encoder.py       → GlyphFeatures, GlyphSemanticEncoder (形)
  - chinese_semantic_encoder.py    → SemanticConceptEncoder (意)
  - chinese_multimodal_aligner.py  → ModalityVector, AlignmentResult, ChineseMultimodalAligner
  - chinese_semantic_fusion.py     → MultimodalConceptResult, ChineseSemanticFusion (融合)
"""
from common.L4_0_engines.language.chinese.audio.encoder import AudioSemanticEncoder
from common.L4_0_engines.language.chinese.glyph.encoder import (
    GlyphFeatures,
    GlyphSemanticEncoder
)
from common.L4_0_engines.language.chinese.semantic.chinese.semantic.encoder import SemanticConceptEncoder
from common.L4_0_engines.language.chinese.multimodal.aligner import (
    ModalityVector, AlignmentResult, ChineseMultimodalAligner,
)
from common.L4_0_engines.language.chinese.semantic.fusion import (
    MultimodalConceptResult, ChineseSemanticFusion,
)

__all__ = [
    "AudioSemanticEncoder",
    "GlyphFeatures",
    "GlyphSemanticEncoder",
    "SemanticConceptEncoder",
    "ModalityVector",
    "AlignmentResult",
    "ChineseMultimodalAligner",
    "MultimodalConceptResult",
    "ChineseSemanticFusion",
]
