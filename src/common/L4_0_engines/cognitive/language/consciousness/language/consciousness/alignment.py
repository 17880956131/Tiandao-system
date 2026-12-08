# -*- coding: utf-8 -*-
"""
======================================================================
LanguageConsciousnessAlignment — 语言↔意识双向对齐与概念溯源系统

此文件是 re-export 壳，保持对外兼容。
实际实现已按语义边界拆分为 4 个文件：

  1. language_consciousness_provenance.py — 概念溯源系统
     - SourceEvent, ConceptProvenance, ConceptProvenanceTracker

  2. language_consciousness_encoder.py — 双向编码器 + 对齐训练器
     - LanguageConsciousnessEncoder, AlignmentSample,
       BidirectionalAlignmentTrainer

  3. language_consciousness_dialogue.py — 语言-意识对话核心
     - LanguageConsciousnessDialogue

  4. language_consciousness_myth.py — 神话投影引擎 (Mixin)
     - MythProjectionMixin

原有的 from common.L5_0_core.language_consciousness_alignment import ...
  → 继续正常工作
======================================================================
"""
from __future__ import annotations

from common.L4_0_engines.cognitive.language.consciousness.language.consciousness.provenance import (
    ConceptProvenance,
    ConceptProvenanceTracker,
    SourceEvent,
)
from common.L4_0_engines.cognitive.language.consciousness.language.consciousness.encoder import (
    AlignmentSample,
    BidirectionalAlignmentTrainer,
    LanguageConsciousnessEncoder,
)
from common.L4_0_engines.cognitive.language.consciousness.language.consciousness.dialogue import (
    LanguageConsciousnessDialogue,
)
from common.L4_0_engines.cognitive.language.consciousness.language.consciousness.myth import (
    MythProjectionMixin,
)
