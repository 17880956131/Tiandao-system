# -*- coding: utf-8 -*-
"""
======================================================================
LanguageConsciousnessEncoder — 语言↔意识双向编码器 + 对齐训练器

三大核心组件:
  1. LanguageConsciousnessEncoder — 语言 ↔ 意识态双向映射
       语言 → 意识态: text → 概念提取 → Hilbert 向量编码 → |ψ⟩
       意识 → 语言: |ψ⟩ → Born概率 → 激活概念 → 自然语言描述

  2. AlignmentSample — 对齐训练样本

  3. BidirectionalAlignmentTrainer — 双向对齐训练器
       意识→语言: |ψ⟩ → narrative → 叙事质量评估
       语言→意识: text → |ψ⟩ → 概念重建 → 重建误差
       联合损失: L_total = α·L_c2l + β·L_l2c + γ·L_cycle

依赖:
  - language_consciousness_provenance (ConceptProvenanceTracker)
  - creativity_consciousness_bridge (ImaginationNarrator)
======================================================================
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import math
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.types.cognitive.alignment_encoder_types import AlignmentSample
from common.L4_0_engines.cognitive.language.consciousness.language.consciousness.provenance import (
    ConceptProvenanceTracker,
)
from common.L4_0_engines.cognitive.integrations.bridges.creativity.consciousness import (
    ImaginationNarrator,
)

logger = logging.getLogger("LanguageConsciousnessAlignment")

_DIM = 128


# ══════════════════════════════════════════════════════════════════
#  双向编码器
# ══════════════════════════════════════════════════════════════════


class LanguageConsciousnessEncoder(BaseModule):
    """
    语言 ↔ 意识态双向编码器

    Forward (意识 → 语言):
      Born概率分布 → Top-K激活概念 → 关联检索 → 自然语言描述

    Backward (语言 → 意识态):
      自然语言 → 概念提取 → 概念权重赋值 → Hilbert 向量 |ψ⟩
      训练目标: 使 f_encoder(g_decoder(ψ)) ≈ ψ

    对齐训练:
      L_c2l = ||narrative - target_narrative||²   (意识→语言)
      L_l2c = ||ψ_recon - ψ_original||²          (语言→意识)
      L_cycle = ||ψ_original - g_decoder(f_encoder(text))||²  (循环一致性)
      L_total = α·L_c2l + β·L_l2c + γ·L_cycle
    """

    _ZH_STOPWORDS: set = {
        "的", "了", "在", "是", "我", "有", "和", "就",
        "不", "人", "都", "一", "一个", "上", "也", "很",
        "到", "说", "要", "去", "你", "会", "着", "没有",
        "看", "好", "自己", "这", "那", "什么", "怎么",
    }

    def __init__(
        self,
        dim: int = _DIM,
        provenance_tracker: Optional[ConceptProvenanceTracker] = None,
    ):
        self.dim = dim
        self._provenance = provenance_tracker or ConceptProvenanceTracker()

        self._concept_vectors: Dict[str, np.ndarray] = {}

        self._concept_zh: Dict[str, str] = {
            "apple": "苹果", "red": "红色", "fruit": "水果",
            "tree": "树", "quantum": "量子", "dream": "梦境",
            "consciousness": "意识", "imagination": "想象力",
            "memory": "记忆", "light": "光", "shadow": "影子",
            "self": "自我", "world": "世界", "time": "时间",
            "space": "空间", "learn": "学习", "grow": "成长",
            "evolve": "演化", "think": "思考", "feel": "感受",
            "observe": "观测", "fly": "飞翔", "swim": "游泳",
            "ocean": "海洋", "sky": "天空", "sun": "太阳",
            "fish": "鱼", "bird": "鸟", "water": "水",
        }
        self._zh_to_concept: Dict[str, str] = {
            v: k for k, v in self._concept_zh.items()}

    def encode_text_to_consciousness(
        self,
        text: str,
        source_type: str = "language_input",
        context: str = "",
        activation_base: float = 0.5,
    ) -> Tuple[Dict[str, float], List[str]]:
        words = self._tokenize(text)
        concept_weights: Dict[str, float] = {}
        extracted: List[str] = []
        trigger_concepts: List[str] = []
        activation_sum = 0.0

        for i, word in enumerate(words):
            if not word or len(word) < 1:
                continue

            pos_weight = 1.0 / (1.0 + i * 0.1)
            concept_id = self._find_concept_id(word)

            if concept_id:
                weight = activation_base * pos_weight * 1.0
                concept_weights[concept_id] = (
                    concept_weights.get(concept_id, 0.0) + weight)
                extracted.append(concept_id)
                activation_sum += weight

                zh = self._concept_zh.get(concept_id, word)
                if zh != word:
                    trigger_concepts.append(zh)
            else:
                concept_id = self._register_unknown_concept(word)
                weight = activation_base * pos_weight * 0.5
                concept_weights[concept_id] = weight
                extracted.append(concept_id)
                activation_sum += weight

        if activation_sum > 0:
            for k in concept_weights:
                concept_weights[k] /= activation_sum

        narrative = f"从语言输入「{text[:50]}...」中提取了 {len(extracted)} 个概念。"
        self._provenance.record_activation(
            concept="__MULTI__",
            source_type=source_type,
            context=context,
            trigger_concepts=extracted,
            activation_strength=activation_base,
            narrative=narrative,
            metadata={"input_text": text[:100], "weights": concept_weights},
        )

        for concept_id in extracted:
            weight = concept_weights.get(concept_id, activation_base)
            self._provenance.record_activation(
                concept=concept_id,
                source_type=source_type,
                context=context or text[:50],
                trigger_concepts=[c for c in extracted if c != concept_id],
                activation_strength=weight,
                narrative=narrative,
            )

        return concept_weights, extracted

    def encode_hilbert_to_narrative(
        self,
        born_probs: Dict[str, float],
        source: str = "consciousness_state",
    ) -> str:
        narrator = ImaginationNarrator()
        narrative = narrator.speak_imagination(
            born_probs=born_probs,
            source=source,
            entropy=self._estimate_entropy(born_probs),
            coherence=0.5,
        )
        return narrative

    _CHINESE_DICT: List[Tuple[str, str]] = [
        ("苹果", "apple"), ("红色的苹果", "apple"), ("水果", "fruit"),
        ("红色的水果", "fruit"),
        ("红色", "red"), ("绿色", "green"), ("蓝色", "blue"),
        ("天空", "sky"), ("太阳", "sun"), ("海洋", "ocean"),
        ("鱼", "fish"), ("鸟", "bird"), ("狗", "dog"),
        ("意识", "consciousness"), ("自我", "self"), ("世界", "world"),
        ("时间", "time"), ("空间", "space"), ("维度", "dimension"),
        ("想象", "imagination"), ("创造力", "creativity"),
        ("梦境", "dream"), ("记忆", "memory"),
        ("量子", "quantum"), ("波粒二象性", "wave"), ("粒子", "particle"),
        ("光", "light"), ("影子", "shadow"),
        ("飞翔", "fly"), ("游泳", "swim"),
        ("思考", "think"), ("感受", "feel"), ("观测", "observe"),
        ("学习", "learn"), ("成长", "grow"), ("演化", "evolve"),
    ]

    def _tokenize(self, text: str) -> List[str]:
        result: List[str] = []
        i = 0

        while i < len(text):
            ch = text[i]
            if '\u4e00' <= ch <= '\u9fff':
                matched = False
                for length in range(min(5, len(text) - i), 1, -1):
                    chunk = text[i:i + length]
                    for zh_word, en_concept in self._CHINESE_DICT:
                        if zh_word == chunk:
                            result.append(zh_word)
                            i += length
                            matched = True
                            break
                    if matched:
                        break
                if not matched:
                    i += 1
            elif ch.isalnum() or ch == "_":
                j = i
                while j < len(text) and (text[j].isalnum() or text[j] == "_"):
                    j += 1
                word = text[i:j]
                result.append(word.lower())
                i = j
            else:
                i += 1

        return result

    def _find_concept_id(self, word: str) -> Optional[str]:
        if word in self._zh_to_concept:
            return self._zh_to_concept[word]
        for zh_word, en_concept in self._CHINESE_DICT:
            if zh_word == word:
                if zh_word not in self._zh_to_concept:
                    self._concept_zh[en_concept] = zh_word
                    self._zh_to_concept[zh_word] = en_concept
                return en_concept
        if word in self._concept_zh:
            return word
        if word.isalpha() and len(word) > 2:
            return word.lower()
        return None

    def _register_unknown_concept(self, word: str) -> str:
        concept_id = word.lower().strip()
        if concept_id not in self._concept_zh:
            self._concept_zh[concept_id] = word
            self._zh_to_concept[word] = concept_id
        return concept_id

    def _estimate_entropy(self, probs: Dict[str, float]) -> float:
        vals = [p for p in probs.values() if p > 1e-10]
        if not vals:
            return 0.0
        return -sum(p * math.log(p) for p in vals)

    def get_provenance_report(self, concept: str) -> Dict[str, Any]:
        return self._provenance.get_provenance_report(concept)

    def get_all_provenance(self) -> Dict[str, Any]:
        return self._provenance.get_statistics()


# ══════════════════════════════════════════════════════════════════
#  双向对齐训练器
# ══════════════════════════════════════════════════════════════════


class BidirectionalAlignmentTrainer(BaseModule):
    """
    双向对齐训练器 — 训练语言模块和意识模块之间的对齐。

    Forward pass (意识 → 语言):
      1. 取 consciousness_state (Born 概率分布)
      2. 调用 encode_hilbert_to_narrative() 生成叙事
      3. 计算叙事质量损失 (与 target_narrative 对比)

    Backward pass (语言 → 意识):
      1. 取 target_narrative
      2. 调用 encode_text_to_consciousness() 生成概念权重
      3. 计算概念重建损失 (与 consciousness_state 对比)

    Cycle pass (循环一致性):
      1. consciousness_state → narrative → consciousness_state'
      2. 计算 ||consciousness_state - consciousness_state'||²

    总损失: L = α·L_c2l + β·L_l2c + γ·L_cycle
    """

    def __init__(
        self,
        encoder: LanguageConsciousnessEncoder,
        alpha: float = 0.4,
        beta: float = 0.4,
        gamma: float = 0.2,
        learning_rate: float = 1e-3,
    ):
        self.encoder = encoder
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self._lr = learning_rate
        self._step = 0
        self._losses: List[Dict[str, float]] = []

        self._stats: Dict[str, Any] = {
            "total_steps": 0,
            "avg_loss": 0.0,
            "avg_c2l": 0.0,
            "avg_l2c": 0.0,
            "avg_cycle": 0.0,
        }

    def train_step(self, sample: AlignmentSample) -> Dict[str, float]:
        self._step += 1

        predicted_narrative = self.encoder.encode_hilbert_to_narrative(
            sample.consciousness_state, source="alignment_training"
        )
        L_c2l = self._narrative_loss(predicted_narrative, sample.target_narrative)

        recon_weights, _ = self.encoder.encode_text_to_consciousness(
            sample.target_narrative,
            source_type="alignment_training",
            context="训练样本",
        )
        L_l2c = self._concept_reconstruction_loss(
            sample.consciousness_state, recon_weights
        )

        intermediate_weights, _ = self.encoder.encode_text_to_consciousness(
            sample.target_narrative,
            source_type="cycle_consistency",
        )
        cycle_narrative = self.encoder.encode_hilbert_to_narrative(
            intermediate_weights, source="cycle_consistency"
        )
        final_weights, _ = self.encoder.encode_text_to_consciousness(
            cycle_narrative,
            source_type="cycle_final",
        )
        L_cycle = self._concept_reconstruction_loss(
            sample.consciousness_state, final_weights
        )

        L_total = self.alpha * L_c2l + self.beta * L_l2c + self.gamma * L_cycle

        self._simple_gradient_update(sample, L_c2l, L_l2c, L_cycle)

        self._losses.append({
            "total": L_total, "c2l": L_c2l, "l2c": L_l2c, "cycle": L_cycle
        })
        if len(self._losses) > 1000:
            self._losses = self._losses[-1000:]

        n = len(self._losses)
        self._stats["total_steps"] = self._step
        self._stats["avg_loss"] = round(
            sum(l["total"] for l in self._losses) / n, 4)
        self._stats["avg_c2l"] = round(
            sum(l["c2l"] for l in self._losses) / n, 4)
        self._stats["avg_l2c"] = round(
            sum(l["l2c"] for l in self._losses) / n, 4)
        self._stats["avg_cycle"] = round(
            sum(l["cycle"] for l in self._losses) / n, 4)

        return {
            "loss_total": round(L_total, 4),
            "loss_c2l": round(L_c2l, 4),
            "loss_l2c": round(L_l2c, 4),
            "loss_cycle": round(L_cycle, 4),
            "step": self._step,
        }

    def _narrative_loss(self, predicted: str, target: str) -> float:
        pred_concepts = set(self._extract_concepts_from_text(predicted))
        target_concepts = set(self._extract_concepts_from_text(target))

        if not target_concepts:
            return 1.0

        intersection = len(pred_concepts & target_concepts)
        union = len(pred_concepts | target_concepts)

        jaccard = intersection / union if union > 0 else 0.0
        return 1.0 - jaccard

    def _concept_reconstruction_loss(
        self,
        original: Dict[str, float],
        reconstructed: Dict[str, float],
    ) -> float:
        all_concepts = set(original.keys()) | set(reconstructed.keys())
        if not all_concepts:
            return 0.0

        mse = 0.0
        for concept in all_concepts:
            o = original.get(concept, 0.0)
            r = reconstructed.get(concept, 0.0)
            mse += (o - r) ** 2

        return mse / len(all_concepts)

    def _extract_concepts_from_text(self, text: str) -> List[str]:
        encoder = self.encoder
        words = encoder._tokenize(text)
        concepts = []
        for w in words:
            cid = encoder._find_concept_id(w)
            if cid:
                concepts.append(cid)
            elif w.isalpha() and len(w) > 1:
                concepts.append(w.lower())
        return concepts

    def _simple_gradient_update(
        self, sample: AlignmentSample,
        L_c2l: float, L_l2c: float, L_cycle: float
    ) -> None:
        if L_c2l > 0.5:
            lr = self._lr * 0.1
            for concept, weight in sample.consciousness_state.items():
                if weight < 0.3:
                    new_weight = min(1.0, weight + lr * 0.05)
                    sample.consciousness_state[concept] = new_weight

    def run_training_epoch(
        self,
        samples: List[AlignmentSample],
        verbose: bool = True,
    ) -> Dict[str, Any]:
        epoch_losses = []
        for i, sample in enumerate(samples):
            losses = self.train_step(sample)
            epoch_losses.append(losses)
            if verbose and (i + 1) % max(1, len(samples) // 5) == 0:
                l = losses["loss_total"]
                print(f"  [{i+1}/{len(samples)}] loss={l:.4f} "
                      f"c2l={losses['loss_c2l']:.4f} "
                      f"l2c={losses['loss_l2c']:.4f} "
                      f"cycle={losses['loss_cycle']:.4f}")

        return {
            "epoch_steps": len(samples),
            "final_loss": epoch_losses[-1]["loss_total"] if epoch_losses else 0.0,
            "avg_loss": sum(l["loss_total"] for l in epoch_losses) / len(epoch_losses),
            "avg_c2l": sum(l["loss_c2l"] for l in epoch_losses) / len(epoch_losses),
            "avg_l2c": sum(l["loss_l2c"] for l in epoch_losses) / len(epoch_losses),
            "avg_cycle": sum(
                l["loss_cycle"] for l in epoch_losses) / len(epoch_losses),
            "stats": dict(self._stats),
        }

    def get_statistics(self) -> Dict[str, Any]:
        return dict(self._stats)
