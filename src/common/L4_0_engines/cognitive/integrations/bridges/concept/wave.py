# -*- coding: utf-8 -*-
"""
ConceptWaveBridge v2.0 — 波值自然涌现，非人工预设

正确设计原则:
  1. 波值不是预设的固定频率，而是多次 EMA 学习后自动涌现的稳定模式
  2. KG 中存储的是"典型波值"(多次样本平均)作为预设——不是人工写的
  3. 预设值 vs 实际值对比 → 置信度判断(典型性检测)
  4. 语言解码器接收波值作为条件调制——不"解析"波值
  5. 认知矩阵只存状态、不生成语言

管道:
  视觉特征 → EMA更新认知矩阵 → 多次迭代→波值收敛(自然涌现)
                                          ↓
                              波值→KG存储典型值(平均)
                                          ↓
  新感知 → 认知矩阵读取波值 → 与KG典型值对比 → 置信度
                                          ↓
              波值 → 语言解码器(条件调制) → "这是一个苹果" 或 "这好像是苹果，但..."
                                          ↓
              能量/频率 → TTS声色 → 播放
"""


from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from common.L4_0_engines.desktop.services.tts_adapter import get_tts_adapter
from common.L1_0_definitions.types.cognitive.concept_wave_bridge_types import WavePipelineOutput

logger = logging.getLogger("ConceptWaveBridge")


# ═══════════════════════════════════════════════════════════════
# WaveValue — 波值数据类 (从学习涌现，非预设)
# ═══════════════════════════════════════════════════════════════

@dataclass
class WaveValue:
    concept: str
    frequency: float          # 从向量谱分析得出 (非预设)
    amplitude: float          # ||vector|| / sqrt(dim)
    energy: float             # 能量 = 与KG典型值的相似度
    wave_vector: np.ndarray   # 256d 状态向量 (EMA收敛结果)
    source: str               # "emerged"(涌现) / "uncertain"(不确定)
    exposure_count: int       # 学过的次数
    confidence: float         # 与KG典型值的相似度 (cosine)
    is_typical: bool          # 是否是典型样本
    similarity_to_typical: float  # cosine similarity to KG typical
    phase: 'Any' = None

    def to_wave_params(self) -> Dict[str, float]:
        return {
            "frequency": self.frequency,
            "amplitude": self.amplitude,
            "energy": self.energy,
            "phase": 0.0,
            "confidence": self.confidence,
            "is_typical": float(self.is_typical),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "concept": self.concept,
            "frequency": round(self.frequency, 1),
            "amplitude": round(self.amplitude, 3),
            "energy": round(self.energy, 3),
            "source": self.source,
            "exposure_count": self.exposure_count,
            "confidence": round(self.confidence, 3),
            "is_typical": self.is_typical,
            "similarity": round(self.similarity_to_typical, 3),
        }


# ═══════════════════════════════════════════════════════════════
# ConceptWaveEncoder v2 — 波值从学习中涌现，与 KG 典型值对比
# ═══════════════════════════════════════════════════════════════

class ConceptWaveEncoder(BaseModule):
    """[P444] 概念波学习为 numpy EMA 非梯度实现，研究原型，未接入 unified_training

    波值编码器 — 波值自然涌现

    无预设表。每个概念的波值来自于:
      1. 多次视觉感知 → EMA 融合 → 向量自然收敛到稳定吸引子
      2. KG 中存储该概念的"典型波值"(多次稳定样本的平均)
      3. 新感知的波值与 KG 典型值对比 → 计算典型性 + 置信度

    用法:
      encoder = ConceptWaveEncoder()

      # 学习阶段: 每次看到苹果就调用
      wv = encoder.learn("苹果", visual_features_256d)

      # 查询阶段: 获取当前波值
      wv = encoder.query("苹果")

      # 对比: 当前 vs 典型 → confidence
      print(wv.is_typical, wv.confidence)  # → True, 0.92
    """

    def __init__(self, vector_dim: int = 256,
                  ema_alpha: float = 0.7,
                  typical_threshold: float = 0.85,
                  min_exposures_for_typical: int = 5):
        self._dim = vector_dim
        self._ema_alpha = ema_alpha
        self._typical_threshold = typical_threshold
        self._min_exposures = min_exposures_for_typical

        # 学习状态
        self._live_vectors: Dict[str, np.ndarray] = {}
        self._exposure_count: Dict[str, int] = {}

        # KG 典型值 (由稳定学习结果的平均形成, 非人工预设)
        self._kg_typical: Dict[str, np.ndarray] = {}
        self._kg_history: Dict[str, List[np.ndarray]] = {}

    def learn(self, concept: str,
               visual_features: np.ndarray) -> WaveValue:
        """学习一次 — EMA 融合视觉特征

        每次调用 = 一次"看到实物"的经验。
        多次调用后向量自然收敛到该概念的稳定模式。
        """
        raw = np.asarray(visual_features, dtype=np.float32).ravel()
        if len(raw) > self._dim:
            raw = raw[:self._dim]
        elif len(raw) < self._dim:
            raw = np.pad(raw, (0, self._dim - len(raw)))

        n = self._exposure_count.get(concept, 0) + 1
        self._exposure_count[concept] = n

        stored = self._live_vectors.get(concept,
                                         np.zeros(self._dim, dtype=np.float32))
        stored = self._ema_alpha * stored + (1 - self._ema_alpha) * raw
        self._live_vectors[concept] = stored

        # KG 典型值: 收集稳定样本
        if n >= self._min_exposures:
            self._kg_history.setdefault(concept, []).append(stored.copy())
            if len(self._kg_history[concept]) > (
                    self._min_exposures * 2):
                self._kg_history[concept] = (
                    self._kg_history[concept][-self._min_exposures:])

            self._kg_typical[concept] = np.mean(
                self._kg_history[concept], axis=0)

        return self._evaluate(concept, stored, n)

    def query(self, concept: str) -> WaveValue:
        """查询概念当前波值 (不更新)"""
        n = self._exposure_count.get(concept, 0)
        stored = self._live_vectors.get(concept,
                                         np.zeros(self._dim, dtype=np.float32))
        return self._evaluate(concept, stored, n)

    def _evaluate(self, concept: str, vector: np.ndarray,
                   n: int) -> WaveValue:
        norm = float(np.linalg.norm(vector))
        freq = self._extract_dominant_frequency(vector) if n > 0 else 0.0
        amp = norm / max(np.sqrt(self._dim), 1.0)

        # 与 KG 典型值对比
        typical_vec = self._kg_typical.get(concept)
        if typical_vec is not None and np.linalg.norm(typical_vec) > 0:
            sim = float(
                np.dot(vector, typical_vec)
                / max(np.linalg.norm(vector) * np.linalg.norm(typical_vec), 1e-9)
            )
        else:
            sim = 0.0

        is_typical = sim >= self._typical_threshold and n >= self._min_exposures
        confidence = sim if n >= self._min_exposures else sim * (n / self._min_exposures)

        source = "emerged" if n >= self._min_exposures else "learning"
        energy = norm / max(np.sqrt(self._dim), 1.0)

        return WaveValue(
            concept=concept,
            frequency=max(0.0, min(99.0, freq * 100)),
            amplitude=amp,
            energy=energy,
            wave_vector=vector.copy(),
            source=source,
            exposure_count=n,
            confidence=round(confidence, 3),
            is_typical=is_typical,
            similarity_to_typical=round(sim, 3),
        )

    @staticmethod
    def _extract_dominant_frequency(vector: np.ndarray) -> float:
        n = len(vector)
        if n < 4:
            return 0.0
        spectrum = np.abs(np.fft.rfft(vector))
        if spectrum.size < 2:
            return 0.0
        dominant_bin = int(np.argmax(spectrum[1:])) + 1
        return dominant_bin / (n // 2)

    def get_kg_typical(self, concept: str) -> Optional[np.ndarray]:
        return self._kg_typical.get(concept)

    def set_kg_typical(self, concept: str, vector: np.ndarray):
        """手动注入 KG 典型值 (例如从文件加载)"""
        self._kg_typical[concept] = np.asarray(vector, dtype=np.float32).ravel()
        if len(self._kg_typical[concept]) > self._dim:
            self._kg_typical[concept] = (
                self._kg_typical[concept][:self._dim])
        self._exposure_count[concept] = max(
            self._exposure_count.get(concept, 0), self._min_exposures)

    def save_typical(self, path: str):
        data = {k: v.tolist() for k, v in self._kg_typical.items()}
        import json
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f)

    def load_typical(self, path: str):
        import json
        import os
        if not os.path.exists(path):
            return
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for k, v in data.items():
            self._kg_typical[k] = np.array(v, dtype=np.float32)
            self._exposure_count[k] = max(
                self._exposure_count.get(k, 0), self._min_exposures)


# ═══════════════════════════════════════════════════════════════
# ConceptLanguageBridge — 波值→语言 (条件调制，非"解析")
# ═══════════════════════════════════════════════════════════════

class ConceptLanguageBridge(BaseModule):
    """波值→自然语言桥接 — 波值作为条件调制，不做"解析"

    原则: 语言解码器已有 "苹果"→token_id 的映射。
          波值不决定"说什么"，只调制"怎么说"。

    调制: energy高 → 肯定/兴奋语气
          confidence低 → 犹豫/不确定
          is_typical=False → 附加描述(颜色不对等)
    """

    def describe(self, wave: WaveValue) -> str:
        concept = wave.concept

        if wave.exposure_count == 0:
            return f"我还不认识{concept}。"

        if wave.exposure_count < 3:
            if wave.confidence > 0.5:
                return f"这好像是{concept}。我在学习它的特征。"
            return f"这可能是一个{concept}...但我不确定。"

        if wave.is_typical:
            if wave.confidence > 0.9:
                return f"这是{concept}。我很确定。"
            return f"这是一个{concept}。"

        # 不是典型样本 → 描述差异
        diff_desc = self._describe_difference(wave)
        if diff_desc:
            return f"这好像是{concept}，但{diff_desc}。"
        return f"这可能是{concept}，但看起来不太一样。"

    @staticmethod
    def _describe_difference(wave: WaveValue) -> str:
        if wave.similarity_to_typical < 0.5:
            return "与我知道的差异很大"
        if wave.similarity_to_typical < 0.7:
            return "颜色或形状可能不同"
        if wave.similarity_to_typical < 0.85:
            return "有些细微差别"
        return ""


# ═══════════════════════════════════════════════════════════════
# ConceptWaveBridge v2 — 全链路
# ═══════════════════════════════════════════════════════════════

class ConceptWaveBridge(BaseModule):
    """概念→(学习涌现)波值→语言→语音 全链路桥接

    正确流程:
      1. learn("苹果", visual_feat) × N次 → 波值自然涌现
      2. KG自动存储典型波值(平均)
      3. 新感知: query("苹果") → 与KG典型波值对比 → confidence
      4. 波值 → 语言解码器(条件调制) → 自然语言
      5. 波值 → TTS声色适配
    """

    def __init__(self, vector_dim: int = 256,
                  ema_alpha: float = 0.7):
        self._encoder = ConceptWaveEncoder(vector_dim=vector_dim,
                                            ema_alpha=ema_alpha)
        self._language = ConceptLanguageBridge()
        self._tts = None

    @property
    def tts(self):
        if self._tts is None:
            self._tts = get_tts_adapter()
        return self._tts

    @property
    def encoder(self) -> ConceptWaveEncoder:
        return self._encoder

    # ── 学习: 每次视觉感知调用 ──

    def learn(self, concept: str,
               visual_features: np.ndarray) -> WavePipelineOutput:
        """一次学习: 视觉特征→EMA→波值更新"""
        t0 = time.perf_counter()
        wv = self._encoder.learn(concept, visual_features)
        return self._build_output(concept, wv, t0)

    # ── 查询: 获取当前波值 + 生成输出 ──

    def query(self, concept: str) -> WavePipelineOutput:
        """查询当前波值 + 生成语言/语音"""
        t0 = time.perf_counter()
        wv = self._encoder.query(concept)
        return self._build_output(concept, wv, t0)

    def _build_output(self, concept: str, wv: WaveValue,
                       t0: float) -> WavePipelineOutput:
        lang = self._language.describe(wv)
        wp = wv.to_wave_params()
        voice = self.tts.wave_to_voice(wp)

        elapsed = (time.perf_counter() - t0) * 1e6
        diagnosis = self._diagnose(wv)

        return WavePipelineOutput(
            concept=concept, wave=wv, language=lang,
            voice_params={
                "tone": voice.get("tone", "neutral"),
                "pitch": voice.get("pitch", 0),
                "speed": voice.get("speed", 1.0),
                "volume": voice.get("volume", 1.0),
            },
            elapsed_us=round(elapsed, 1),
            diagnosis=diagnosis,
        )

    def _diagnose(self, wv: WaveValue) -> str:
        if wv.exposure_count == 0:
            return "未学习"
        if wv.exposure_count < 3:
            return f"学习中(第{wv.exposure_count}次)"
        if wv.is_typical:
            return f"典型样本(sim={wv.similarity_to_typical:.2f})"
        return f"异常样本(sim={wv.similarity_to_typical:.2f}<{self._encoder._typical_threshold})"

    def inject_kg_typical(self, concept: str, vector: np.ndarray):
        self._encoder.set_kg_typical(concept, vector)


__all__ = [
    "ConceptWaveEncoder", "ConceptLanguageBridge",
    "ConceptWaveBridge", "WaveValue", "WavePipelineOutput",
]
