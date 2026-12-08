# -*- coding: utf-8 -*-
"""音频认知管道 — 对标 VisualCognitivePipeline

数据流: 音频特征向量 → 语义提取 → 波值生成 → SNN脉冲 → 认知矩阵 → 认知状态输出

与视觉管道对称：
  VisualCognitivePipeline: 检测结果 → 语义 → 波值 → 脉冲 → 认知状态
  AudioCognitivePipeline:  音频特征 → 语义 → 波值 → 脉冲 → 认知状态

输入：UnifiedMultimodalEncoder.encode_audio() 返回的256维特征 + energy元数据
输出：AudioCognitiveState (awareness/attention/energy/coherence/dominant_sounds)
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class AudioSemanticExtractor:
    """从256维音频特征中提取语义信息

    模拟听觉皮层的频率分析：
      - 能量带分析（低频/中频/高频）
      - 频谱熵（声音复杂度）
      - 节奏检测（能量波动）
      - 声源定位线索（如果有立体声）
    """

    def __init__(self, feature_dim: int = 256, n_bands: int = 8):
        self.feature_dim = feature_dim
        self.n_bands = n_bands

    def extract(self, audio_features: np.ndarray,
                energy: float = 0.0,
                metadata: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """从音频特征提取语义实体

        Returns:
            List of {"label", "confidence", "band", "energy", "semantic_vector"}
        """
        feat = np.asarray(audio_features, dtype=np.float32).flatten()
        if feat.size == 0:
            return []

        # 分带分析：将256维特征分成8个频带
        band_size = max(1, feat.size // self.n_bands)
        entities = []
        for i in range(self.n_bands):
            start = i * band_size
            end = min(start + band_size, feat.size)
            band_feat = feat[start:end]
            band_energy = float(np.sqrt(np.mean(band_feat ** 2)))
            band_entropy = float(-np.sum(
                np.abs(band_feat) * np.log(np.abs(band_feat) + 1e-8)
            )) if band_feat.size > 0 else 0.0

            # 只有能量超过阈值的频带才作为"听觉实体"
            threshold = 0.05
            if band_energy > threshold:
                label = self._band_label(i, band_energy, band_entropy)
                confidence = min(1.0, band_energy * 2.0)
                semantic_vec = band_feat / (np.linalg.norm(band_feat) + 1e-8)
                entities.append({
                    "label": label,
                    "confidence": confidence,
                    "band": i,
                    "band_energy": band_energy,
                    "band_entropy": band_entropy,
                    "semantic_vector": semantic_vec,
                })

        # 全局能量实体
        if energy > 0.01:
            entities.append({
                "label": "环境音" if energy < 0.3 else "强声源",
                "confidence": min(1.0, energy),
                "band": -1,
                "band_energy": energy,
                "band_entropy": 0.5,
                "semantic_vector": feat / (np.linalg.norm(feat) + 1e-8),
            })

        return entities

    @staticmethod
    def _band_label(band_idx: int, energy: float, entropy: float) -> str:
        """频带→声音类型标签（模拟）"""
        labels = [
            "低频轰鸣",   # 0-31: 低频
            "低音节奏",   # 32-63
            "人声基频",   # 64-125
            "人声泛音",   # 126-250
            "中频环境",   # 251-500
            "高频细节",   # 501-1000
            "尖锐噪声",   # 1001-2000
            "超高频",     # 2000+
        ]
        idx = min(band_idx, len(labels) - 1)
        if entropy > 5.0:
            return labels[idx] + "(复杂)"
        elif energy > 0.3:
            return labels[idx] + "(强)"
        return labels[idx]


class AudioWaveValueGenerator:
    """音频语义实体 → 认知波值

    对标 VisualCognitivePipeline.WaveValueGenerator
    不同频带对应不同频率，能量对应振幅。
    """

    BAND_FREQ = {
        0: 20.0,   # 低频
        1: 35.0,
        2: 80.0,   # 人声基频
        3: 150.0,
        4: 300.0,  # 中频
        5: 600.0,
        6: 1200.0, # 高频
        7: 2400.0, # 超高频
        -1: 100.0, # 全局
    }

    def generate(self, entities: List[Dict]) -> List[Dict[str, float]]:
        waves = []
        for ent in entities:
            freq = self.BAND_FREQ.get(ent.get("band", -1), 100.0)
            amp = ent.get("confidence", 0.5) * ent.get("band_energy", 0.1)
            phase = ent.get("band", 0) * 0.5  # 不同频带不同相位
            energy = ent.get("band_energy", 0.1)
            waves.append({
                "frequency": freq,
                "amplitude": float(amp),
                "phase": float(phase),
                "energy": float(energy),
                "label": ent.get("label", "unknown"),
            })
        return waves


class AudioSpikeGenerator:
    """音频波值 → SNN脉冲序列

    对标 VisualCognitivePipeline.SpikeGenerator
    """

    def __init__(self, neuron_count: int = 512, time_steps: int = 100):
        self.nc = neuron_count
        self.ts = time_steps

    def generate(self, waves: List[Dict]) -> np.ndarray:
        spikes = np.zeros((self.nc, self.ts), dtype=np.float32)
        for idx, w in enumerate(waves):
            ni = idx % self.nc
            freq = w.get("frequency", 100.0)
            amp = w.get("amplitude", 0.1)
            phase = w.get("phase", 0.0)
            for t in range(self.ts):
                val = amp * np.sin(2 * np.pi * freq * t / self.ts + phase)
                spikes[ni, t] = 1.0 if val > 0.2 else 0.0
        return spikes


class AudioCognitiveMatrixIntegrator:
    """SNN脉冲 → 认知状态

    对标 VisualCognitivePipeline.CognitiveMatrixIntegrator
    输出与视觉管道相同的字段：awareness/attention/energy/coherence
    """

    def __init__(self, matrix_dim: int = 256):
        self.matrix_dim = matrix_dim
        self.cognitive_matrix = np.eye(matrix_dim) * 0.1

    def integrate(self, spikes: np.ndarray,
                  entities: List[Dict]) -> Dict[str, Any]:
        if spikes.size == 0:
            return {
                "awareness": 0.0, "attention": 0.0,
                "energy": 0.0, "coherence": 0.5,
                "spike_count": 0, "dominant_sounds": {},
            }

        spike_rate = float(np.mean(spikes))
        awareness = float(np.clip(spike_rate * 10.0, 0.0, 1.0))
        attention = float(np.clip(np.max(np.mean(spikes, axis=1)), 0.0, 1.0))
        energy = float(np.sum(spikes) / (spikes.shape[0] * spikes.shape[1]))

        # 相干性：神经元间活动相关性（全零时回退0.5）
        if spikes.shape[0] >= 2 and np.sum(spikes) > 0:
            sample = spikes[:min(20, spikes.shape[0])]
            corr = np.corrcoef(sample)
            if np.any(np.isnan(corr)):
                coherence = 0.5
            else:
                coherence = float(np.mean(np.abs(corr[np.triu_indices_from(corr, 1)]))) if corr.size > 1 else 0.5
        else:
            coherence = 0.5

        # 更新认知矩阵（滑动平均）
        self.cognitive_matrix = (
            0.9 * self.cognitive_matrix +
            0.1 * np.eye(self.matrix_dim) * spike_rate
        )

        # 主导声音
        dominant = {}
        for ent in entities:
            label = ent.get("label", "unknown")
            dominant[label] = dominant.get(label, 0) + ent.get("confidence", 0)
        total = sum(dominant.values()) or 1.0
        dominant = {k: v / total for k, v in
                    sorted(dominant.items(), key=lambda x: x[1], reverse=True)[:5]}

        return {
            "awareness": awareness,
            "attention": attention,
            "energy": energy,
            "coherence": float(np.clip(coherence, 0.0, 1.0)),
            "spike_count": int(np.sum(spikes)),
            "dominant_sounds": dominant,
            "entity_count": len(entities),
            "timestamp": time.time(),
        }


class AudioCognitivePipeline:
    """音频认知管道 — 对标 VisualCognitivePipeline

    完整流程：音频特征 → 语义提取 → 波值 → SNN脉冲 → 认知状态
    """

    def __init__(self, feature_dim: int = 256, neuron_count: int = 512,
                 time_steps: int = 100):
        self.logger = logging.getLogger(__name__)
        self.extractor = AudioSemanticExtractor(feature_dim=feature_dim)
        self.wave_gen = AudioWaveValueGenerator()
        self.spike_gen = AudioSpikeGenerator(neuron_count, time_steps)
        self.integrator = AudioCognitiveMatrixIntegrator()
        self.history: List[Dict] = []

    def process(self, audio_features: np.ndarray,
                energy: float = 0.0,
                metadata: Optional[Dict] = None) -> Dict[str, Any]:
        """处理音频特征，输出认知状态

        Args:
            audio_features: 256维音频特征向量（来自UnifiedMultimodalEncoder）
            energy: 音频能量（RMS）
            metadata: 额外元数据

        Returns:
            AudioCognitiveState dict
        """
        feat = np.asarray(audio_features, dtype=np.float32).flatten()

        # 1. 语义提取
        entities = self.extractor.extract(feat, energy=energy, metadata=metadata)

        # 2. 波值生成
        waves = self.wave_gen.generate(entities)

        # 3. SNN脉冲生成
        spikes = self.spike_gen.generate(waves)

        # 4. 认知矩阵整合
        state = self.integrator.integrate(spikes, entities)

        # 历史记录
        self.history.append(state)
        if len(self.history) > 100:
            self.history.pop(0)

        return state

    def get_status(self) -> Dict[str, Any]:
        return {
            "pipeline_steps": ["语义提取", "波值生成", "脉冲生成", "认知整合"],
            "history_len": len(self.history),
            "matrix_dim": self.integrator.matrix_dim,
            "feature_dim": self.extractor.feature_dim,
        }


__all__ = [
    "AudioCognitivePipeline",
    "AudioSemanticExtractor",
    "AudioWaveValueGenerator",
    "AudioSpikeGenerator",
    "AudioCognitiveMatrixIntegrator",
]
