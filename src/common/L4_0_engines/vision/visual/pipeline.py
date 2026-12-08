# -*- coding: utf-8 -*-
"""视觉认知管道 - 子模块3

数据流: 检测结果 -> 语义提取 -> 波值生成 -> SNN脉冲 -> 认知矩阵 -> 认知状态输出

纯类型定义已下沉到 L1: common.L1_0_definitions.types.vision.visual_pipeline_types
"""

from typing import List, Dict, Optional
import numpy as np
import logging
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.vision.visual_pipeline_types import (
    SemanticFeature,
    WaveValue,
    SpikeSequence,
    VisualCognitiveState,
)


class SemanticExtractor(BaseModule):
    def __init__(self, vector_dim=64):
        self.vector_dim = vector_dim

    def extract(self, detections: List[Dict]) -> List[SemanticFeature]:
        features = []
        for det in detections:
            bbox = det.get('bbox', (0, 0, 640, 480))
            x1, y1, x2, y2 = bbox
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            spatial = self._spatial_importance(cx, cy)
            label, conf = det.get('label', 'unknown'), det.get('confidence', 0.5)
            vec = np.random.randn(self.vector_dim) * conf
            vec = vec / (np.linalg.norm(vec) + 1e-8)
            features.append(SemanticFeature(label=label, confidence=conf,
                position=(cx, cy), spatial_importance=spatial * conf,
                semantic_vector=vec))
        return features

    def _spatial_importance(self, x, y):
        d = np.sqrt((x - 320) ** 2 + (y - 240) ** 2)
        return 1.0 - (d / np.sqrt(320 ** 2 + 240 ** 2))


class WaveValueGenerator(BaseModule):
    CATEGORY_FREQ = {'person': 60.0, 'car': 45.0, 'tree': 30.0,
                     'building': 25.0, 'default': 40.0}

    def generate(self, features: List[SemanticFeature]) -> List[WaveValue]:
        waves = []
        for f in features:
            freq = self.CATEGORY_FREQ.get(f.label.lower(), 40.0)
            amp = f.confidence * f.spatial_importance
            phase = np.arctan2(f.position[1], f.position[0])
            energy = amp
            waves.append(WaveValue(frequency=freq, amplitude=amp,
                                   phase=phase, energy=energy))
        return waves


class SpikeGenerator(BaseModule):
    def __init__(self, neuron_count=512, time_steps=100):
        self.nc = neuron_count
        self.ts = time_steps

    def generate(self, waves: List[WaveValue]) -> SpikeSequence:
        spikes = np.zeros((self.nc, self.ts))
        for idx, w in enumerate(waves):
            ni = idx % self.nc
            for t in range(self.ts):
                val = w.amplitude * np.sin(2 * np.pi * w.frequency *
                                           t / self.ts + w.phase)
                spikes[ni, t] = 1 if val > 0.3 else 0
        return SpikeSequence(spikes=spikes, neuron_count=self.nc,
                            time_steps=self.ts)


class CognitiveMatrixIntegrator(BaseModule):
    def __init__(self, matrix_dim=256):
        self.matrix_dim = matrix_dim
        self.cognitive_matrix = np.eye(matrix_dim) * 0.1

    def integrate(self, spikes: SpikeSequence) -> VisualCognitiveState:
        import time
        sr = np.mean(spikes.spikes)
        awareness = np.clip(sr * 10.0, 0.0, 1.0)
        attention = np.clip(np.max(np.mean(spikes.spikes, axis=1)), 0.0, 1.0)
        energy = np.sum(spikes.spikes) / (spikes.neuron_count * spikes.time_steps)
        corr = np.corrcoef(spikes.spikes[:min(10, spikes.neuron_count)])
        coherence = np.mean(np.abs(corr)) if corr.ndim > 1 else 0.5
        self.cognitive_matrix = (0.9 * self.cognitive_matrix +
                                 0.1 * np.eye(self.matrix_dim) * sr)
        spike_count = int(np.sum(spikes.spikes))
        current_peak = float(np.max(spikes.spikes)) if spikes.spikes.size > 0 else 0.0
        return VisualCognitiveState(
            awareness=awareness, attention=attention,
            energy=energy, coherence=coherence,
            active_entities=[], entity_similarities={},
            spike_count=spike_count, current_peak=current_peak,
            timestamp=time.time(),
        )


class VisualCognitivePipeline(BaseModule):
    def __init__(self, vector_dim=64, neuron_count=512, time_steps=100):
        self.logger = logging.getLogger(__name__)
        self.extractor = SemanticExtractor(vector_dim)
        self.wave_gen = WaveValueGenerator()
        self.spike_gen = SpikeGenerator(neuron_count, time_steps)
        self.integrator = CognitiveMatrixIntegrator()
        self.history: List[VisualCognitiveState] = []

    def process(self, detections: List[Dict]) -> VisualCognitiveState:
        self.logger.info("处理 %d 条检测结果", len(detections))
        feats = self.extractor.extract(detections)
        waves = self.wave_gen.generate(feats)
        spikes = self.spike_gen.generate(waves)
        state = self.integrator.integrate(spikes)
        state.dominant_categories = self._dominant(feats)
        state.attention_focus = self._focus(feats)
        self.history.append(state)
        if len(self.history) > 100:
            self.history.pop(0)
        return state

    def _dominant(self, feats):
        cats = {}
        for f in feats:
            cats[f.label] = cats.get(f.label, 0) + f.confidence
        total = sum(cats.values()) or 1
        return {k: v / total for k, v in
                sorted(cats.items(), key=lambda x: x[1], reverse=True)[:5]}

    def _focus(self, feats):
        if not feats:
            return None
        return max(feats, key=lambda f: f.spatial_importance).position

    def get_status(self):
        return {'pipeline_steps': ['语义提取', '波值生成', '脉冲生成', '认知整合'],
                'history_len': len(self.history),
                'matrix_dim': self.integrator.matrix_dim}


__all__ = ['VisualCognitivePipeline', 'SemanticFeature', 'WaveValue',
           'SpikeSequence', 'VisualCognitiveState']
