#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
概念词汇波动与认知意识矩阵波动频率的实时校验对齐
"""
from common.L3_0_base import BaseModule

import numpy as np
import time
from typing import Dict, List, Tuple, Any

from ._types import ConceptWave
import logging
_logger = logging.getLogger(__name__)

try:
    from common.L4_1_models.matrix import get_matrix_class
    CognitiveMatrix = get_matrix_class("cognitive_matrix_unified")
except Exception as e:
    _logger.debug("alignment 执行失败: %s", e)
    try:
        import importlib
        _cm_mod = importlib.import_module("common.L4_1_models.matrix.variants.unified")
        CognitiveMatrix = getattr(_cm_mod, "CognitiveMatrixUnified", None)
    except Exception as e:
        _logger.warning("alignment 执行失败: %s", e)
        CognitiveMatrix = None

try:
    from common.L4_1_models.cognitive.cognitive_types import WavePattern
except ImportError as e:
    _logger.debug("alignment 执行失败: %s", e)
    from .cognitive_types import WavePattern

try:
    from common.L4_1_models.neural.hieroglyphic_neural_network import HieroglyphicNeuralNetwork
except ImportError as e:
    _logger.debug("alignment 执行失败: %s", e)
    try:
        from .hieroglyphic_neural_network import HieroglyphicNeuralNetwork
    except ImportError as e:
        _logger.debug("alignment 执行失败: %s", e)
        HieroglyphicNeuralNetwork = None


class ConceptWaveAlignment(BaseModule):
    """
    概念词汇波动与认知意识矩阵波动的对齐系统
    """

    def __init__(self, cognitive_matrix=None, vocab_size: int = 1000, embedding_dim: int = 256):
        """
        初始化概念波动对齐系统

        Args:
          cognitive_matrix: 认知意识矩阵实例
          vocab_size: 词汇表大小
          embedding_dim: 词嵌入维度
        """
        self.cognitive_matrix = cognitive_matrix
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        # 概念-频率映射
        self.concept_frequency_map = {}
        # 频率波动历史
        self.wave_history = []
        # 对齐阈值
        self.alignment_threshold = 0.8
        # 频率调整系数
        self.frequency_adjustment_factor = 0.1
        # 振幅调整系数
        self.amplitude_adjustment_factor = 0.1

    def generate_concept_wave(self, concept: str, confidence: float = 0.8) -> ConceptWave:
        """
        生成概念词汇的波动模式

        Args:
          concept: 概念词汇
          confidence: 概念识别置信度

        Returns:
          ConceptWave: 概念波动对象
        """
        base_frequency = 40.0 + (hash(concept) % 20)

        frequency = base_frequency + (confidence * 10.0)
        frequency = min(80.0, max(30.0, frequency))

        amplitude = 0.5 + (confidence * 0.4)
        amplitude = min(1.0, max(0.3, amplitude))

        phase = (hash(concept) % 100) / 100.0 * 2 * np.pi

        pattern = self._generate_wave_pattern(frequency, amplitude, phase)

        concept_wave = ConceptWave(
            concept=concept,
            frequency=frequency,
            amplitude=amplitude,
            phase=phase,
            pattern=pattern,
            confidence=confidence
        )

        self.concept_frequency_map[concept] = frequency

        return concept_wave

    def _generate_wave_pattern(self, frequency: float, amplitude: float, phase: float) -> List[float]:
        """生成波形模式"""
        t = np.linspace(0, 1, 100)
        pattern = amplitude * np.sin(2 * np.pi * frequency * t + phase)
        return pattern.tolist()

    def align_with_cognitive_matrix(self, concept_wave: ConceptWave) -> Tuple[ConceptWave, WavePattern, bool]:
        """将概念词汇波动与认知意识矩阵波动对齐"""
        concept_representation = {
            'confidence': concept_wave.confidence,
            'information_metrics': {
                'average_entropy': 1.0 - concept_wave.confidence
            }
        }

        cognitive_wave = self.cognitive_matrix._encode_to_wave(
            concept_representation)

        frequency_diff = abs(concept_wave.frequency - cognitive_wave.frequency)
        amplitude_diff = abs(concept_wave.amplitude - cognitive_wave.amplitude)

        frequency_alignment = max(0.0, 1.0 - (frequency_diff / 20.0))
        amplitude_alignment = max(0.0, 1.0 - (amplitude_diff / 0.5))
        overall_alignment = (frequency_alignment * 0.6 +
                             amplitude_alignment * 0.4)

        if overall_alignment < self.alignment_threshold:
            adjusted_frequency = concept_wave.frequency * (1 - self.frequency_adjustment_factor) + \
                cognitive_wave.frequency * self.frequency_adjustment_factor
            adjusted_amplitude = concept_wave.amplitude * (1 - self.amplitude_adjustment_factor) + \
                cognitive_wave.amplitude * self.amplitude_adjustment_factor

            adjusted_pattern = self._generate_wave_pattern(
                adjusted_frequency, adjusted_amplitude, concept_wave.phase)

            aligned_concept_wave = ConceptWave(
                concept=concept_wave.concept,
                frequency=adjusted_frequency,
                amplitude=adjusted_amplitude,
                phase=concept_wave.phase,
                pattern=adjusted_pattern,
                confidence=concept_wave.confidence
            )

            self.wave_history.append({
                'timestamp': time.time(),
                'original_concept_wave': concept_wave,
                'cognitive_wave': cognitive_wave,
                'aligned_concept_wave': aligned_concept_wave,
                'alignment_score': overall_alignment
            })

            return aligned_concept_wave, cognitive_wave, True
        else:
            return concept_wave, cognitive_wave, False

    def real_time_alignment(self, concepts: List[str]) -> List[Dict[str, Any]]:
        """实时对齐多个概念词汇的波动"""
        alignment_results = []

        for concept in concepts:
            concept_wave = self.generate_concept_wave(concept)
            aligned_wave, cognitive_wave, aligned = self.align_with_cognitive_matrix(
                concept_wave)

            result = {
                'concept': concept,
                'original_frequency': concept_wave.frequency,
                'original_amplitude': concept_wave.amplitude,
                'cognitive_frequency': cognitive_wave.frequency,
                'cognitive_amplitude': cognitive_wave.amplitude,
                'aligned_frequency': aligned_wave.frequency,
                'aligned_amplitude': aligned_wave.amplitude,
                'aligned': aligned,
                'timestamp': time.time()
            }

            alignment_results.append(result)

        return alignment_results

    def get_alignment_score(self, concept: str) -> float:
        """获取概念词汇与认知意识矩阵的对齐分数"""
        concept_wave = self.generate_concept_wave(concept)

        concept_representation = {
            'confidence': concept_wave.confidence,
            'information_metrics': {
                'average_entropy': 1.0 - concept_wave.confidence
            }
        }
        cognitive_wave = self.cognitive_matrix._encode_to_wave(
            concept_representation)

        frequency_diff = abs(concept_wave.frequency - cognitive_wave.frequency)
        amplitude_diff = abs(concept_wave.amplitude - cognitive_wave.amplitude)

        frequency_alignment = max(0.0, 1.0 - (frequency_diff / 20.0))
        amplitude_alignment = max(0.0, 1.0 - (amplitude_diff / 0.5))
        overall_alignment = (frequency_alignment * 0.6 +
                             amplitude_alignment * 0.4)

        return overall_alignment

    def batch_align_concepts(self, concepts: List[str]) -> Dict[str, float]:
        """批量对齐概念词汇并返回对齐分数"""
        alignment_scores = {}

        for concept in concepts:
            score = self.get_alignment_score(concept)
            alignment_scores[concept] = score

        return alignment_scores

    def analyze_alignment_trends(self, window_size: int = 100) -> Dict[str, Any]:
        """分析对齐趋势"""

        if not self.wave_history:
            return {
                'average_alignment_score': 0.0,
                'alignment_trend': 'no_data',
                'most_aligned_concepts': [],
                'least_aligned_concepts': []
            }

        recent_history = self.wave_history[-window_size:]

        average_score = np.mean([h['alignment_score'] for h in recent_history])

        if len(recent_history) >= 2:
            scores = [h['alignment_score'] for h in recent_history]
            trend = 'improving' if scores[-1] > scores[0] else 'declining'
        else:
            trend = 'stable'

        concept_scores = {}
        for h in recent_history:
            concept = h['original_concept_wave'].concept
            if concept not in concept_scores:
                concept_scores[concept] = []
            concept_scores[concept].append(h['alignment_score'])

        concept_average_scores = {}
        for concept, scores in concept_scores.items():
            concept_average_scores[concept] = np.mean(scores)

        sorted_concepts = sorted(
            concept_average_scores.items(), key=lambda x: x[1], reverse=True)
        most_aligned = [c[0] for c in sorted_concepts[:5]]
        least_aligned = [c[0] for c in sorted_concepts[-5:]][::-1]

        return {
            'average_alignment_score': average_score,
            'alignment_trend': trend,
            'most_aligned_concepts': most_aligned,
            'least_aligned_concepts': least_aligned,
            'total_alignments': len(recent_history)
        }


def create_concept_wave_alignment(cognitive_matrix: CognitiveMatrix) -> ConceptWaveAlignment:
    """创建概念波动对齐系统实例"""
    return ConceptWaveAlignment(cognitive_matrix)


if __name__ == '__main__':
    cognitive_matrix = CognitiveMatrix()
    alignment_system = create_concept_wave_alignment(cognitive_matrix)

    test_concepts = ['正义', '幸福', '创新', '自由', '责任']

    results = alignment_system.real_time_alignment(test_concepts)

    print("实时对齐结果:")
    for result in results:
        print(f"概念: {result['concept']}")
        print(
            f"  原始频率: {result['original_frequency']:.2f}Hz, 原始振幅: {result['original_amplitude']:.2f}")
        print(
            f"  认知频率: {result['cognitive_frequency']:.2f}Hz, 认知振幅: {result['cognitive_amplitude']:.2f}")
        print(
            f"  对齐频率: {result['aligned_frequency']:.2f}Hz, 对齐振幅: {result['aligned_amplitude']:.2f}")
        print(f"  是否对齐: {'是' if result['aligned'] else '否'}")
        print()

    trends = alignment_system.analyze_alignment_trends()
    print("对齐趋势分析:")
    print(f"平均对齐分数: {trends['average_alignment_score']:.2f}")
    print(f"对齐趋势: {trends['alignment_trend']}")
    print(f"对齐最好的概念: {trends['most_aligned_concepts']}")
    print(f"对齐最差的概念: {trends['least_aligned_concepts']}")
