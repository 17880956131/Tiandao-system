
# -*- coding: utf-8 -*-
"""
波生成和处理
"""

import time
import numpy as np
from typing import Dict, Any, List
from common.L4_1_models.cognitive.cognitive_types import WavePattern, CognitiveModelState


def generate_wave_pattern(frequency: float, amplitude: float, phase: float) -> List[float]:
    """生成波形模式"""
    pattern = []
    for i in range(100):
        t = i / 100.0
        value = amplitude * np.sin(2 * np.pi * frequency * t + phase)
        pattern.append(float(value))
    return pattern


def encode_to_wave(representation: Dict[str, Any]) -> WavePattern:
    """将表示编码为波动模式"""
    confidence = representation.get('confidence', 0.0)
    info_metrics = representation.get('information_metrics', {})

    average_entropy = info_metrics.get('average_entropy', 0.0)

    base_frequency = 40.0 + (confidence * 20.0)
    entropy_factor = 1.0 + (average_entropy * 0.5)
    frequency = base_frequency * entropy_factor
    frequency = min(90.0, max(30.0, frequency))

    base_amplitude = 0.5 + (confidence * 0.3)
    amplitude_factor = 1.0 + (average_entropy * 0.4)
    amplitude = base_amplitude * amplitude_factor
    amplitude = min(1.0, max(0.3, amplitude))

    phase = np.random.uniform(0, 2 * np.pi) * average_entropy

    pattern = generate_wave_pattern(frequency, amplitude, phase)

    if confidence > 0.8 and average_entropy < 0.3:
        state = CognitiveModelState.PERCEPTION
    elif confidence > 0.6 and average_entropy < 0.5:
        state = CognitiveModelState.THOUGHT
    elif confidence > 0.4 or average_entropy < 0.7:
        state = CognitiveModelState.REFLECTION
    else:
        state = CognitiveModelState.CREATION

    return WavePattern(
        frequency=frequency,
        amplitude=amplitude,
        phase=phase,
        pattern=pattern,
        state=state,
        timestamp=time.time()
    )


def generate_initial_wave(features: Dict[str, Any]) -> WavePattern:
    """从特征生成初始波"""
    confidence = features.get('confidence', 0.0)
    uncertainty = 1.0 - confidence

    base_frequency = 30.0 + (confidence * 30.0)
    uncertainty_factor = 1.0 + (uncertainty * 0.6)
    frequency = base_frequency * uncertainty_factor
    frequency = min(90.0, max(30.0, frequency))

    base_amplitude = 0.3 + (confidence * 0.4)
    amplitude_factor = 1.0 + (uncertainty * 0.5)
    amplitude = base_amplitude * amplitude_factor
    amplitude = min(1.0, max(0.3, amplitude))

    phase = np.random.uniform(0, 2 * np.pi) * (1.0 + uncertainty)

    pattern = generate_wave_pattern(frequency, amplitude, phase)

    if confidence > 0.8:
        state = CognitiveModelState.PERCEPTION
    elif confidence > 0.6:
        state = CognitiveModelState.THOUGHT
    elif confidence > 0.4:
        state = CognitiveModelState.REFLECTION
    else:
        state = CognitiveModelState.CREATION

    return WavePattern(
        frequency=frequency,
        amplitude=amplitude,
        phase=phase,
        pattern=pattern,
        state=state,
        timestamp=time.time()
    )


def align_wave(initial_wave: WavePattern, representations: List[Dict[str, Any]]) -> WavePattern:
    """对齐波动模式"""
    best_frequency = initial_wave.frequency
    best_amplitude = initial_wave.amplitude
    best_phase = initial_wave.phase
    best_confidence = 0.0

    for rep in representations:
        confidence = rep.get('confidence', 0.0)
        if confidence > best_confidence:
            best_confidence = confidence
            best_frequency = 40.0 + (confidence * 30.0)
            best_amplitude = 0.5 + (confidence * 0.5)
            best_phase = np.random.uniform(0, 2 * np.pi)

    pattern = generate_wave_pattern(best_frequency, best_amplitude, best_phase)

    if best_confidence > 0.8:
        state = CognitiveModelState.PERCEPTION
    elif best_confidence > 0.6:
        state = CognitiveModelState.THOUGHT
    elif best_confidence > 0.4:
        state = CognitiveModelState.REFLECTION
    else:
        state = CognitiveModelState.CREATION

    return WavePattern(
        frequency=best_frequency,
        amplitude=best_amplitude,
        phase=best_phase,
        pattern=pattern,
        state=state,
        timestamp=time.time()
    )


def process_wave(wave_pattern: WavePattern) -> Dict[str, Any]:
    """处理波动模式，生成识别结果"""
    confidence = (wave_pattern.amplitude - 0.5) * 2.0

    if confidence > 0.8:
        return {
            'recognition': 'apple',
            'confidence': confidence,
            'certainty': 'high',
            'response': 'I see a red apple'
        }
    elif confidence > 0.6:
        return {
            'recognition': 'apple',
            'confidence': confidence,
            'certainty': 'medium',
            'response': 'This looks like an apple'
        }
    elif confidence > 0.4:
        return {
            'recognition': 'unknown',
            'confidence': confidence,
            'certainty': 'low',
            'response': "I'm not sure what this is"
        }
    else:
        return {
            'recognition': 'unknown',
            'confidence': confidence,
            'certainty': 'very_low',
            'response': 'I need more information to identify this'
        }


def decode_wave(wave_pattern: WavePattern) -> Dict[str, Any]:
    """解码波动模式"""
    confidence = (wave_pattern.amplitude - 0.5) * 2.0

    if confidence > 0.8:
        return {
            'recognition': 'apple',
            'confidence': confidence,
            'certainty': 'high',
            'response': 'This is definitely an apple'
        }
    elif confidence > 0.6:
        return {
            'recognition': 'apple',
            'confidence': confidence,
            'certainty': 'medium',
            'response': 'This appears to be an apple'
        }
    elif confidence > 0.4:
        return {
            'recognition': 'unknown',
            'confidence': confidence,
            'certainty': 'low',
            'response': 'This might be an apple'
        }
    else:
        return {
            'recognition': 'unknown',
            'confidence': confidence,
            'certainty': 'very_low',
            'response': 'I cannot identify this object'
        }


def extract_past_states(wave_history: List[WavePattern], count: int) -> List[str]:
    """从波历史中提取过去状态"""
    past_states = []

    for wave in reversed(wave_history):
        if len(past_states) >= count:
            break
        confidence = (wave.amplitude - 0.5) * 2.0
        if confidence > 0.6:
            state = 'apple'
        else:
            state = 'unknown'
        past_states.insert(0, state)

    return past_states
