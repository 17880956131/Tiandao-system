
# -*- coding: utf-8 -*-
"""
频率特征提取和动态频率分析
"""

import numpy as np
from typing import Dict, Any, List, Optional


def extract_frequency_features(
    frequency_buffer: List[Dict[str, Any]],
    buffer_size: int
) ->Optional[Dict[str, Any]]:
    """从频率缓冲区提取特征"""
    if len(frequency_buffer) < buffer_size:
        return None

    state_changes = []
    for i in range(1, len(frequency_buffer)):
        prev_state = frequency_buffer[i-1]
        curr_state = frequency_buffer[i]

        prev_values = []
        curr_values = []

        for key, value in prev_state.items():
            if isinstance(value, (int, float)):
                prev_values.append(value)
                if key in curr_state and isinstance(curr_state[key], (int, float)):
                    curr_values.append(curr_state[key])
                else:
                    curr_values.append(0.0)

        if prev_values and curr_values:
            change_rate = np.linalg.norm(
                np.array(curr_values) - np.array(prev_values))
            state_changes.append(change_rate)

    if not state_changes:
        return None

    fft_result = np.fft.fft(state_changes)
    frequencies = np.fft.fftfreq(len(state_changes))

    magnitudes = np.abs(fft_result)
    positive_freq_indices = frequencies > 0
    positive_freqs = frequencies[positive_freq_indices]
    positive_mags = magnitudes[positive_freq_indices]

    if len(positive_freqs) > 0:
        dominant_freq_idx = np.argmax(positive_mags)
        dominant_freq = positive_freqs[dominant_freq_idx]
        dominant_mag = positive_mags[dominant_freq_idx]

        total_energy = np.sum(positive_mags**2)
        energy_distribution = positive_mags**2 / total_energy if total_energy > 0 else positive_mags

        return {
            'dominant_frequency': float(dominant_freq),
            'dominant_magnitude': float(dominant_mag),
            'energy_distribution': energy_distribution.tolist(),
            'frequencies': positive_freqs.tolist(),
            'magnitudes': positive_mags.tolist(),
            'state_changes': state_changes
        }

    return None


def get_dynamic_frequency(
    frequency_buffer: List[Dict[str, Any]],
    buffer_size: int,
    cognitive_state: Dict[str, Any]
) ->List[float]:
    """获取动态频率特征"""
    frequency_buffer.append(cognitive_state.copy())
    if len(frequency_buffer) > buffer_size:
        frequency_buffer.pop(0)

    frequency_features = extract_frequency_features(
        frequency_buffer, buffer_size)

    if frequency_features:
        feature_vector = [
            frequency_features['dominant_frequency'],
            frequency_features['dominant_magnitude'],
            np.mean(frequency_features['state_changes']),
            np.std(frequency_features['state_changes'])
        ]
        return feature_vector

    return [0.0, 0.0, 0.0, 0.0]
