
# -*- coding: utf-8 -*-
"""
时空处理和状态生成
"""

import time
import numpy as np
from typing import Dict, Any, Tuple, List
from common.L4_1_models.cognitive.cognitive_types import SpatioTemporalState
from .extraction import get_time_of_day


def generate_spatio_temporal_state(
    visual_features: Dict[str, Any],
    spatio_temporal_info: Dict[str, Any]
) ->SpatioTemporalState:
    """生成时空状态"""
    timestamp = spatio_temporal_info.get('timestamp', time.time())
    time_context = spatio_temporal_info.get('time_context', {})
    position = spatio_temporal_info.get('position', (0.0, 0.0, 0.0))
    space_context = spatio_temporal_info.get('space_context', {})
    spatial_relations = spatio_temporal_info.get('spatial_relations', {})
    temporal_relations = spatio_temporal_info.get('temporal_relations', {})

    spatio_temporal_pattern = generate_spatio_temporal_pattern(
        timestamp, position)

    confidence = visual_features.get('confidence', 0.0)

    return SpatioTemporalState(
        time_point=timestamp,
        time_context=time_context,
        space_point=position,
        space_context=space_context,
        spatial_relations=spatial_relations,
        temporal_relations=temporal_relations,
        spatio_temporal_pattern=spatio_temporal_pattern,
        confidence=confidence,
        timestamp=timestamp
    )


def generate_spatio_temporal_pattern(timestamp: float, position: Tuple[float, float, float]) -> List[float]:
    """生成时空模式"""
    pattern = []
    for i in range(100):
        t = i / 100.0
        time_component = np.sin(2 * np.pi * 0.1 * timestamp + t)
        space_component = np.sin(
            2 * np.pi * 0.01 * (position[0] + position[1] + position[2]) + t)
        combined = 0.5 * time_component + 0.5 * space_component
        pattern.append(float(combined))
    return pattern


def analyze_spatial_relations(spatial_relations: Dict[str, Any]) -> Dict[str, Any]:
    """分析空间关系"""
    return {
        'relation_count': len(spatial_relations),
        'dominant_relation': list(spatial_relations.keys())[0] if spatial_relations else 'none',
        'complexity': min(1.0, len(spatial_relations) / 5.0)
    }


def analyze_temporal_relations(temporal_relations: Dict[str, Any]) -> Dict[str, Any]:
    """分析时间关系"""
    return {
        'relation_count': len(temporal_relations),
        'dominant_relation': list(temporal_relations.keys())[0] if temporal_relations else 'none',
        'complexity': min(1.0, len(temporal_relations) / 5.0)
    }


def analyze_spatio_temporal_correlation(spatio_temporal_state: SpatioTemporalState) -> float:
    """分析时空相关性"""
    pattern = spatio_temporal_state.spatio_temporal_pattern
    if len(pattern) < 2:
        return 0.0

    correlation = np.corrcoef(pattern[:-1], pattern[1:])[0, 1]
    return float(abs(correlation))


def analyze_spatio_temporal_relations(spatio_temporal_state: SpatioTemporalState) -> Dict[str, Any]:
    """分析时空关系"""
    spatial_analysis = analyze_spatial_relations(
        spatio_temporal_state.spatial_relations)
    temporal_analysis = analyze_temporal_relations(
        spatio_temporal_state.temporal_relations)
    spatio_temporal_correlation = analyze_spatio_temporal_correlation(
        spatio_temporal_state)

    return {
        'spatial_analysis': spatial_analysis,
        'temporal_analysis': temporal_analysis,
        'spatio_temporal_correlation': spatio_temporal_correlation
    }


def integrate_spatio_temporal_pattern(spatio_temporal_state: SpatioTemporalState) -> List[float]:
    """整合时空模式"""
    return spatio_temporal_state.spatio_temporal_pattern


def generate_spatio_temporal_result(
    spatio_temporal_state: SpatioTemporalState,
    spatio_temporal_analysis: Dict[str, Any]
) ->Dict[str, Any]:
    """生成时空处理结果"""
    confidence = spatio_temporal_state.confidence

    correlation = spatio_temporal_analysis.get(
        'spatio_temporal_correlation', 0.0)
    confidence = min(1.0, confidence * (1 + 0.2 * correlation))

    if confidence > 0.8:
        response = f"I see a {spatio_temporal_state.space_context.get('environment', 'unknown')} object at position {spatio_temporal_state.space_point} at {get_time_of_day(spatio_temporal_state.time_point)}"
    elif confidence > 0.6:
        response = f"This appears to be an object in a {spatio_temporal_state.space_context.get('environment', 'unknown')} environment"
    elif confidence > 0.4:
        response = f"I'm not sure what this is, but it's in a {spatio_temporal_state.space_context.get('environment', 'unknown')} place"
    else:
        response = "I need more information to identify this object and its location"

    return {
        'recognition': 'object',
        'confidence': confidence,
        'certainty': 'high' if confidence > 0.8 else 'medium' if confidence > 0.6 else 'low' if confidence > 0.4 else 'very_low',
        'response': response,
        'spatio_temporal_context': {
            'time': get_time_of_day(spatio_temporal_state.time_point),
            'environment': spatio_temporal_state.space_context.get('environment', 'unknown'),
            'position': spatio_temporal_state.space_point
        }
    }
