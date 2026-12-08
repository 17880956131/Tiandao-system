
# -*- coding: utf-8 -*-
"""
特征提取和评估
"""

import time
import numpy as np
from typing import Dict, Any


def extract_visual_features(visual_input: Dict[str, Any]) -> Dict[str, Any]:
    """从视觉输入中提取视觉特征"""
    return {
        'shape': visual_input.get('shape', 'unknown'),
        'color': visual_input.get('color', 'unknown'),
        'texture': visual_input.get('texture', 'unknown'),
        'size': visual_input.get('size', 0),
        'confidence': visual_input.get('confidence', 0.0)
    }


def get_time_of_day(timestamp: float) -> str:
    """获取时间所属时段"""
    hour = time.localtime(timestamp).tm_hour
    if 6 <= hour < 12:
        return 'morning'
    elif 12 <= hour < 18:
        return 'afternoon'
    elif 18 <= hour < 22:
        return 'evening'
    else:
        return 'night'


def get_day_of_week(timestamp: float) -> str:
    """获取星期几"""
    day = time.localtime(timestamp).tm_wday
    days = ['monday', 'tuesday', 'wednesday',
            'thursday', 'friday', 'saturday', 'sunday']
    return days[day]


def get_season(timestamp: float) -> str:
    """获取季节"""
    month = time.localtime(timestamp).tm_mon
    if 3 <= month <= 5:
        return 'spring'
    elif 6 <= month <= 8:
        return 'summer'
    elif 9 <= month <= 11:
        return 'autumn'
    else:
        return 'winter'


def extract_spatio_temporal_info(visual_input: Dict[str, Any]) -> Dict[str, Any]:
    """从视觉输入中提取时空信息"""
    timestamp = visual_input.get('timestamp', time.time())
    time_context = visual_input.get('time_context', {
        'time_of_day': get_time_of_day(timestamp),
        'day_of_week': get_day_of_week(timestamp),
        'season': get_season(timestamp)
    })

    position = visual_input.get('position', (0.0, 0.0, 0.0))
    space_context = visual_input.get('space_context', {
        'environment': 'unknown',
        'lighting': 'unknown',
        'distance': 0.0
    })

    spatial_relations = visual_input.get('spatial_relations', {})
    temporal_relations = visual_input.get('temporal_relations', {})

    return {
        'timestamp': timestamp,
        'time_context': time_context,
        'position': position,
        'space_context': space_context,
        'spatial_relations': spatial_relations,
        'temporal_relations': temporal_relations
    }


def extract_state_vector(
    visual_features: Dict[str, Any],
    spatio_temporal_info: Dict[str, Any]
) -> np.ndarray:
    """从视觉特征和时空信息中提取状态向量"""
    confidence = visual_features.get('confidence', 0.0)
    size = visual_features.get('size', 0) / 1000.0

    position = spatio_temporal_info.get('position', (0.0, 0.0, 0.0))
    timestamp = spatio_temporal_info.get('timestamp', time.time())
    time_of_day = get_time_of_day(timestamp)
    time_of_day_encoding = {
        'morning': 0.25,
        'afternoon': 0.5,
        'evening': 0.75,
        'night': 1.0
    }.get(time_of_day, 0.0)

    state_vector = np.array([
        confidence,
        size,
        position[0] / 10.0,
        position[1] / 10.0,
        position[2] / 10.0,
        time_of_day_encoding
    ])

    return state_vector


def generate_spatial_embedding(space_context: Dict[str, Any]) -> np.ndarray:
    """从空间上下文生成空间嵌入"""
    environment_encoding = {
        'kitchen': 0.0,
        'living_room': 0.25,
        'bedroom': 0.5,
        'bathroom': 0.75,
        'outdoor': 1.0,
        'unknown': 0.5
    }.get(space_context.get('environment', 'unknown'), 0.5)

    lighting_encoding = {
        'bright': 0.0,
        'medium': 0.5,
        'dim': 1.0,
        'unknown': 0.5
    }.get(space_context.get('lighting', 'unknown'), 0.5)

    distance = space_context.get('distance', 0.0)
    distance_encoding = min(1.0, distance / 10.0)

    spatial_embedding = np.array([
        environment_encoding,
        lighting_encoding,
        distance_encoding
    ])

    return spatial_embedding


def assess_spatial_complexity(spatio_temporal_info: Dict[str, Any]) -> float:
    """评估空间复杂度"""
    spatial_complexity = 0.0

    position = spatio_temporal_info.get('position', (0.0, 0.0, 0.0))
    distance_from_origin = np.sqrt(
        position[0]**2 + position[1]**2 + position[2]**2)
    if distance_from_origin > 10.0:
        spatial_complexity += 0.3

    spatial_relations = spatio_temporal_info.get('spatial_relations', {})
    if len(spatial_relations) > 3:
        spatial_complexity += 0.4
    elif len(spatial_relations) > 1:
        spatial_complexity += 0.2

    space_context = spatio_temporal_info.get('space_context', {})
    environment = space_context.get('environment', 'unknown')
    if environment == 'complex':
        spatial_complexity += 0.3
    elif environment == 'moderate':
        spatial_complexity += 0.1

    return min(1.0, spatial_complexity)


def assess_temporal_complexity(spatio_temporal_info: Dict[str, Any]) -> float:
    """评估时间复杂度"""
    temporal_complexity = 0.0

    temporal_relations = spatio_temporal_info.get('temporal_relations', {})
    if len(temporal_relations) > 3:
        temporal_complexity += 0.4
    elif len(temporal_relations) > 1:
        temporal_complexity += 0.2

    time_context = spatio_temporal_info.get('time_context', {})
    time_of_day = time_context.get('time_of_day', 'unknown')
    if time_of_day in ['evening', 'night']:
        temporal_complexity += 0.2

    return min(1.0, temporal_complexity)


def assess_complexity(features: Dict[str, Any]) -> float:
    """评估特征复杂度"""
    complexity = 0.0

    if features.get('shape') == 'complex':
        complexity += 0.3

    if features.get('color') == 'multicolor':
        complexity += 0.2

    if features.get('texture') == 'complex':
        complexity += 0.3

    size = features.get('size', 0)
    if size > 1000:
        complexity += 0.2

    return min(1.0, complexity)


def assess_uncertainty(features: Dict[str, Any]) -> float:
    """评估不确定性"""
    confidence = features.get('confidence', 0.0)
    return max(0.0, 1.0 - confidence)
