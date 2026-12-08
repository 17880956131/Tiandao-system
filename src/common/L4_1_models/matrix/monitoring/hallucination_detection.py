
# -*- coding: utf-8 -*-
"""
幻觉检测和预防
"""

import time
import numpy as np
from typing import Dict, Any, List
from common.L4_1_models.cognitive.cognitive_types import SpatioTemporalState


def check_consistency(
    result: Dict[str, Any],
    context: Dict[str, Any],
    spatio_temporal_history: List[SpatioTemporalState]
) ->float:
    """检查结果一致性"""
    result.get('recognition', 'unknown')

    if spatio_temporal_history:
        recent_states = spatio_temporal_history[-5:]
        consistent_count = 0

        for state in recent_states:
            if 'position' in context:
                current_pos = context['position']
                state_pos = state.space_point
                distance = np.sqrt(
                    (current_pos[0] - state_pos[0])**2 +
                    (current_pos[1] - state_pos[1])**2 +
                    (current_pos[2] - state_pos[2])**2
                )
                if distance < 5.0:
                    consistent_count += 1

        consistency = consistent_count / len(recent_states)
    else:
        consistency = 0.5

    return consistency


def validate_context(result: Dict[str, Any], context: Dict[str, Any]) -> bool:
    """验证结果与上下文的匹配度"""
    recognition = result.get('recognition', 'unknown')

    if 'space_context' in context:
        environment = context['space_context'].get('environment', 'unknown')

        environment_object_mapping = {
            'kitchen': ['apple', 'knife', 'plate'],
            'living_room': ['sofa', 'tv', 'table'],
            'bedroom': ['bed', 'pillow', 'lamp'],
            'outdoor': ['tree', 'car', 'grass']
        }

        if environment in environment_object_mapping:
            expected_objects = environment_object_mapping[environment]
            if recognition not in expected_objects and recognition != 'unknown':
                return False

    if 'time_context' in context:
        time_of_day = context['time_context'].get('time_of_day', 'unknown')

        time_activity_mapping = {
            'morning': ['breakfast', 'coffee', 'newspaper'],
            'afternoon': ['lunch', 'work', 'meeting'],
            'evening': ['dinner', 'tv', 'relaxation'],
            'night': ['sleep', 'rest', 'dark']
        }

        if time_of_day in time_activity_mapping:
            expected_activities = time_activity_mapping[time_of_day]
            response = result.get('response', '')
            activity_match = any(activity in response.lower()
                                 for activity in expected_activities)
            if not activity_match and recognition != 'unknown':
                return False

    return True


def detect_hallucination(
    result: Dict[str, Any],
    context: Dict[str, Any],
    category_cognitive_inertia: Dict[str, Dict[str, float]],
    current_category: str,
    spatio_temporal_history: List[SpatioTemporalState],
    thresholds: Dict[str, float]
) ->Dict[str, Any]:
    """检测幻觉"""
    confidence = result.get('confidence', 0.0)
    consistency = check_consistency(result, context, spatio_temporal_history)
    context_validation = validate_context(result, context)

    inertia_weights = category_cognitive_inertia.get(
        current_category,
        category_cognitive_inertia['default']
    )

    hallucination_score = 0.0

    if confidence < inertia_weights['confidence_threshold']:
        hallucination_score += (1.0 - confidence) * \
            inertia_weights['confidence_weight']

    if consistency < inertia_weights['consistency_threshold']:
        hallucination_score += (1.0 - consistency) * \
            inertia_weights['consistency_weight']

    if not context_validation:
        hallucination_score += inertia_weights['context_penalty']

    is_hallucination = hallucination_score > thresholds['hallucination_detection']

    return {
        'is_hallucination': is_hallucination,
        'hallucination_score': hallucination_score,
        'confidence': confidence,
        'consistency': consistency,
        'context_validation': context_validation,
        'category': current_category,
        'inertia_weights_used': inertia_weights,
        'timestamp': time.time()
    }


def prevent_hallucination(
    result: Dict[str, Any],
    hallucination_result: Dict[str, Any],
    adaptive_parameters: Dict[str, float]
) ->Dict[str, Any]:
    """预防/调整幻觉"""
    if not hallucination_result['is_hallucination']:
        return result

    adjusted_confidence = max(
        0.1,
        result['confidence'] *
        (1 - adaptive_parameters['hallucination_prevention_weight'])
    )

    original_response = result['response']
    if hallucination_result['hallucination_score'] > 0.5:
        adjusted_response = f"I'm not sure, but {original_response.lower()}"
    else:
        adjusted_response = f"This might be {original_response.lower()}"

    if adjusted_confidence > 0.7:
        certainty = 'medium'
    elif adjusted_confidence > 0.4:
        certainty = 'low'
    else:
        certainty = 'very_low'

    return {
        'recognition': result['recognition'],
        'confidence': adjusted_confidence,
        'certainty': certainty,
        'response': adjusted_response,
        'hallucination_adjusted': True
    }
