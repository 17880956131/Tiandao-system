
# -*- coding: utf-8 -*-
"""
处理模式选择和流程
"""

from typing import Dict
from common.L4_1_models.cognitive.cognitive_types import ProcessingMode


def select_processing_mode(
    complexity: float,
    uncertainty: float,
    spatial_complexity: float,
    temporal_complexity: float,
    adaptive_parameters: Dict[str, float]
) ->ProcessingMode:
    """选择处理模式"""
    flow1_info_gain = (1 - complexity) * (1 - uncertainty) * 0.7
    flow2_info_gain = complexity * uncertainty * 0.8
    spatio_temporal_info_gain = (
        spatial_complexity + temporal_complexity) * 0.5 * 0.9
    hybrid_info_gain = (
        0.33 * (1 - complexity) +
        0.33 * complexity +
        0.34 * (spatial_complexity + temporal_complexity) * 0.5
    ) * (0.5 * (1 - uncertainty) + 0.5 * uncertainty) * 0.7

    flow1_score = flow1_info_gain * (1 + 0.3 * (1 - complexity))
    flow2_score = flow2_info_gain * (1 + 0.3 * complexity)
    spatio_temporal_score = spatio_temporal_info_gain * \
        (1 + 0.4 * (spatial_complexity + temporal_complexity) * 0.5)
    hybrid_score = hybrid_info_gain * (1 + 0.3)

    total_score = flow1_score + flow2_score + spatio_temporal_score + hybrid_score
    if total_score > 0:
        adaptive_parameters['flow1_weight'] = flow1_score / total_score
        adaptive_parameters['flow2_weight'] = flow2_score / total_score
        adaptive_parameters['spatio_temporal_weight'] = spatio_temporal_score / total_score
        adaptive_parameters['hybrid_weight'] = hybrid_score / total_score
    else:
        adaptive_parameters['flow1_weight'] = 0.25
        adaptive_parameters['flow2_weight'] = 0.25
        adaptive_parameters['spatio_temporal_weight'] = 0.25
        adaptive_parameters['hybrid_weight'] = 0.25

    max_score = max(flow1_score, flow2_score,
                    spatio_temporal_score, hybrid_score)

    if (
        flow1_score == max_score and
        flow1_score > adaptive_parameters['mode_switch_threshold']
    ):
        return ProcessingMode.FLOW1
    elif (
        flow2_score == max_score and
        flow2_score > adaptive_parameters['mode_switch_threshold']
    ):
        return ProcessingMode.FLOW2
    elif (
        spatio_temporal_score == max_score and
        spatio_temporal_score > adaptive_parameters['mode_switch_threshold']
    ):
        return ProcessingMode.SPATIO_TEMPORAL
    else:
        return ProcessingMode.HYBRID
