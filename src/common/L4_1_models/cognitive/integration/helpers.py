# -*- coding: utf-8 -*-
"""模型集成流程辅助函数"""

from typing import Dict, Any, List
from common.L3_0_base.models_cognitive.cognitive.branch_predictor import BranchOutcome
import logging
_logger = logging.getLogger(__name__)


def str_to_outcome(outcome_str: str):
    """字符串转BranchOutcome"""
    try:
        return BranchOutcome(outcome_str)
    except ValueError as e:
        _logger.warning("str_to_outcome 执行失败: %s", e)
        return BranchOutcome.UNCERTAIN


def evaluate_execution_result(result: Any, expected_output: Any) -> BranchOutcome:
    """评估执行结果"""
    if result is None:
        return BranchOutcome.NOT_TAKEN
    if expected_output is not None:
        if result == expected_output:
            return BranchOutcome.TAKEN
        else:
            return BranchOutcome.NOT_TAKEN
    return BranchOutcome.TAKEN


def enhance_inputs(inputs: Dict[str, Any], prediction: Dict[str, Any]) -> Dict[str, Any]:
    """使用预测结果增强输入"""
    enhanced = dict(inputs)
    enhanced['prediction_guidance'] = {
        'confidence': prediction.get('confidence', 0.0),
        'predicted_outcome': prediction.get('predicted_outcome'),
        'branch_point': prediction.get('branch_point')
    }
    return enhanced


def update_stats(stats: Dict[str, Any], success: bool, latency_ms: float, confidence: float = 0.0):
    """更新统计信息"""
    stats['total_tasks'] += 1
    if success:
        stats['successful_tasks'] += 1
    else:
        stats['failed_tasks'] += 1
    stats['total_latency_ms'] += latency_ms
    total = stats['total_tasks']
    old_avg = stats['avg_confidence']
    stats['avg_confidence'] = (old_avg * (total - 1) + confidence) / total


def get_performance_report(stats: Dict[str, Any], task_history: List) -> Dict[str, Any]:
    """生成性能报告"""
    total = stats['total_tasks']
    if total == 0:
        return stats
    return {
        **stats,
        'success_rate': stats['successful_tasks'] / total,
        'avg_latency_ms': stats['total_latency_ms'] / total,
        'task_history_count': len(task_history)
    }


def reset_stats() -> Dict[str, Any]:
    """重置统计信息"""
    return {
        'total_tasks': 0,
        'successful_tasks': 0,
        'failed_tasks': 0,
        'total_latency_ms': 0.0,
        'avg_confidence': 0.0
    }
