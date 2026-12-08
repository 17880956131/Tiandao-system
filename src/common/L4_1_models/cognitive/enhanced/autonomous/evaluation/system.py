#!/usr/bin/env python3
"""增强版自主评价系统 - 与国际标准对齐的多维度智能评估"""


from common.L1_0_definitions.types.evaluation.dimension_types import (
    IntelligenceDimension, DimensionMetrics, EvaluationMetrics,
)
import logging
import time
from typing import Dict, Any, Optional, List

from common.L3_0_base.models_cognitive.evaluation.autonomous import (
    EvaluationState,
)


class EnhancedAutonomousEvaluationSystem:
    """增强版自主评价系统 - 参考MLPerf, AgentBench, IQ测试标准"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(name='EnhancedAutonomousEvaluationSystem')
        config = config or {}
        self.state_weight_parameter = config.get('state_weight_parameter', 1.0)
        self.quality_threshold = config.get('quality_threshold', 60.0)
        self.speed_threshold = config.get('speed_threshold', 1.0)
        self.evaluation_interval = config.get('evaluation_interval', 60)
        self.history_window = config.get('history_window', 100)
        self.iq_benchmark = config.get('iq_benchmark', 100)
        self.dimension_weights = config.get('dimension_weights', {'learning': 0.2, 'reasoning': 0.2, 'adaptation': 0.2, 'creativity': 0.2, 'generalization': 0.2})
        self._validate_state_weight_parameter()
        self._validate_dimension_weights()
        self.state = EvaluationState.IDLE
        self.evaluation_history: List[EvaluationMetrics] = []
        self.current_metrics = EvaluationMetrics()
        self.last_evaluation_time = 0

    def _validate_state_weight_parameter(self):
        if not (0.1 <= self.state_weight_parameter <= 10):
            self.logger.warning("状态权重参数 %s 不在有效范围 [0.1, 10] 内,将被设置为 1.0", self.state_weight_parameter)
            self.state_weight_parameter = 1.0

    def _validate_dimension_weights(self):
        total = sum(self.dimension_weights.values())
        if abs(total - 1.0) > 0.001:
            for key in self.dimension_weights:
                self.dimension_weights[key] /= total
            self.logger.warning("维度权重总和不为1,已归一化: %s", self.dimension_weights)

    def calculate_learning_efficiency(self, file_data_quality: float, learning_speed: float) -> float:
        if learning_speed <= 0:
            raise ValueError("学习速度必须大于0")
        quality = max(0.0, min(100.0, file_data_quality))
        return quality / learning_speed

    def calculate_reasoning_score(self, reasoning_data: Optional[Dict[str, Any]] = None) -> float:
        if reasoning_data is None:
            return 70.0
        return max(0.0, min(100.0, reasoning_data.get('score', 70.0)))

    def calculate_adaptation_score(self, adaptation_data: Optional[Dict[str, Any]] = None) -> float:
        if adaptation_data is None:
            return 65.0
        return max(0.0, min(100.0, adaptation_data.get('score', 65.0)))

    def calculate_creativity_score(self, creativity_data: Optional[Dict[str, Any]] = None) -> float:
        if creativity_data is None:
            return 60.0
        return max(0.0, min(100.0, creativity_data.get('score', 60.0)))

    def calculate_generalization_score(self, generalization_data: Optional[Dict[str, Any]] = None) -> float:
        if generalization_data is None:
            return 75.0
        return max(0.0, min(100.0, generalization_data.get('score', 75.0)))

    def calculate_intelligent_level(self, learning_efficiency: float, reasoning_score: float,
                                   adaptation_score: float, creativity_score: float,
                                   generalization_score: float, state_weight_parameter: float = None) -> float:
        if state_weight_parameter is None:
            state_weight_parameter = self.state_weight_parameter
        if state_weight_parameter <= 0:
            self.logger.warning("状态权重参数 %s 无效,使用最小值 0.1", state_weight_parameter)
            state_weight_parameter = 0.1
        weighted_sum = (learning_efficiency * self.dimension_weights['learning'] +
                       reasoning_score * self.dimension_weights['reasoning'] +
                       adaptation_score * self.dimension_weights['adaptation'] +
                       creativity_score * self.dimension_weights['creativity'] +
                       generalization_score * self.dimension_weights['generalization'])
        return self._normalize_to_iq_scale(weighted_sum / state_weight_parameter)

    def _normalize_to_iq_scale(self, intelligent_level: float) -> float:
        if intelligent_level <= 0:
            return 70.0
        elif intelligent_level >= 20:
            return 130.0
        else:
            return 70.0 + (intelligent_level / 20.0) * 60.0

    def evaluate(self, file_data_quality: float, learning_speed: float,
                reasoning_data: Optional[Dict[str, Any]] = None,
                adaptation_data: Optional[Dict[str, Any]] = None,
                creativity_data: Optional[Dict[str, Any]] = None,
                generalization_data: Optional[Dict[str, Any]] = None) -> EvaluationMetrics:
        self.state = EvaluationState.EVALUATING
        try:
            learning_efficiency = self.calculate_learning_efficiency(file_data_quality, learning_speed)
            reasoning_score = self.calculate_reasoning_score(reasoning_data)
            adaptation_score = self.calculate_adaptation_score(adaptation_data)
            creativity_score = self.calculate_creativity_score(creativity_data)
            generalization_score = self.calculate_generalization_score(generalization_data)
            intelligent_level = self.calculate_intelligent_level(learning_efficiency, reasoning_score, adaptation_score, creativity_score, generalization_score)
            self.current_metrics = EvaluationMetrics(
                file_data_quality=file_data_quality, learning_speed=learning_speed,
                learning_efficiency=learning_efficiency, reasoning_score=reasoning_score,
                adaptation_score=adaptation_score, creativity_score=creativity_score,
                generalization_score=generalization_score, state_weight_parameter=self.state_weight_parameter,
                intelligent_level=intelligent_level, timestamp=time.time())
            self._add_to_history(self.current_metrics)
            self.state = EvaluationState.COMPLETED
            self.last_evaluation_time = time.time()
            return self.current_metrics
        except Exception as e:
            self.state = EvaluationState.ERROR
            self.logger.error("评价失败: %s", e)
            raise

    def _add_to_history(self, metrics: EvaluationMetrics):
        self.evaluation_history.append(metrics)
        if len(self.evaluation_history) > self.history_window:
            self.evaluation_history.pop(0)

    def update_state_weight_parameter(self, new_parameter: float) -> bool:
        if 0.1 <= new_parameter <= 10:
            old_parameter = self.state_weight_parameter
            self.state_weight_parameter = new_parameter
            self.logger.info("状态权重参数更新: %s -> %s", old_parameter, new_parameter)
            return True
        self.logger.warning("状态权重参数 %s 不在有效范围 [0.1, 10] 内", new_parameter)
        return False

    def update_dimension_weights(self, new_weights: Dict[str, float]) -> bool:
        required_keys = ['learning', 'reasoning', 'adaptation', 'creativity', 'generalization']
        for key in required_keys:
            if key not in new_weights:
                self.logger.warning("缺少维度权重键: %s", key)
                return False
        self.dimension_weights = new_weights
        self._validate_dimension_weights()
        return True

    def get_average_intelligent_level(self, window: Optional[int] = None) -> float:
        if window is None:
            window = self.history_window
        if not self.evaluation_history:
            return 0.0
        return sum(m.intelligent_level for m in self.evaluation_history[-window:]) / min(len(self.evaluation_history), window)

    def get_system_status(self) -> Dict[str, Any]:
        return {
            'state': self.state.value, 'state_weight_parameter': self.state_weight_parameter,
            'dimension_weights': self.dimension_weights, 'evaluation_count': len(self.evaluation_history),
            'last_evaluation_time': self.last_evaluation_time, 'current_metrics': {
                'file_data_quality': self.current_metrics.file_data_quality,
                'learning_efficiency': self.current_metrics.learning_efficiency,
                'reasoning_score': self.current_metrics.reasoning_score,
                'intelligent_level': self.current_metrics.intelligent_level},
            'average_intelligent_level': self.get_average_intelligent_level()}

    def should_re_evaluate(self) -> bool:
        if self.state == EvaluationState.ERROR or not self.evaluation_history:
            return True
        return time.time() - self.last_evaluation_time >= self.evaluation_interval

    def reset(self):
        self.state = EvaluationState.IDLE
        self.evaluation_history.clear()
        self.current_metrics = EvaluationMetrics()
        self.last_evaluation_time = 0


def create_enhanced_evaluation_system(config: Optional[Dict[str, Any]] = None) -> EnhancedAutonomousEvaluationSystem:
    return EnhancedAutonomousEvaluationSystem(config)
