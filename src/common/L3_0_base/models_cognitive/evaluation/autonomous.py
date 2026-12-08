#!/usr/bin/env python3
"""
自主评价系统
基于智能程度公式构建: 智能程度 = 学习效率 / 状态权重参数
学习效率 = 文件数据质量 / 学习速度
"""

import logging
import time
from typing import Dict, Any, Optional, List

from common.L3_0_base import BaseModule

from ._types import EvaluationState, EvaluationMetrics


class AutonomousEvaluationSystem(BaseModule):
    """自主评价系统

    基于智能程度公式:
    智能程度 = 学习效率 / 状态权重参数
    学习效率 = 文件数据质量 / 学习速度
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """初始化自主评价系统

        Args:
          config: 配置字典,包含以下参数:
            - state_weight_parameter: 状态权重参数 (默认: 1.0, 范围: 0.1-10)
            - quality_threshold: 数据质量阈值 (默认: 60.0)
            - speed_threshold: 学习速度阈值 (默认: 1.0)
            - evaluation_interval: 评价间隔(秒) (默认: 60)
            - history_window: 历史窗口大小 (默认: 100)
        """
        super().__init__(name='AutonomousEvaluationSystem')

        if config is None:
            config = {}

        self.state_weight_parameter = config.get('state_weight_parameter', 1.0)
        self.quality_threshold = config.get('quality_threshold', 60.0)
        self.speed_threshold = config.get('speed_threshold', 1.0)
        self.evaluation_interval = config.get('evaluation_interval', 60)
        self.history_window = config.get('history_window', 100)

        self._validate_state_weight_parameter()

        self.state = EvaluationState.IDLE
        self.evaluation_history: List[EvaluationMetrics] = []
        self.current_metrics = EvaluationMetrics()
        self.last_evaluation_time = 0

        self.logger.info("自主评价系统初始化完成,状态权重参数: %s", self.state_weight_parameter)

    def _validate_state_weight_parameter(self):
        """验证状态权重参数"""
        if not (0.1 <= self.state_weight_parameter <= 10):
            self.logger.warning("状态权重参数 %s 不在有效范围 [0.1, 10] 内,将被设置为 1.0", self.state_weight_parameter)
            self.state_weight_parameter = 1.0

    def calculate_learning_efficiency(self, file_data_quality: float, learning_speed: float) -> float:
        """计算学习效率

        学习效率 = 文件数据质量 / 学习速度

        Args:
          file_data_quality: 文件数据质量 (范围: 0-100)
          learning_speed: 学习速度 (files/min)

        Returns:
          学习效率值

        Raises:
          ValueError: 当学习速度为0或负数时
        """
        if learning_speed <= 0:
            raise ValueError("学习速度必须大于0")

        quality = max(0.0, min(100.0, file_data_quality))

        efficiency = quality / learning_speed

        self.logger.debug("学习效率计算: %s / %s = %s", quality, learning_speed, efficiency)

        return efficiency

    def calculate_intelligent_level(self, learning_efficiency: float, state_weight_parameter: float = None) -> float:
        """计算智能程度

        智能程度 = 学习效率 / 状态权重参数

        Args:
          learning_efficiency: 学习效率
          state_weight_parameter: 状态权重参数 (可选,默认使用系统配置值)

        Returns:
          智能程度值
        """
        if state_weight_parameter is None:
            state_weight_parameter = self.state_weight_parameter

        if state_weight_parameter <= 0:
            self.logger.warning("状态权重参数 %s 无效,使用最小值 0.1", state_weight_parameter)
            state_weight_parameter = 0.1

        intelligent_level = learning_efficiency / state_weight_parameter

        self.logger.debug("智能程度计算: %s / %s = %s", learning_efficiency, state_weight_parameter, intelligent_level)

        return intelligent_level

    def evaluate(self, file_data_quality: float, learning_speed: float) -> EvaluationMetrics:
        """执行一次完整评价

        Args:
          file_data_quality: 文件数据质量 (范围: 0-100)
          learning_speed: 学习速度 (files/min)

        Returns:
          评价指标结果
        """
        self.state = EvaluationState.EVALUATING
        self.logger.info("开始评价: 数据质量=%s, 学习速度=%s", file_data_quality, learning_speed)

        try:
            learning_efficiency = self.calculate_learning_efficiency(
                file_data_quality, learning_speed)
            intelligent_level = self.calculate_intelligent_level(
                learning_efficiency)

            self.current_metrics = EvaluationMetrics(
                file_data_quality=file_data_quality,
                learning_speed=learning_speed,
                learning_efficiency=learning_efficiency,
                state_weight_parameter=self.state_weight_parameter,
                intelligent_level=intelligent_level,
                timestamp=time.time()
            )

            self._add_to_history(self.current_metrics)

            self.state = EvaluationState.COMPLETED
            self.last_evaluation_time = time.time()

            self.logger.info("评价完成: 智能程度=%s", intelligent_level)

            return self.current_metrics

        except Exception as e:
            self.state = EvaluationState.ERROR
            self.logger.error("评价失败: %s", e)
            raise

    def _add_to_history(self, metrics: EvaluationMetrics):
        """添加评价结果到历史记录"""
        self.evaluation_history.append(metrics)

        if len(self.evaluation_history) > self.history_window:
            self.evaluation_history.pop(0)

    def update_state_weight_parameter(self, new_parameter: float) -> bool:
        """更新状态权重参数

        Args:
          new_parameter: 新的状态权重参数 (范围: 0.1-10)

        Returns:
          是否更新成功
        """
        if 0.1 <= new_parameter <= 10:
            old_parameter = self.state_weight_parameter
            self.state_weight_parameter = new_parameter
            self.logger.info("状态权重参数更新: %s -> %s", old_parameter, new_parameter)
            return True
        else:
            self.logger.warning("状态权重参数 %s 不在有效范围 [0.1, 10] 内", new_parameter)
            return False

    def get_average_intelligent_level(self, window: Optional[int] = None) -> float:
        """获取平均智能程度

        Args:
          window: 历史窗口大小 (可选,默认使用配置值)

        Returns:
          平均智能程度
        """
        if window is None:
            window = self.history_window

        if not self.evaluation_history:
            return 0.0

        recent_metrics = self.evaluation_history[-window:]
        total = sum(m.intelligent_level for m in recent_metrics)
        average = total / len(recent_metrics)

        return average

    def get_system_status(self) -> Dict[str, Any]:
        """获取系统状态

        Returns:
          系统状态字典
        """
        status = {
            'state': self.state.value,
            'state_weight_parameter': self.state_weight_parameter,
            'evaluation_count': len(self.evaluation_history),
            'last_evaluation_time': self.last_evaluation_time,
            'current_metrics': {
                'file_data_quality': self.current_metrics.file_data_quality,
                'learning_speed': self.current_metrics.learning_speed,
                'learning_efficiency': self.current_metrics.learning_efficiency,
                'intelligent_level': self.current_metrics.intelligent_level
            },
            'average_intelligent_level': self.get_average_intelligent_level(),
            'quality_threshold': self.quality_threshold,
            'speed_threshold': self.speed_threshold
        }

        return status

    def should_re_evaluate(self) -> bool:
        """判断是否需要重新评价

        Returns:
          是否需要重新评价
        """
        if self.state == EvaluationState.ERROR:
            return True

        if not self.evaluation_history:
            return True

        current_time = time.time()
        time_since_last = current_time - self.last_evaluation_time

        return time_since_last >= self.evaluation_interval

    def reset(self):
        """重置评价系统"""
        self.state = EvaluationState.IDLE
        self.evaluation_history.clear()
        self.current_metrics = EvaluationMetrics()
        self.last_evaluation_time = 0
        self.logger.info("自主评价系统已重置")


def create_autonomous_evaluation_system(config: Optional[Dict[str, Any]] = None) -> AutonomousEvaluationSystem:
    """创建自主评价系统的便捷函数

    Args:
      config: 配置字典

    Returns:
      自主评价系统实例
    """
    return AutonomousEvaluationSystem(config)
