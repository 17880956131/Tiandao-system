#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
认知分支预测器 - 结合现代CPU分支预测机制与马尔可夫链、认知矩阵

核心思想：
- 借鉴CPU分支预测器的设计：Branch History Buffer (BHB), Branch Target Buffer (BTB)
- 使用马尔可夫链作为预测引擎
- 与认知矩阵集成，实现认知层面的"分支预测"
"""

import time
from typing import Dict, Any, List, Tuple, Optional
from collections import deque, defaultdict
import logging

from common.L1_0_definitions.types.cognitive.branch_types import BranchOutcome, PredictionConfidence
from common.L3_0_base import BaseModule


class BranchHistoryBuffer:
    """分支历史缓冲区 (BHB)"""

    def __init__(self, history_length: int = 8):
        """
        初始化分支历史缓冲区

        Args:
            history_length: 历史记录长度
        """
        self.history_length = history_length
        self.history = deque(maxlen=history_length)
        self.pattern_stats = defaultdict(lambda: defaultdict(int))

    def update(self, outcome: BranchOutcome):
        """
        更新历史记录

        Args:
            outcome: 分支结果
        """
        if self.history:
            current_pattern = tuple(self.history)
            self.pattern_stats[current_pattern][outcome] += 1

        self.history.append(outcome)

    def get_history_pattern(self) -> Tuple[BranchOutcome, ...]:
        """
        获取当前历史模式

        Returns:
            历史模式元组
        """
        return tuple(self.history)

    def predict_from_pattern(self, pattern: Tuple[BranchOutcome, ...]) -> Tuple[BranchOutcome, float]:
        """
        根据历史模式预测

        Args:
            pattern: 历史模式

        Returns:
            (预测结果, 置信度)
        """
        if pattern not in self.pattern_stats:
            return BranchOutcome.UNCERTAIN, 0.0

        stats = self.pattern_stats[pattern]
        total = sum(stats.values())
        if total == 0:
            return BranchOutcome.UNCERTAIN, 0.0

        taken_count = stats.get(BranchOutcome.TAKEN, 0)
        not_taken_count = stats.get(BranchOutcome.NOT_TAKEN, 0)

        if taken_count > not_taken_count:
            confidence = taken_count / total
            return BranchOutcome.TAKEN, confidence
        elif not_taken_count > taken_count:
            confidence = not_taken_count / total
            return BranchOutcome.NOT_TAKEN, confidence
        else:
            return BranchOutcome.UNCERTAIN, 0.5


class BranchTargetBufferBranchPredictor:
    """分支目标缓冲区 (BTB)"""

    def __init__(self, size: int = 128):
        """
        初始化分支目标缓冲区

        Args:
            size: 缓冲区大小
        """
        self.size = size
        self.buffer = {}
        self.access_order = deque(maxlen=size)

    def update(self, branch_point: str, target: Any, confidence: float):
        """
        更新目标缓冲区

        Args:
            branch_point: 分支点标识
            target: 目标状态
            confidence: 置信度
        """
        if branch_point in self.buffer:
            self.access_order.remove(branch_point)
        elif len(self.buffer) >= self.size:
            oldest = self.access_order.popleft()
            del self.buffer[oldest]

        self.buffer[branch_point] = {'target': target, 'confidence': confidence, 'timestamp': time.time()}
        self.access_order.append(branch_point)

    def lookup(self, branch_point: str) -> Optional[Dict[str, Any]]:
        """
        查找分支目标

        Args:
            branch_point: 分支点标识

        Returns:
            目标信息或None
        """
        if branch_point in self.buffer:
            entry = self.buffer[branch_point]
            self.access_order.remove(branch_point)
            self.access_order.append(branch_point)
            return entry
        return None

    def get_all_targets(self) -> Dict[str, Dict[str, Any]]:
        """
        获取所有目标

        Returns:
            所有目标信息
        """
        return dict(self.buffer)


class CognitiveBranchPredictor(BaseModule):
    """认知分支预测器"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化认知分支预测器

        Args:
            config: 配置参数
        """
        super().__init__(name='CognitiveBranchPredictor')
        self.config = config or {}
        self.history_length = self.config.get('history_length', 8)
        self.btb_size = self.config.get('btb_size', 128)
        self.confidence_threshold = self.config.get('confidence_threshold', 0.6)

        self.bhb = BranchHistoryBuffer(self.history_length)
        self.btb = BranchTargetBufferBranchPredictor(self.btb_size)

        self.markov_chain = None
        self.cognitive_matrix = None

        self.prediction_stats = {
            'total_predictions': 0,
            'correct_predictions': 0,
            'incorrect_predictions': 0,
            'uncertain_predictions': 0
        }

        self.branch_points = {}

    def set_markov_chain(self, markov_chain):
        """
        设置马尔可夫链

        Args:
            markov_chain: 马尔可夫链实例
        """
        self.markov_chain = markov_chain
        self.logger.info("马尔可夫链已设置")

    def set_cognitive_matrix(self, cognitive_matrix):
        """
        设置认知矩阵

        Args:
            cognitive_matrix: 认知矩阵实例
        """
        self.cognitive_matrix = cognitive_matrix
        self.logger.info("认知矩阵已设置")

    def register_branch_point(self, branch_point_id: str, description: str = None):
        """
        注册分支点

        Args:
            branch_point_id: 分支点标识
            description: 分支点描述
        """
        self.branch_points[branch_point_id] = {
            'description': description,
            'registered_at': time.time(),
            'invocation_count': 0
        }
        self.logger.info(f"注册分支点: {branch_point_id}")

    def predict(
        self,
        branch_point_id: str,
        current_state: Any,
        cognitive_context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        执行分支预测

        Args:
            branch_point_id: 分支点标识
            current_state: 当前状态
            cognitive_context: 认知上下文

        Returns:
            预测结果
        """
        if branch_point_id not in self.branch_points:
            self.register_branch_point(branch_point_id)

        self.branch_points[branch_point_id]['invocation_count'] += 1
        self.prediction_stats['total_predictions'] += 1

        btb_entry = self.btb.lookup(branch_point_id)

        pattern = self.bhb.get_history_pattern()
        bhb_prediction, bhb_confidence = self.bhb.predict_from_pattern(pattern)

        markov_prediction = None
        markov_confidence = 0.0
        if self.markov_chain:
            try:
                if hasattr(self.markov_chain, 'predict_with_model'):
                    past_states = self._extract_past_states(pattern)
                    if past_states:
                        markov_prediction, markov_confidence = self.markov_chain.predict_with_model(
                            'cognitive_state', tuple(past_states)
                        )
            except Exception as e:
                self.logger.warning(f"马尔可夫链预测失败: {e}")

        cognitive_prediction = None
        cognitive_confidence = 0.0
        if self.cognitive_matrix and cognitive_context:
            try:
                cognitive_result = self._query_cognitive_matrix(cognitive_context)
                if cognitive_result:
                    cognitive_prediction = cognitive_result.get('predicted_state')
                    cognitive_confidence = cognitive_result.get('confidence', 0.0)
            except Exception as e:
                self.logger.warning(f"认知矩阵预测失败: {e}")

        final_prediction, final_confidence = self._fuse_predictions(
            btb_entry, bhb_prediction, bhb_confidence,
            markov_prediction, markov_confidence,
            cognitive_prediction, cognitive_confidence
        )

        result = {
            'branch_point_id': branch_point_id,
            'predicted_outcome': final_prediction,
            'confidence': final_confidence,
            'components': {
                'btb': btb_entry,
                'bhb': {'prediction': bhb_prediction, 'confidence': bhb_confidence},
                'markov': {'prediction': markov_prediction, 'confidence': markov_confidence},
                'cognitive': {'prediction': cognitive_prediction, 'confidence': cognitive_confidence}
            },
            'timestamp': time.time()
        }

        return result

    def update(
        self,
        branch_point_id: str,
        actual_outcome: BranchOutcome,
        actual_target: Any,
        prediction_result: Dict[str, Any]
    ):
        """
        更新预测器

        Args:
            branch_point_id: 分支点标识
            actual_outcome: 实际结果
            actual_target: 实际目标
            prediction_result: 之前的预测结果
        """
        self.bhb.update(actual_outcome)

        predicted_outcome = prediction_result.get('predicted_outcome')
        if predicted_outcome == actual_outcome:
            self.prediction_stats['correct_predictions'] += 1
            confidence = min(1.0, prediction_result.get('confidence', 0.5) + 0.1)
        elif predicted_outcome == BranchOutcome.UNCERTAIN:
            self.prediction_stats['uncertain_predictions'] += 1
            confidence = 0.5
        else:
            self.prediction_stats['incorrect_predictions'] += 1
            confidence = max(0.0, prediction_result.get('confidence', 0.5) - 0.1)

        self.btb.update(branch_point_id, actual_target, confidence)

        if self.markov_chain and hasattr(self.markov_chain, 'update_from_cognitive_state'):
            try:
                state_sequence = [str(actual_outcome)]
                self.markov_chain.update_from_cognitive_state('cognitive_state', state_sequence)
            except Exception as e:
                self.logger.warning(f"马尔可夫链更新失败: {e}")

    def _extract_past_states(self, pattern: Tuple[BranchOutcome, ...]) -> List[str]:
        """
        从模式中提取过去状态

        Args:
            pattern: 历史模式

        Returns:
            状态列表
        """
        return [outcome.value for outcome in pattern]

    def _query_cognitive_matrix(self, cognitive_context: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        查询认知矩阵

        Args:
            cognitive_context: 认知上下文

        Returns:
            认知预测结果
        """
        try:
            if hasattr(self.cognitive_matrix, 'process'):
                result = self.cognitive_matrix.process(cognitive_context)
                if result and 'result' in result:
                    return {
                        'predicted_state': result['result'].get('recognition'),
                        'confidence': result.get('uncertainty', 0.0)
                    }
        except Exception as e:
            self.logger.warning(f"认知矩阵查询失败: {e}")
        return None

    def _fuse_predictions(
        self,
        btb_entry: Optional[Dict],
        bhb_prediction: BranchOutcome,
        bhb_confidence: float,
        markov_prediction: Optional[Any],
        markov_confidence: float,
        cognitive_prediction: Optional[Any],
        cognitive_confidence: float
    ) -> Tuple[BranchOutcome, float]:
        """
        融合多个预测结果

        Args:
            btb_entry: BTB条目
            bhb_prediction: BHB预测
            bhb_confidence: BHB置信度
            markov_prediction: 马尔可夫预测
            markov_confidence: 马尔可夫置信度
            cognitive_prediction: 认知预测
            cognitive_confidence: 认知置信度

        Returns:
            (最终预测, 最终置信度)
        """
        scores = {
            BranchOutcome.TAKEN: 0.0,
            BranchOutcome.NOT_TAKEN: 0.0
        }

        total_weight = 0.0

        if bhb_prediction != BranchOutcome.UNCERTAIN:
            weight = bhb_confidence * 0.3
            scores[bhb_prediction] += weight
            total_weight += weight

        if btb_entry:
            btb_confidence = btb_entry.get('confidence', 0.5)
            weight = btb_confidence * 0.25
            scores[BranchOutcome.TAKEN] += weight * 0.5
            scores[BranchOutcome.NOT_TAKEN] += weight * 0.5
            total_weight += weight

        if markov_prediction is not None:
            weight = markov_confidence * 0.25
            if markov_prediction:
                scores[BranchOutcome.TAKEN] += weight
            else:
                scores[BranchOutcome.NOT_TAKEN] += weight
            total_weight += weight

        if cognitive_prediction is not None:
            weight = cognitive_confidence * 0.2
            if cognitive_prediction:
                scores[BranchOutcome.TAKEN] += weight
            else:
                scores[BranchOutcome.NOT_TAKEN] += weight
            total_weight += weight

        if total_weight == 0:
            return BranchOutcome.UNCERTAIN, 0.5

        taken_score = scores[BranchOutcome.TAKEN]
        not_taken_score = scores[BranchOutcome.NOT_TAKEN]

        if taken_score > not_taken_score:
            confidence = taken_score / total_weight
            return BranchOutcome.TAKEN, confidence
        elif not_taken_score > taken_score:
            confidence = not_taken_score / total_weight
            return BranchOutcome.NOT_TAKEN, confidence
        else:
            return BranchOutcome.UNCERTAIN, 0.5

    def get_stats(self) -> Dict[str, Any]:
        """
        获取统计信息
        
        Returns:
            统计信息字典
        """
        total = self.prediction_stats['total_predictions']
        accuracy = (self.prediction_stats['correct_predictions'] / total) if total > 0 else 0.0
        
        return {
            'predictions': self.prediction_stats,
            'accuracy': accuracy,
            'branch_points': len(self.branch_points),
            'btb_size': len(self.btb.get_all_targets()),
            'bhb_patterns': len(self.bhb.pattern_stats)
        }

    def reset(self):
        """重置预测器"""
        self.bhb = BranchHistoryBuffer(self.history_length)
        self.btb = BranchTargetBufferBranchPredictor(self.btb_size)
        self.prediction_stats = {
            'total_predictions': 0,
            'correct_predictions': 0,
            'incorrect_predictions': 0,
            'uncertain_predictions': 0
        }
        self.logger.info("预测器已重置")


def create_cognitive_branch_predictor(config: Optional[Dict[str, Any]] = None) -> CognitiveBranchPredictor:
    """
    创建认知分支预测器实例

    Args:
        config: 配置参数

    Returns:
        认知分支预测器实例
    """
    predictor = CognitiveBranchPredictor(config)
    return predictor

