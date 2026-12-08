# -*- coding: utf-8 -*-
"""
马尔可夫链 + 认知意识矩阵 + CPU分支预测：联合加速机制

数据类已拆分到 markov_types.py
"""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional, Callable
import logging
import time

from common.L4_1_models.cognitive.types.markov import (
    StateSignature,
    create_signature,
    export_integration_state
)

logger = logging.getLogger(__name__)


from common.L3_0_base import BaseModule
class CognitiveStateDiscretizer(BaseModule):
    """认知状态离散化器"""

    def __init__(self, num_states: int = 256, embedding_dim: int = 64):
        self.num_states = num_states
        self.embedding_dim = embedding_dim
        self.cluster_centers = np.random.randn(num_states, embedding_dim).astype(np.float32)
        norms = np.linalg.norm(self.cluster_centers, axis=1, keepdims=True)
        self.cluster_centers /= (norms + 1e-8)
        self.state_history: List[int] = []
        self.distances: List[float] = []

    def discretize(self, cognitive_state: np.ndarray,
                   energy_spectrum: Optional[np.ndarray] = None) -> int:
        features = cognitive_state[:self.embedding_dim].astype(np.float32)
        if features.shape[0] < self.embedding_dim:
            features = np.pad(features, (0, self.embedding_dim - features.shape[0]))
        if energy_spectrum is not None:
            energy_features = energy_spectrum[:self.embedding_dim].astype(np.float32)
            if energy_features.shape[0] < self.embedding_dim:
                energy_features = np.pad(energy_features, (0, self.embedding_dim - energy_features.shape[0]))
            features = features * 0.6 + energy_features * 0.4
        features /= (np.linalg.norm(features) + 1e-8)
        distances = np.linalg.norm(self.cluster_centers - features, axis=1)
        state = int(np.argmin(distances))
        self.state_history.append(state)
        self.distances.append(float(distances[state]))
        if len(self.state_history) > 10000:
            self.state_history = self.state_history[-5000:]
            self.distances = self.distances[-5000:]
        return state

    def get_state_confidence(self, state_id: int) -> float:
        if not self.distances:
            return 0.5
        recent = self.distances[-100:] if len(self.distances) >= 100 else self.distances
        avg_distance = np.mean(recent)
        confidence = 1.0 / (1.0 + avg_distance * 10.0)
        return float(np.clip(confidence, 0.0, 1.0))


class MarkovChainPredictor(BaseModule):
    """马尔可夫链预测器"""

    def __init__(self, num_states: int = 256):
        self.num_states = num_states
        self.trans_counts = np.zeros((num_states, num_states), dtype=np.int32)
        self.trans_probs = np.ones((num_states, num_states), dtype=np.float32) / num_states
        self.current_state = 0
        self.state_counts = np.zeros(num_states, dtype=np.int32)
        self.laplace_smoothing = 0.01

    def update(self, new_state: int):
        if 0 <= self.current_state < self.num_states and 0 <= new_state < self.num_states:
            self.trans_counts[self.current_state, new_state] += 1
        self.current_state = new_state
        self.state_counts[new_state] += 1
        self._recompute_probs()

    def _recompute_probs(self):
        for i in range(self.num_states):
            row_sum = np.sum(self.trans_counts[i]) + self.num_states * self.laplace_smoothing
            self.trans_probs[i] = (self.trans_counts[i] + self.laplace_smoothing) / row_sum

    def predict_next_state(self, top_k: int = 1) -> Tuple[Any, Any]:
        probs = self.trans_probs[self.current_state] if 0 <= self.current_state < self.num_states else np.ones(self.num_states) / self.num_states
        top_indices = np.argsort(probs)[-top_k:][::-1]
        if top_k == 1:
            return int(top_indices[0]), float(probs[top_indices[0]])
        return [int(i) for i in top_indices], [float(probs[i]) for i in top_indices]

    def get_statistics(self) -> Dict[str, Any]:
        total = np.sum(self.state_counts)
        if total == 0:
            return {'entropy': 0.0, 'most_likely_state': 0}
        probs = self.state_counts / total
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        return {
            'entropy': float(entropy),
            'most_likely_state': int(np.argmax(self.state_counts)),
            'state_diversity': int(np.sum(self.state_counts > 0))
        }


class CPUBranchPredictionInterface(BaseModule):
    """CPU分支预测接口"""

    def __init__(self):
        self.prediction_buffer: List[Tuple[int, int, float]] = []
        self.accuracy_history: List[float] = []
        self.likely_count = 0
        self.total_predictions = 0

    def record_prediction(self, predicted: int, actual: int, confidence: float):
        self.prediction_buffer.append((predicted, actual, confidence))
        if len(self.prediction_buffer) > 1000:
            self.prediction_buffer = self.prediction_buffer[-500:]
        self.total_predictions += 1
        is_correct = 1 if predicted == actual else 0
        self.accuracy_history.append(is_correct)
        if len(self.accuracy_history) > 100:
            self.accuracy_history = self.accuracy_history[-100:]
        if confidence > 0.8:
            self.likely_count += 1

    def optimize_code_layout(self, handlers: Dict[int, Callable],
                            predicted_state: int, confidence: float) -> Callable:
        handler = handlers.get(predicted_state)
        if handler is None and handlers:
            return list(handlers.values())[0]
        return handler

    def get_prediction_accuracy(self) -> float:
        if not self.accuracy_history:
            return 0.0
        return float(np.mean(self.accuracy_history))

    def get_likely_ratio(self) -> float:
        if self.total_predictions == 0:
            return 0.0
        return self.likely_count / self.total_predictions


class CognitiveMarkovIntegration(BaseModule):
    """认知马尔可夫集成器"""

    def __init__(self, num_states: int = 256, embedding_dim: int = 64):
        self.discretizer = CognitiveStateDiscretizer(num_states, embedding_dim)
        self.markov = MarkovChainPredictor(num_states)
        self.branch_predictor = CPUBranchPredictionInterface()
        self.matrix_dim = embedding_dim
        self.cognitive_matrix = np.zeros((num_states, embedding_dim), dtype=np.float32)
        self.prior_strength = 0.05
        self.feedback_weight = 0.1
        self.update_count = 0
        self.prediction_count = 0
        logger.info(f"认知马尔可夫集成器初始化完成: {num_states}个状态, {embedding_dim}维")

    def update(self, sensory_input: np.ndarray,
              energy_spectrum: Optional[np.ndarray] = None,
              return_signature: bool = False) -> Any:
        self.update_count += 1
        current_state = self.discretizer.discretize(sensory_input, energy_spectrum)
        predicted_next_state, confidence = self.markov.predict_next_state()
        self._apply_prior(predicted_next_state, confidence)
        self._matrix_update(sensory_input, energy_spectrum, current_state)
        new_state = self.discretizer.discretize(sensory_input, energy_spectrum)
        self.markov.update(new_state)
        self.branch_predictor.record_prediction(predicted_next_state, new_state, confidence)
        if return_signature:
            return create_signature(sensory_input, energy_spectrum, new_state, confidence, time.time())

    def _apply_prior(self, predicted_state: int, confidence: float):
        strength = self.prior_strength * confidence
        if 0 <= predicted_state < len(self.cognitive_matrix):
            self.cognitive_matrix[predicted_state] += strength

    def _matrix_update(self, sensory_input: np.ndarray,
                      energy_spectrum: Optional[np.ndarray],
                      current_state: int):
        if energy_spectrum is not None:
            features = sensory_input * 0.6 + np.concatenate([
                energy_spectrum, np.zeros(max(0, self.matrix_dim - len(energy_spectrum)))
            ]) * 0.4
        else:
            features = sensory_input
        features = features[:self.matrix_dim]
        learning_rate = 0.1 / (1 + self.update_count * 0.001)
        self.cognitive_matrix[current_state] = (
            (1 - learning_rate) * self.cognitive_matrix[current_state] +
            learning_rate * features
        )

    def predict_next_state(self, top_k: int = 1) -> Tuple[Any, Any]:
        self.prediction_count += 1
        return self.markov.predict_next_state(top_k)

    def execute_with_prediction(self, handlers: Dict[int, Callable],
                               context: Any = None) -> Any:
        predicted_state, confidence = self.predict_next_state()
        handler = self.branch_predictor.optimize_code_layout(handlers, predicted_state, confidence)
        return handler(context) if context is not None else handler()

    def get_state_signature(self, attention_vector: np.ndarray,
                          energy_spectrum: Optional[np.ndarray] = None) -> StateSignature:
        state_id = self.discretizer.discretize(attention_vector, energy_spectrum)
        confidence = self.discretizer.get_state_confidence(state_id)
        return create_signature(attention_vector, energy_spectrum, state_id, confidence, time.time())

    def get_statistics(self) -> Dict[str, Any]:
        return {
            'update_count': self.update_count,
            'prediction_count': self.prediction_count,
            'branch_prediction_accuracy': self.branch_predictor.get_prediction_accuracy(),
            'likely_ratio': self.branch_predictor.get_likely_ratio(),
            'markov_stats': self.markov.get_statistics(),
            'unique_states': len(set(self.discretizer.state_history)),
            'total_states': self.discretizer.num_states
        }

    def export_model(self) -> Dict[str, Any]:
        return export_integration_state(
            self.discretizer, self.markov, self.cognitive_matrix,
            self.prior_strength, self.feedback_weight
        )

    def import_model(self, model_dict: Dict[str, Any]):
        self.discretizer.num_states = model_dict['num_states']
        self.discretizer.embedding_dim = model_dict['embedding_dim']
        self.discretizer.cluster_centers = model_dict['cluster_centers']
        self.markov.trans_counts = model_dict['trans_counts']
        self.cognitive_matrix = model_dict['cognitive_matrix']
        self.prior_strength = model_dict.get('prior_strength', 0.05)
        self.feedback_weight = model_dict.get('feedback_weight', 0.1)
        logger.info("模型导入完成")


def create_cognitive_markov_integrator(num_states: int = 256,
                                       embedding_dim: int = 64) -> CognitiveMarkovIntegration:
    return CognitiveMarkovIntegration(num_states, embedding_dim)
