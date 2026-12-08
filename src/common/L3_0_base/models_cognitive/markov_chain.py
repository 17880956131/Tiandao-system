#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""马尔可夫链模型"""

import numpy as np
from typing import Dict, List, Tuple, Any
import logging
from collections import defaultdict

from common.L3_0_base import BaseModule


class MarkovChainModel(BaseModule):
    """马尔可夫链核心模型类"""
    def __init__(self, order: int = 1, smoothing: float = 0.1):
        super().__init__(name='MarkovChainModel')
        self.order = order
        self.smoothing = smoothing
        self.state_to_index, self.index_to_state = {}, {}
        self.transition_matrix = None
        self.state_counts = defaultdict(int)
        self.transition_counts = defaultdict(lambda: defaultdict(int))

    def fit(self, sequences: List[List[str]]):
        all_states = set(s for seq in sequences for s in seq)
        self.state_to_index = {s: i for i, s in enumerate(all_states)}
        self.index_to_state = {i: s for s, i in self.state_to_index.items()}
        self.state_counts = defaultdict(int)
        self.transition_counts = defaultdict(lambda: defaultdict(int))
        for sequence in sequences:
            for i in range(len(sequence)):
                self.state_counts[sequence[i]] += 1
                if i >= self.order:
                    past_states = tuple(sequence[i - self.order:i])
                    self.transition_counts[past_states][sequence[i]] += 1
        self._build_transition_matrix()

    def _build_transition_matrix(self):
        num_states = len(self.state_to_index)
        past_state_combinations = list(self.transition_counts.keys())
        num_past_states = len(past_state_combinations)
        self.transition_matrix = np.zeros((num_past_states, num_states))
        self.past_state_to_index = {s: i for i, s in enumerate(past_state_combinations)}
        for past_state, transitions in self.transition_counts.items():
            past_idx = self.past_state_to_index[past_state]
            total = sum(transitions.values())
            for next_state, count in transitions.items():
                next_idx = self.state_to_index[next_state]
                self.transition_matrix[past_idx, next_idx] = (count + self.smoothing) / (total + self.smoothing * num_states)

    def predict_next_state(self, past_states: Tuple[str, ...]) -> Tuple[str, float]:
        if len(past_states) != self.order:
            raise ValueError(f"需要{self.order}个过去状态")
        if not hasattr(self, 'past_state_to_index') or self.past_state_to_index is None:
            most_common = max(self.state_counts, key=self.state_counts.get) if self.state_counts else 'unknown'
            return most_common, 1.0
        if past_states not in self.past_state_to_index:
            most_common = max(self.state_counts, key=self.state_counts.get) if self.state_counts else 'unknown'
            return most_common, 1.0 / len(self.state_to_index) if self.state_to_index else 1.0
        past_idx = self.past_state_to_index[past_states]
        probabilities = self.transition_matrix[past_idx]
        max_idx = np.argmax(probabilities)
        return self.index_to_state[max_idx], float(probabilities[max_idx])

    def predict_sequence(self, initial_states: Tuple[str, ...], length: int) -> List[str]:
        if len(initial_states) != self.order:
            raise ValueError(f"需要{self.order}个初始状态")
        sequence, current_states = list(initial_states), initial_states
        for _ in range(length):
            next_state, _ = self.predict_next_state(current_states)
            sequence.append(next_state)
            current_states = tuple(sequence[-self.order:])
        return sequence

    def get_transition_probability(self, past_states: Tuple[str, ...], next_state: str) -> float:
        if len(past_states) != self.order:
            raise ValueError(f"需要{self.order}个过去状态")
        if past_states not in self.past_state_to_index or next_state not in self.state_to_index:
            return self.smoothing / (sum(self.state_counts.values()) + self.smoothing * len(self.state_to_index))
        return self.transition_matrix[self.past_state_to_index[past_states]][self.state_to_index[next_state]]

    def update(self, sequence: List[str]):
        for i in range(len(sequence)):
            self.state_counts[sequence[i]] += 1
            if i >= self.order:
                self.transition_counts[tuple(sequence[i - self.order:i])][sequence[i]] += 1
        all_states = set(self.state_to_index.keys()) | set(sequence)
        if len(all_states) > len(self.state_to_index):
            self.state_to_index = {s: i for i, s in enumerate(all_states)}
            self.index_to_state = {i: s for s, i in self.state_to_index.items()}
        self._build_transition_matrix()

    def get_state_count(self, state: str) -> int:
        return self.state_counts.get(state, 0)

    def get_states(self) -> List[str]:
        return list(self.state_to_index.keys())

    def save(self, file_path: str):
        import pickle
        with open(file_path, 'wb') as f:
            pickle.dump({'order': self.order, 'smoothing': self.smoothing, 'state_to_index': self.state_to_index,
                       'index_to_state': self.index_to_state, 'state_counts': dict(self.state_counts),
                       'transition_counts': {k: dict(v) for k, v in self.transition_counts.items()},
                       'transition_matrix': self.transition_matrix, 'past_state_to_index': self.past_state_to_index}, f)

    @classmethod
    def load(cls, file_path: str) -> 'MarkovChainModel':
        import pickle
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        model = cls(order=data['order'], smoothing=data['smoothing'])
        model.state_to_index = data['state_to_index']
        model.index_to_state = data['index_to_state']
        model.state_counts = defaultdict(int, data['state_counts'])
        model.transition_counts = defaultdict(lambda: defaultdict(int))
        for k, v in data['transition_counts'].items():
            model.transition_counts[k] = defaultdict(int, v)
        model.transition_matrix = data['transition_matrix']
        model.past_state_to_index = data['past_state_to_index']
        return model


class MarkovChainManager(BaseModule):
    """马尔可夫链管理器"""
    def __init__(self):
        super().__init__(name='MarkovChainManager')
        self.models = {}

    def add_model(self, name: str, order: int = 1, smoothing: float = 0.1):
        self.models[name] = MarkovChainModel(order=order, smoothing=smoothing)

    def fit_model(self, name: str, sequences: List[List[str]]):
        if name not in self.models:
            raise ValueError(f"模型 {name} 不存在")
        self.models[name].fit(sequences)

    def predict_with_model(self, name: str, past_states: Tuple[str, ...]) -> Tuple[str, float]:
        if name not in self.models:
            raise ValueError(f"模型 {name} 不存在")
        return self.models[name].predict_next_state(past_states)

    def predict_sequence_with_model(self, name: str, initial_states: Tuple[str, ...], length: int) -> List[str]:
        if name not in self.models:
            raise ValueError(f"模型 {name} 不存在")
        return self.models[name].predict_sequence(initial_states, length)

    def update_model(self, name: str, sequence: List[str]):
        if name not in self.models:
            raise ValueError(f"模型 {name} 不存在")
        self.models[name].update(sequence)

    def get_model(self, name: str) -> MarkovChainModel:
        if name not in self.models:
            raise ValueError(f"模型 {name} 不存在")
        return self.models[name]

    def get_all_models(self) -> List[str]:
        return list(self.models.keys())

    def remove_model(self, name: str):
        if name in self.models:
            del self.models[name]

    def save(self, directory: str):
        import os
        os.makedirs(directory, exist_ok=True)
        for name, model in self.models.items():
            model.save(os.path.join(directory, f"{name}.pkl"))

    @classmethod
    def load(cls, directory: str) -> 'MarkovChainManager':
        import os
        manager = cls()
        if os.path.exists(directory):
            for filename in os.listdir(directory):
                if filename.endswith('.pkl'):
                    name = filename[:-4]
                    manager.models[name] = MarkovChainModel.load(os.path.join(directory, filename))
        return manager


class MarkovChainIntegration(BaseModule):
    """马尔可夫链与认知系统的集成接口"""
    def __init__(self):
        super().__init__(name='MarkovChainIntegration')
        self.manager = MarkovChainManager()

    def initialize_models(self):
        self.manager.add_model('behavior', order=2, smoothing=0.1)
        self.manager.add_model('cognitive_state', order=1, smoothing=0.1)
        self.manager.add_model('environment', order=1, smoothing=0.1)

    def train_from_cognitive_data(self, model_name: str, cognitive_data: List[Dict[str, Any]]):
        sequences = [d['state_sequence'] for d in cognitive_data if 'state_sequence' in d]
        if sequences:
            self.manager.fit_model(model_name, sequences)

    def predict_behavior(self, past_behavior: Tuple[str, ...]) -> Tuple[str, float]:
        return self.manager.predict_with_model('behavior', past_behavior)

    def predict_cognitive_state(self, past_states: Tuple[str, ...]) -> Tuple[str, float]:
        return self.manager.predict_with_model('cognitive_state', past_states)

    def predict_environment(self, past_states: Tuple[str, ...]) -> Tuple[str, float]:
        return self.manager.predict_with_model('environment', past_states)

    def update_from_cognitive_state(self, model_name: str, state_sequence: List[str]):
        self.manager.update_model(model_name, state_sequence)

    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        model = self.manager.get_model(model_name)
        return {'name': model_name, 'order': model.order, 'state_count': len(model.get_states()), 'states': model.get_states()}

    def get_all_models_info(self) -> List[Dict[str, Any]]:
        return [self.get_model_info(name) for name in self.manager.get_all_models()]

    def save_models(self, directory: str):
        self.manager.save(directory)

    def load_models(self, directory: str):
        self.manager = MarkovChainManager.load(directory)


def create_markov_chain_integration() -> MarkovChainIntegration:
    integration = MarkovChainIntegration()
    integration.initialize_models()
    return integration
