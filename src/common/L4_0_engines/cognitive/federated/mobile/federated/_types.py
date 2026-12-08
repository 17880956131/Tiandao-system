# -*- coding: utf-8 -*-
from __future__ import annotations
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np
_logger = logging.getLogger(__name__)

_l = logging.getLogger(__name__)


@dataclass
class MobileCognitiveSystem:
    user_id: str
    local_storage_path: str
    local_weights: Dict = field(default_factory=dict)
    local_knowledge: Dict = field(default_factory=dict)
    local_experience: List = field(default_factory=list)
    pending_gradients: List = field(default_factory=list)
    epsilon: float = 0.1

    def __post_init__(self):
        self._load_local_data()

    def _load_local_data(self):
        path = Path(self.local_storage_path)
        path.mkdir(parents=True, exist_ok=True)

        weights_file = path / "weights.npy"
        if weights_file.exists():
            try:
                self.local_weights = np.load(weights_file, allow_pickle=True).item()
            except Exception as e:
                _l.debug("MFL-1: %s", e)

        knowledge_file = path / "knowledge.json"
        if knowledge_file.exists():
            try:
                with open(knowledge_file, 'r', encoding='utf-8') as f:
                    self.local_knowledge = json.load(f)
            except Exception as e:
                _l.debug("MFL-2: %s", e)

    def _save_local_data(self):
        path = Path(self.local_storage_path)

        try:
            np.save(path / "weights.npy", self.local_weights)
        except Exception as e:
            _logger.error("_save_local_data 执行失败: %s", e)

        try:
            with open(path / "knowledge.json", 'w', encoding='utf-8') as f:
                json.dump(self.local_knowledge, f, indent=2, ensure_ascii=False)
        except Exception as e:
            _l.debug("MFL-4: %s", e)

    def process(self, input_data: Dict) -> Dict:
        result = self._local_inference(input_data)
        gradient = self._local_learning(input_data, result)

        self.pending_gradients.append(gradient)

        if len(self.pending_gradients) > 100:
            self.pending_gradients.pop(0)

        self._update_local_knowledge(input_data, result)

        if len(self.pending_gradients) % 10 == 0:
            self._save_local_data()

        return result

    def _local_inference(self, input_data: Dict) -> Dict:
        obs = input_data.get('observation')
        if obs is not None and isinstance(obs, np.ndarray):
            encoded = obs.flatten()[:256]
            cognitive = self.local_weights.get('cognitive_matrix', np.random.randn(256, 256) * 0.1)
            result_vec = cognitive @ encoded
            action = int(np.argmax(result_vec[:10]))
            confidence = float(np.random.uniform(0.7, 0.95))
        else:
            action = 0
            confidence = 0.5

        return {'action': action, 'confidence': confidence, 'result': 'processed'}

    def _local_learning(self, input_data: Dict, result: Dict) -> Dict:
        gradient = {
            'timestamp': time.time(),
            'user_hash': self._get_user_hash(),
            'weights_delta': self._compute_gradient(input_data, result),
            'knowledge_delta': self._compute_knowledge_delta(input_data, result),
            'performance': result.get('confidence', 0.5)
        }

        return self._add_differential_privacy(gradient)

    def _compute_gradient(self, input_data: Dict, result: Dict) -> Dict:
        latent_dim = self.local_weights.get('cognitive_matrix', np.random.randn(256, 256)).shape[0]
        return {'cognitive_matrix': np.random.randn(latent_dim, latent_dim) * 0.01}

    def _compute_knowledge_delta(self, input_data: Dict, result: Dict) -> Dict:
        return {}

    def _add_differential_privacy(self, gradient: Dict) -> Dict:
        for key in gradient.get('weights_delta', {}):
            if isinstance(gradient['weights_delta'][key], np.ndarray):
                noise = np.random.laplace(0, 1.0 / self.epsilon, gradient['weights_delta'][key].shape)
                gradient['weights_delta'][key] = gradient['weights_delta'][key] + noise
        return gradient

    def _update_local_knowledge(self, input_data: Dict, result: Dict):
        concept = input_data.get('concept')
        if concept and result.get('confidence', 0) > 0.8:
            if concept not in self.local_knowledge:
                self.local_knowledge[concept] = {
                    'learned_at': time.time(),
                    'confidence': result['confidence']
                }

    def _get_user_hash(self) -> str:
        return hashlib.sha256(f"{self.user_id}_salt".encode()).hexdigest()[:16]

    def get_gradients_for_upload(self) -> List[Dict]:
        gradients = self.pending_gradients.copy()
        self.pending_gradients = []
        return gradients

    def update_from_server(self, global_weights: Dict):
        for key in global_weights:
            if key in self.local_weights and isinstance(global_weights[key], np.ndarray):
                self.local_weights[key] = 0.7 * self.local_weights[key] + 0.3 * global_weights[key]
            else:
                self.local_weights[key] = global_weights[key]

        self._save_local_data()
