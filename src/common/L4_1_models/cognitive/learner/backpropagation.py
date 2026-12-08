import numpy as np
import time
from typing import Dict, Any, List, Optional


from common.L3_0_base import BaseModule
class BackpropagationLearner(BaseModule):
    def __init__(self):
        self.learning_rate = 0.01
        self.momentum = 0.9
        self.weights: Dict[int, np.ndarray] = {}
        self.biases: Dict[int, np.ndarray] = {}
        self.error_history: List[Dict[str, Any]] = []
        self.update_history: List[Dict[str, Any]] = []

    def set_learning_rate(self, lr: float):
        self.learning_rate = max(0.0001, min(lr, 0.1))

    def set_momentum(self, momentum: float):
        self.momentum = max(0.0, min(momentum, 0.99))

    def init_weights(self, modality_index: int, input_dim: int, output_dim: int):
        scale = np.sqrt(2.0 / (input_dim + output_dim))
        self.weights[modality_index] = (
            np.random.randn(input_dim, output_dim).astype(np.float32) * scale)
        self.biases[modality_index] = np.zeros(output_dim, dtype=np.float32)

    def forward(self, modality_index: int, X: np.ndarray) -> np.ndarray:
        w = self.weights.get(modality_index)
        b = self.biases.get(modality_index)
        if w is None or b is None:
            return X
        return np.dot(X, w) + b

    def backward(self, modality_index: int, X: np.ndarray, y: np.ndarray):
        w = self.weights.get(modality_index)
        if w is None:
            return 0.0
        pred = self.forward(modality_index, X)
        error = pred - y
        loss = float(np.mean(error ** 2))
        dW = np.dot(X.T, error) / X.shape[0]
        db = np.mean(error, axis=0)
        self.weights[modality_index] -= self.learning_rate * dW
        self.biases[modality_index] -= self.learning_rate * db
        return loss

    def update_model(self, modality_index: int, X: np.ndarray, y: np.ndarray,
                     validation_results: Optional[Dict[str, Any]] = None):
        if modality_index not in self.weights:
            self.init_weights(modality_index, X.shape[1] if len(X.shape) > 1 else 1,
                            y.shape[1] if len(y.shape) > 1 else 1)
        loss = self.backward(modality_index, X, y)
        self.error_history.append({
            'timestamp': time.time(),
            'modality_index': modality_index,
            'loss': loss,
        })
        return loss

    def get_error_history(self):
        return self.error_history[-100:] if self.error_history else []

    def reset(self):
        self.weights.clear()
        self.biases.clear()
        self.error_history.clear()
        self.update_history.clear()
