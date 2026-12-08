from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class LoRALikeAdapter(ToolBase):
    def __init__(self, hidden_dim: int = 128, rank: int = 8, alpha: float = 1.0):
        self.hidden_dim = hidden_dim
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank

        rng = np.random.default_rng(42)
        self.A = rng.normal(0, 0.02, (hidden_dim, rank)).astype(np.float32)
        self.B = rng.normal(0, 0.02, (rank, hidden_dim)).astype(np.float32)
        self.enabled = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        if not self.enabled or self.rank == 0:
            return x
        delta = np.dot(np.dot(x, self.A), self.B) * self.scale
        return x + delta

    def get_params(self) -> List[np.ndarray]:
        return [self.A, self.B]

    def set_params(self, params: List[np.ndarray]):
        if len(params) >= 2:
            if params[0].shape == self.A.shape:
                self.A = params[0].astype(np.float32)
            if params[1].shape == self.B.shape:
                self.B = params[1].astype(np.float32)

    def param_count(self) -> int:
        return self.A.size + self.B.size

    def disable(self):
        self.enabled = False

    def enable(self):
        self.enabled = True


class TaskHead(ToolBase):
    def __init__(self, name: str, hidden_dim: int = 128, num_classes: int = 2):
        self.name = name
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        rng = np.random.default_rng(abs(hash(name)) % (2**32))
        self.W = rng.normal(0, 0.02, (hidden_dim, num_classes)).astype(np.float32)
        self.b = np.zeros(num_classes, dtype=np.float32)
        self.trained = False

    def forward(self, x: np.ndarray) -> np.ndarray:
        return np.dot(x, self.W) + self.b

    def backward(self, x: np.ndarray, target: np.ndarray, lr: float = 0.001):
        logits = self.forward(x)
        if logits.ndim == 1:
            logits = logits.reshape(1, -1)

        exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs = exp_logits / exp_logits.sum(axis=-1, keepdims=True)

        if target.ndim == 1 and self.num_classes > 1:
            t = np.zeros((len(target), self.num_classes), dtype=np.float32)
            t[np.arange(len(target)), target % self.num_classes] = 1.0
        else:
            t = target

        grad = (probs - t) / max(1, len(target))
        dW = np.dot(x.T, grad) if x.ndim == 2 else np.outer(x, grad.flatten())
        db = grad.sum(axis=0) if grad.ndim == 2 else grad.flatten()

        self.W -= lr * dW
        self.b -= lr * db
        return float(-np.sum(t * np.log(probs + 1e-8)) / max(1, len(target)))

    def predict(self, x: np.ndarray) -> np.ndarray:
        logits = self.forward(x)
        return np.argmax(logits, axis=-1)

    def get_params(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.W, self.b

    def load_params(self, W: np.ndarray, b: np.ndarray):
        if W.shape == self.W.shape:
            self.W = W.astype(np.float32)
        if b.shape == self.b.shape:
            self.b = b.astype(np.float32)


class FineTuneEngine(ToolBase):
    """(P37 审计：项目共约100个Engine类。FineTuneEngine是LoRA微调引擎(L2)，多任务头管理，支持低秩适配微调。)"""
    def __init__(self, hidden_dim: int = 128):
        self.hidden_dim = hidden_dim
        self.adapter = LoRALikeAdapter(hidden_dim=hidden_dim, rank=8, alpha=1.0)
        self.heads: Dict[str, TaskHead] = {}

    def add_task(self, name: str, num_classes: int) -> TaskHead:
        head = TaskHead(name=name, hidden_dim=self.hidden_dim, num_classes=num_classes)
        self.heads[name] = head
        return head

    def remove_task(self, name: str):
        self.heads.pop(name, None)

    def forward(self, base_features: np.ndarray, task_name: str) -> np.ndarray:
        base = base_features.copy()
        adapted = self.adapter.forward(base)
        head = self.heads.get(task_name)
        if head is None:
            return adapted
        return head.forward(adapted)

    def train_step(self, base_features: np.ndarray, target: np.ndarray,
                   task_name: str, lr: float = 0.001) -> float:
        base = base_features.copy()
        adapted = self.adapter.forward(base)
        head = self.heads.get(task_name)
        if head is None:
            return 0.0
        return head.backward(adapted, target, lr=lr)

    @property
    def active_tasks(self) -> List[str]:
        return list(self.heads.keys())

    @property
    def adapter_params(self) -> int:
        return self.adapter.param_count()

    @property
    def task_params(self) -> int:
        return sum(h.W.size + h.b.size for h in self.heads.values())

    def get_adapter_state(self) -> dict:
        return {
            "hidden_dim": self.hidden_dim,
            "rank": self.adapter.rank,
            "alpha": self.adapter.alpha,
            "A": self.adapter.A.tolist(),
            "B": self.adapter.B.tolist(),
            "enabled": self.adapter.enabled,
        }

    def load_adapter_state(self, state: dict):
        if "A" in state and "B" in state:
            self.adapter.A = np.array(state["A"], dtype=np.float32)
            self.adapter.B = np.array(state["B"], dtype=np.float32)
            self.adapter.enabled = state.get("enabled", True)
            if "alpha" in state:
                self.adapter.alpha = float(state["alpha"])
                self.adapter.scale = self.adapter.alpha / self.adapter.rank

    def get_task_states(self) -> dict:
        return {
            name: {"W": head.W.tolist(), "b": head.b.tolist(), "num_classes": head.num_classes}
            for name, head in self.heads.items()
        }

    def load_task_states(self, states: dict):
        for name, state in states.items():
            head = self.add_task(name, state.get("num_classes", 2))
            if "W" in state and "b" in state:
                head.W = np.array(state["W"], dtype=np.float32)
                head.b = np.array(state["b"], dtype=np.float32)
