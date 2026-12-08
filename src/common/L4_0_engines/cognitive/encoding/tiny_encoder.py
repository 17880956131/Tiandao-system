from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base import BaseModule
from common.L3_0_base.models_neural.module_builder import ModuleBuilder


class TinyEncoder(nn.Module, BaseModule):
    """轻量级两层 MLP 编码器 — 配置驱动 nn.Module 实现

    用于认知学习过程中的快速特征压缩，支持 EWC 正则化。
    保持与纯 numpy 版本的向后兼容接口。
    """

    def __init__(self, in_dim: int = 256, hidden_dim: int = 128, out_dim: int = 64,
                 layer_config: Optional[List[Dict[str, Any]]] = None,
                 ewc_lambda: float = 0.001):
        nn.Module.__init__(self)
        BaseModule.__init__(self, name='TinyEncoder')

        self._in_dim = in_dim
        self._hidden_dim = hidden_dim
        self._out_dim = out_dim
        self._ewc_lambda = ewc_lambda
        self._ema_beta = 0.99
        self._ema_state: Dict[str, torch.Tensor] = {}
        self._fisher_state: Dict[str, torch.Tensor] = {}

        if layer_config is None:
            layer_config = self._get_default_layer_config()
        ModuleBuilder.build_layers(self, layer_config, context={
            'in_dim': in_dim, 'hidden_dim': hidden_dim, 'out_dim': out_dim
        })

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        return [
            {'name': 'fc1', 'type': 'Linear',
             'args': {'in_features': '${in_dim}', 'out_features': '${hidden_dim}'}},
            {'name': 'fc2', 'type': 'Linear',
             'args': {'in_features': '${hidden_dim}', 'out_features': '${out_dim}'}},
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() > 1:
            x = x.reshape(x.shape[0], -1).float()
            if x.shape[-1] < self._in_dim:
                x = F.pad(x, (0, self._in_dim - x.shape[-1]))
            else:
                x = x[:, :self._in_dim]
        else:
            x = x.reshape(-1).float()
            if x.shape[0] < self._in_dim:
                x = F.pad(x, (0, self._in_dim - x.shape[0]))
            else:
                x = x[:self._in_dim]
        h = F.relu(self.fc1(x))
        return self.fc2(h)

    def forward_numpy(self, x: np.ndarray) -> np.ndarray:
        """兼容旧的 numpy 接口"""
        t = torch.from_numpy(x.astype(np.float32))
        with torch.no_grad():
            result = self.forward(t)
        return result.numpy()

    def backward_and_update(self, target: np.ndarray, lr: float = 0.001) -> float:
        """兼容旧的 numpy 接口 — 执行一步梯度下降"""
        t = torch.from_numpy(target.astype(np.float32))
        x_in = torch.from_numpy(
            np.random.randn(self._in_dim).astype(np.float32)
        ) if not hasattr(self, '_last_input') else self._last_input

        pred = self.forward(x_in)
        if t.shape[0] > pred.shape[0]:
            t = t[:pred.shape[0]]
        elif t.shape[0] < pred.shape[0]:
            t = F.pad(t, (0, pred.shape[0] - t.shape[0]))

        loss = F.mse_loss(pred, t)
        if not torch.isfinite(loss):
            return float('nan')

        self.zero_grad()
        loss.backward()

        with torch.no_grad():
            for param in self.parameters():
                if param.grad is not None:
                    param -= lr * param.grad

        self._apply_ewc_regularization(lr)
        return loss.item()

    def compute_loss(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """PyTorch 标准损失函数（供统一优化器使用）"""
        pred = self.forward(x)
        if target.shape[0] > pred.shape[0]:
            target = target[:pred.shape[0]]
        elif target.shape[0] < pred.shape[0]:
            target = F.pad(target, (0, pred.shape[0] - target.shape[0]))
        return F.mse_loss(pred, target)

    def _apply_ewc_regularization(self, lr: float):
        with torch.no_grad():
            for name, param in self.named_parameters():
                if name not in ('fc1.weight', 'fc2.weight'):
                    continue
                if name not in self._ema_state:
                    self._ema_state[name] = param.clone()
                    self._fisher_state[name] = torch.ones_like(param) * 0.01

                ema = self._ema_state[name]
                fisher = self._fisher_state[name]
                ema.mul_(self._ema_beta).add_(param, alpha=1 - self._ema_beta)

                grad_sq = (param - ema) ** 2
                fisher.mul_(0.95).add_(grad_sq, alpha=0.05)

                ewc_reg = self._ewc_lambda * fisher * (param - ema)
                param.sub_(lr * ewc_reg)

    def restore_to_ema(self):
        with torch.no_grad():
            for name, param in self.named_parameters():
                if name in self._ema_state:
                    param.copy_(self._ema_state[name])

    def get_weights_dict(self) -> Dict[str, np.ndarray]:
        """兼容旧的 numpy 接口"""
        return {
            "W1": self.fc1.weight.detach().cpu().numpy(),
            "b1": self.fc1.bias.detach().cpu().numpy(),
            "W2": self.fc2.weight.detach().cpu().numpy(),
            "b2": self.fc2.bias.detach().cpu().numpy(),
        }

    def load_weights_dict(self, d: Dict[str, np.ndarray]):
        """兼容旧的 numpy 接口"""
        mapping = [
            ("W1", self.fc1.weight), ("b1", self.fc1.bias),
            ("W2", self.fc2.weight), ("b2", self.fc2.bias),
        ]
        with torch.no_grad():
            for np_key, param in mapping:
                if np_key in d:
                    arr = d[np_key]
                    if list(arr.shape) == list(param.shape):
                        param.copy_(torch.from_numpy(arr.astype(np.float32)))
