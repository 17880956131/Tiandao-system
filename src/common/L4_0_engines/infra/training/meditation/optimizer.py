# -*- coding: utf-8 -*-
# 提升归位记录（2026-07-07，P4-4d）：
#   原位置: common.L2_0_tools.training.meditation.optimizer.core
#   新位置: common.L4_0_engines.infra.training.meditation.optimizer  (本文件)
#   原因:   BaseModule 子类是行为类（冥想/预测编码训练器，有完整生命周期），应在 L4 引擎层
#   原 L2 路径已替换为薄壳重导出，向后兼容旧 import。
from common.L3_0_base import BaseModule
r"""
打坐优化器 - 核心优化逻辑模块 v7.1

包含:
- PredictiveCodingLayer: 预测编码 + surprise→LR 调制
- DMNMonitor: DMN监控 + 执我检测
- MetaAwarenessObserver: 元觉知观察者 + 完整日志
"""

import time
import numpy as np
import torch  # [P214] 可训练版本需要 torch 操作
from typing import Dict, Any, List, Optional

from common.L2_0_tools.training.meditation.optimizer.types import (
    PredictionErrorDict, DMNCheckDict, ObservationDict, MetaStatsDict,
)


# ═══════════════════════════════════════════════════════════════
# 优化1: surprise_level → LR 调制器
# ═══════════════════════════════════════════════════════════════
class PredictiveCodingLayer(BaseModule):
    """预测编码 + surprise→LR 调制"""

    def __init__(self, dim: int = 64):
        self.dim = dim
        self._last_prediction = None
        self.prediction_errors: List[float] = []
        self.surprise_levels: List[float] = []
        self.novelty_history: List[float] = []
        self._adaptive_lr: List[float] = []
        # [P208-8] FSEAM Affect 支柱默认值
        self.affective_valence = 0.5

    def predict(self, H, dt: float = 0.1) -> np.ndarray:
        # [P208-8] 兼容 torch.Tensor — PredictiveCodingLayer 是 NumPy 组件
        vec = H._state_vec
        if hasattr(vec, 'detach'):
            vec = vec.detach().cpu().numpy()
        ham = H._hamiltonian
        if hasattr(ham, 'detach'):
            ham = ham.detach().cpu().numpy()
        psi = vec.copy()
        hamiltonian = ham[:self.dim, :self.dim]
        psi_pred = psi - 1j * (hamiltonian @ psi) * dt
        psi_pred = psi_pred / (np.linalg.norm(psi_pred) + 1e-12)
        self._last_prediction = psi_pred
        return psi_pred

    def predict_grad(self, H, dt: float = 0.1) -> torch.Tensor:
        """[P214] 保留梯度的预测 — 可训练版本

        与 predict() 不同:
        - 使用 H._state_vec_grad (不 detach)
        - 使用 H._hamiltonian_grad (不 detach)
        - 全程 torch 操作, 梯度可回传到 H 的参数
        """
        vec = H._state_vec_grad  # 保留梯度
        ham = H._hamiltonian_grad  # 保留梯度

        # 复数演化: psi_pred = psi - 1j * (H @ psi) * dt
        ham_complex = ham.to(torch.complex64)
        psi_pred = vec.to(torch.complex64) - 1j * (ham_complex @ vec.to(torch.complex64)) * dt
        psi_pred = psi_pred / (torch.norm(psi_pred) + 1e-12)
        return psi_pred

    def compute_loss_grad(self, H, dt: float = 0.1) -> torch.Tensor:
        """[P214] 计算可训练损失 — 预测误差的 L2 损失

        梯度路径: loss → psi_pred → H._state_vec_grad / H._hamiltonian_grad → H 的参数
        """
        prediction = self.predict_grad(H, dt)
        # 演化后的实际态矢 (也保留梯度)
        H.evolve(dt)
        actual = H._state_vec_grad.to(torch.complex64)

        # L2 损失 (可微)
        n = min(prediction.size(0), actual.size(0))
        loss = torch.norm(prediction[:n] - actual[:n]) / n
        return loss

    def train_step(self, H, dt: float = 0.1) -> Dict[str, float]:
        """[P214] 可训练步骤 — 返回可反传的损失

        用于接入 FSEAM Affect 支柱, 产生真实梯度
        """
        loss = self.compute_loss_grad(H, dt)
        loss_value = float(loss.item())

        # 保留 numpy 兼容的统计 (用于监控)
        err = {
            "error_l2": loss_value,
            "surprisal": min(1.0, loss_value),
            "novelty": min(1.0, loss_value * 0.4),
            "adaptive_lr": 0.05,
        }
        self.prediction_errors.append(err["error_l2"])
        self.surprise_levels.append(err["surprisal"])
        self.novelty_history.append(err["novelty"])
        self.affective_valence = float(1.0 - err["novelty"])

        # 返回带梯度的 loss (供 ensemble 统一 backward)
        return {"loss": loss, "stats": err}

    def compute_error(self, actual: np.ndarray,
                       prediction: Optional[np.ndarray] = None) -> PredictionErrorDict:
        pred = prediction if prediction is not None else self._last_prediction
        # [P208-8] 兼容 tensor 输入
        if hasattr(actual, 'detach'):
            actual = actual.detach().cpu().numpy()
        if pred is None:
            return {"error_l2": 0, "surprisal": 0, "novelty": 0, "adaptive_lr": 0.05}

        n = min(len(pred), len(actual))
        p = pred[:n]
        a = actual[:n]
        l2 = float(np.linalg.norm(p - a) / n)
        pn = np.linalg.norm(p) or 1e-12
        an = np.linalg.norm(a) or 1e-12
        cos = float(np.dot(p.conj(), a).real / (pn * an))
        cos = max(-1.0, min(1.0, cos))
        surprisal = 1.0 - cos
        novelty = min(1.0, float(l2 * 0.4 + surprisal * 0.6))

        base_lr = 0.05
        if surprisal > 0.01:
            adaptive_lr = base_lr * (1.0 + surprisal * 20)
        elif surprisal < 0.0001:
            adaptive_lr = base_lr * 0.5
        else:
            adaptive_lr = base_lr
        adaptive_lr = min(0.30, max(0.01, adaptive_lr))

        return {"error_l2": l2, "surprisal": surprisal, "novelty": novelty,
                "adaptive_lr": adaptive_lr}

    def step(self, H, dt: float = 0.1) -> PredictionErrorDict:
        pred = self.predict(H, dt)
        H.evolve(dt)
        actual = H._state_vec
        if hasattr(actual, 'detach'):
            actual = actual.detach().cpu().numpy()
        err = self.compute_error(actual, pred)
        self.prediction_errors.append(err["error_l2"])
        self.surprise_levels.append(err["surprisal"])
        self.novelty_history.append(err["novelty"])
        self._adaptive_lr.append(err["adaptive_lr"])
        # [P208-8] FSEAM Affect 支柱: affective_valence = 1 - novelty
        # 语义: 低惊奇 (熟悉) → 高情感价值 (正向); 高惊奇 (意外) → 低情感价值
        self.affective_valence = float(1.0 - err["novelty"])
        return err

    def stats(self) -> Dict[str, float]:
        return {
            "mean_error": float(np.mean(self.prediction_errors)) if self.prediction_errors else 0,
            "mean_surprise": float(np.mean(self.surprise_levels)) if self.surprise_levels else 0,
            "mean_novelty": float(np.mean(self.novelty_history)) if self.novelty_history else 0,
            "mean_LR": float(np.mean(self._adaptive_lr)) if self._adaptive_lr else 0.05,
            "n_steps": len(self.novelty_history),
        }


# ═══════════════════════════════════════════════════════════════
# [P214] DMNMonitor 与 MetaAwarenessObserver 已迁移到系统侧共享层
# 原位置: 本文件 (L4_0_engines/infra/training/meditation/optimizer.py)
# 新位置: common.L3_0_base.runtime.self.validator.dmn_monitor
#         common.L3_0_base.runtime.self.validator.meta_awareness_observer
# 迁移原因: 两者是纯 numpy 观察者 (无训练), 应在系统侧共享层 L3
# 本处保留薄壳重导出, 向后兼容旧 import
# ═══════════════════════════════════════════════════════════════
from common.L3_0_base.runtime.self.validator.dmn_monitor import DMNMonitor
from common.L3_0_base.runtime.self.validator.meta_awareness_observer import (
    MetaAwarenessObserver,
)


__all__ = [
    "PredictiveCodingLayer",
    "DMNMonitor",
    "MetaAwarenessObserver",
]
