# -*- coding: utf-8 -*-
"""表征级世界模型核心 — 纯表征空间预测，零像素重建

原则：世界模型的主循环永远在表征空间中运行。
      像素预测是可选的可视化附件，不影响核心推理。

与认知矩阵的关系：
  认知状态 (energy, attention, entropy, intent_vec, frequency)
    → StateBridge 投影到 latent_dim
    → RepresentationWorldModel 在表征空间预测下一步状态
    → StateBridge 投影回认知状态维度
    → 认知矩阵更新

预测管线的三种动力源：
  1. PhysicsHead:  牛顿力学的外推 (位置/速度/力)
  2. DiffusionHead: 扩散模型的去噪预测 (渐进式精细化)
  3. SparseAttentionHead: 稀疏注意力捕捉长程依赖

与现有 UnifiedWorldModel 的区别：
  现有: _fused_prediction(physics*0.4 + diffusion*0.3 + memory*0.3)
        → 固定权重融合，用纯 pad 对齐维度
  新增: 多头并行预测 + 学习融合权重 + StateBridge 精确维度对齐
        + 分离表征预测(核心)与像素解码(可选)
"""

from __future__ import annotations

import warnings

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.world_model.repr_prediction_types import ReprPrediction
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("ReprWorldModel")


class CapsuleHead(BaseModule):
    """单个预测头 — 小型 MLP 动力源

    每个头独立学习从当前 latent 到下一 latent 的映射。
    小型网络确保推理速度在表征预测的微秒级目标内。
    """

    def __init__(self, name: str, latent_dim: int,
                 hidden_ratio: float = 1.5,
                 activation: str = "relu"):
        self.name = name
        self.latent_dim = latent_dim
        hidden = max(32, int(latent_dim * hidden_ratio))
        self.hidden = hidden

        s = np.sqrt(2.0 / (latent_dim + hidden))
        self.W1 = np.random.randn(hidden, latent_dim).astype(np.float32) * s
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = np.random.randn(latent_dim, hidden).astype(np.float32) * s
        self.b2 = np.zeros(latent_dim, dtype=np.float32)

        self._activation = activation

    def forward(self, z: np.ndarray) -> np.ndarray:
        z_flat = z.ravel().astype(np.float32)[:self.latent_dim]
        if len(z_flat) < self.latent_dim:
            z_flat = np.pad(z_flat, (0, self.latent_dim - len(z_flat)))

        h = self.W1 @ z_flat + self.b1
        if self._activation == "relu":
            h = np.maximum(0, h)
        elif self._activation == "gelu":
            h = h * 0.5 * (1.0 + np.tanh(
                0.79788456 * (h + 0.044715 * h ** 3)))
        elif self._activation == "tanh":
            h = np.tanh(h)

        out = self.W2 @ h + self.b2
        return out.astype(np.float32)

    def get_params(self) -> Dict[str, np.ndarray]:
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def set_params(self, params: Dict[str, np.ndarray]):
        for k in ("W1", "b1", "W2", "b2"):
            if k in params:
                setattr(self, k, params[k].astype(np.float32))


class RepresentationWorldModelCore(BaseModule):
    """[DEPRECATED #69 2026-12-01] 遗留表征级世界模型核心（NumPy 多头预测）。

    概念归一化后，世界模型唯一权威基类为 :class:`BaseWorldModel`
    (``common.L3_0_base.base.world.model``)。本类为 NumPy 后端的多头表征预测
    旧实现，后端（NumPy 手写权重 vs torch nn.Module）、API（返回
    ``ReprPrediction`` / npz 持久化）与权威基类均不兼容，无法简单别名，故
    在过渡期保留为兼容遗留实现，实例化时发出 ``DeprecationWarning``。
    表征空间多头预测这一功能侧面，后续应下沉为权威基类装配的 Encoder /
    Fusion 组件（另立任务，本任务不新建类）。

    原设计原则：
      1. 输入 = latent 向量 (来自认知状态投影)
      2. 预测 = 多头学习融合 → next_latent 向量
      3. 输出 = 表征变化量 + 不确定性
      4. 绝对不产生像素

    性能目标：每个 predict() 调用 < 200 微秒
    """

    def __init__(self, latent_dim: int = 256,
                 action_dim: int = 64,
                 num_heads: int = 3):
        warnings.warn(
            "RepresentationWorldModelCore is deprecated; the authoritative "
            "world-model base is BaseWorldModel "
            "(common.L3_0_base.base.world.model). This NumPy multi-head "
            "representation predictor is retained as a legacy compatible "
            "implementation during the normalization transition.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.latent_dim = latent_dim
        self.action_dim = action_dim

        self._heads: Dict[str, CapsuleHead] = {
            "physics": CapsuleHead("physics", latent_dim, hidden_ratio=1.5,
                                    activation="relu"),
            "diffusion": CapsuleHead("diffusion", latent_dim, hidden_ratio=2.0,
                                      activation="gelu"),
            "sparse_attention": CapsuleHead("sparse_attention", latent_dim,
                                             hidden_ratio=1.2, activation="tanh"),
        }

        self._fusion_weights = np.array([0.4, 0.30, 0.30], dtype=np.float32)
        self._weight_learning_rate = 0.005

        self._action_proj: Optional[np.ndarray] = None
        if action_dim > 0:
            self._action_proj = np.random.randn(
                latent_dim, action_dim).astype(np.float32) * 0.01

        self._step = 0
        self._prev_latent: Optional[np.ndarray] = None
        self._prev_prediction: Optional[ReprPrediction] = None

    def predict(self, z: np.ndarray,
                action: Optional[np.ndarray] = None,
                energy: float = 0.5) -> ReprPrediction:
        """核心预测：当前 latent → 下一 latent

        Args:
            z: 当前表征向量 [latent_dim]
            action: 可选动作向量 [action_dim]
            energy: 认知能量 0~1 (影响融合权重)

        Returns:
            ReprPrediction (纯 latent 空间)
        """
        self._step += 1
        z_flat = self._normalize_latent(z)

        if action is not None and self._action_proj is not None:
            a_flat = action.ravel().astype(np.float32)[:self.action_dim]
            a_flat = np.pad(a_flat, (0, max(0, self.action_dim - len(a_flat))))
            z_flat = z_flat + (self._action_proj @ a_flat) * 0.05

        per_head = {}
        for name, head in self._heads.items():
            per_head[name] = head.forward(z_flat)

        weights = self._compute_dynamic_weights(energy, per_head)
        fused = np.zeros(self.latent_dim, dtype=np.float32)
        for i, (name, pred) in enumerate(per_head.items()):
            fused += pred * weights[name]

        uncertainty = self._estimate_uncertainty(per_head, weights)
        confidence = float(max(0.3, 1.0 - uncertainty))

        energy_delta = float(np.mean(fused) - np.mean(z_flat))
        attention_shift = float(
            np.linalg.norm(fused - z_flat) / (np.linalg.norm(z_flat) + 1e-8))

        self._prev_latent = z_flat.copy()
        prediction = ReprPrediction(
            next_latent=fused,
            uncertainty=round(uncertainty, 4),
            per_head_predictions=per_head,
            fusion_weights={k: round(float(v), 4) for k, v in weights.items()},
            confidence=round(confidence, 4),
            energy_delta=round(energy_delta, 5),
            attention_shift=round(attention_shift, 4),
        )
        self._prev_prediction = prediction
        return prediction

    def rollout(self, z0: np.ndarray, horizon: int,
                action_sequence: Optional[np.ndarray] = None,
                energy: float = 0.5) -> List[ReprPrediction]:
        """多步自回归展开 — 只在表征空间

        不生成任何像素。调用者自行决定是否需要可视化。
        """
        z = z0.copy()
        trajectory = []
        for t in range(horizon):
            a_t = action_sequence[t] if action_sequence is not None else None
            pred = self.predict(z, action=a_t, energy=energy)
            trajectory.append(pred)
            z = pred.next_latent

            if pred.confidence < 0.25:
                break

        return trajectory

    def _normalize_latent(self, z: np.ndarray) -> np.ndarray:
        z_flat = z.ravel().astype(np.float32)[:self.latent_dim]
        if len(z_flat) < self.latent_dim:
            z_flat = np.pad(z_flat, (0, self.latent_dim - len(z_flat)))

        norm = np.linalg.norm(z_flat) + 1e-8
        if norm > 10.0:
            z_flat = z_flat / norm * 10.0
        return z_flat

    def _compute_dynamic_weights(self, energy: float,
                                  per_head: Dict[str, np.ndarray]
                                  ) -> Dict[str, float]:
        """根据能量和头预测一致性动态调整融合权重

        高能量 → physics 权重增加 (更快的外推)
        低能量 → diffusion 权重增加 (更稳定的渐进预测)
        多头预测一致性高 → sparse_attention 权重降低 (已足够)
        """
        base = ["physics", "diffusion", "sparse_attention"]

        w = self._fusion_weights.copy()
        w[0] += (energy - 0.5) * 0.15
        w[1] -= (energy - 0.5) * 0.10

        preds_list = [per_head[n] for n in base]
        if len(preds_list) >= 2:
            sims = []
            for i in range(len(preds_list)):
                for j in range(i + 1, len(preds_list)):
                    dot = np.dot(preds_list[i], preds_list[j])
                    nrm = (np.linalg.norm(preds_list[i]) * np.linalg.norm(
                        preds_list[j]) + 1e-8)
                    sims.append(float(dot / nrm))
            agreement = float(np.mean(sims)) if sims else 0.0

            if agreement > 0.9:
                w[2] *= 0.5
            elif agreement < 0.3:
                w[2] *= 1.3

        w = np.clip(w, 0.05, 0.80)
        w = w / w.sum()

        return dict(zip(base, w))

    def _estimate_uncertainty(self,
                               per_head: Dict[str, np.ndarray],
                               weights: Dict[str, float]) -> float:
        """多头预测分歧 → 不确定性估计

        多头预测之间的方差越大，不确定性越高。
        """
        base = ["physics", "diffusion", "sparse_attention"]
        preds = [per_head[n] for n in base]

        if len(preds) < 2:
            return 0.15

        stacked = np.stack(preds, axis=0)
        variance = float(np.var(stacked, axis=0).mean())
        magnitude = float(np.mean(np.abs(stacked)))

        raw_uncertainty = variance / (magnitude + 1e-8)
        uncertainty = min(raw_uncertainty * 5.0, 0.95)

        return uncertainty

    def learn_from_error(self, target: np.ndarray,
                          prediction: ReprPrediction,
                          lr: float = 0.01):
        """从预测误差中学习 — 在线调整融合权重

        根据每个头的预测与真实值的接近程度调整权重。
        """
        target_flat = self._normalize_latent(target)
        head_errors = {}

        for name, pred in prediction.per_head_predictions.items():
            error = float(np.linalg.norm(pred - target_flat))
            head_errors[name] = error

        total_error = sum(head_errors.values()) + 1e-8
        head_order = ["physics", "diffusion", "sparse_attention"]

        for i, name in enumerate(head_order):
            if name in head_errors:
                relative_error = head_errors[name] / total_error
                self._fusion_weights[i] += (0.33 - relative_error
                                              ) * self._weight_learning_rate
                self._fusion_weights[i] = np.clip(
                    self._fusion_weights[i], 0.05, 0.70)

        self._fusion_weights = self._fusion_weights / self._fusion_weights.sum()

    def get_params(self) -> Dict[str, Any]:
        return {
            "heads": {n: h.get_params() for n, h in self._heads.items()},
            "fusion_weights": self._fusion_weights.copy(),
            "step": self._step,
        }

    def set_params(self, params: Dict[str, Any]):
        if "heads" in params:
            for name, head_params in params["heads"].items():
                if name in self._heads:
                    self._heads[name].set_params(head_params)
        if "fusion_weights" in params:
            self._fusion_weights = np.array(params["fusion_weights"],
                                             dtype=np.float32)
        if "step" in params:
            self._step = params["step"]

    def save(self, path: str):
        p = self.get_params()
        flat = {}
        for h_name, hp in p["heads"].items():
            for k, v in hp.items():
                flat[f"{h_name}_{k}"] = v
        flat["fusion_weights"] = p["fusion_weights"]
        flat["step"] = np.int32(p["step"])
        np.savez_compressed(path, **flat)

    @classmethod
    def load(cls, path: str, latent_dim: int = 256) -> RepresentationWorldModelCore:
        data = np.load(path, allow_pickle=True)
        inst = cls(latent_dim=latent_dim)
        for name in inst._heads:
            prefix = f"{name}_"
            head_params = {}
            for k in ("W1", "b1", "W2", "b2"):
                key = f"{prefix}{k}"
                if key in data:
                    head_params[k] = data[key]
            if head_params:
                inst._heads[name].set_params(head_params)
        if "fusion_weights" in data:
            inst._fusion_weights = data["fusion_weights"].astype(np.float32)
        if "step" in data:
            inst._step = int(data["step"])
        return inst

    def reset(self):
        self._step = 0
        self._prev_latent = None
        self._prev_prediction = None
        self._fusion_weights = np.array([0.4, 0.30, 0.30], dtype=np.float32)
