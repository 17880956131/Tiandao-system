from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import logging
from common.L1_0_definitions.brand import get_logger
import os
import time
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

_logger = get_logger("learn_trainer")


class LearnTrainer(ToolBase):
    def __init__(self, data_dir: str = "data"):
        self._data_dir = data_dir
        self._tdir = os.path.join(data_dir, "learn", "trainer")
        os.makedirs(self._tdir, exist_ok=True)

        try:
            from common.L4_0_engines.cognitive.encoding.tiny_encoder import TinyEncoder
            self.encoder = TinyEncoder(256, 128, 64)
            self.predictor = TinyEncoder(64, 128, 256)
        except ImportError:
            self.encoder = None
            self.predictor = None
            _logger.warning("TinyEncoder 不可用，学习训练器降级运行")

        self._last_sensory: Optional[np.ndarray] = None
        self._last_sensory_tensor: Optional[torch.Tensor] = None
        self._step: int = 0
        self._total_loss: float = 0.0
        self._loss_history: list = []
        self._lr: float = 0.002
        self._auto_save_every: int = 100

        self._load_if_exists()

    def train_step(self, sensory_input: np.ndarray) -> Dict[str, Any]:
        self._step += 1
        current = sensory_input.astype(np.float32)

        encoded = self.encoder.forward(current)

        if self._last_sensory is None:
            self._last_sensory = current.copy()
            return {"step": self._step, "loss": 0.0, "action": "first_pass"}

        pred_recovered = self.predictor.forward(encoded)

        loss_recover = self.predictor.backward_and_update(
            self._last_sensory, lr=self._lr
        )

        target_encoded = self.encoder.forward(self._last_sensory)
        loss_encode = self.encoder.backward_and_update(
            target_encoded, lr=self._lr * 0.5
        )

        loss = loss_recover if loss_recover > 1e-10 else loss_encode

        self._total_loss += loss
        self._loss_history.append(loss)
        if len(self._loss_history) > 500:
            self._loss_history = self._loss_history[-500:]

        self._last_sensory = current.copy()

        if self._step % self._auto_save_every == 0:
            self._save_weights()

        if self._step % 50 == 0:
            self._lr = max(0.0001, self._lr * 0.95)

        return {
            "step": self._step,
            "loss": round(loss, 6),
            "loss_avg_50": round(self._avg_loss(50), 6) if self._step >= 50 else round(loss, 6),
            "lr": round(self._lr, 6),
            "weights_norm": round(self._weights_norm(), 4),
        }

    def _avg_loss(self, window: int) -> float:
        if not self._loss_history:
            return 0.0
        w = min(window, len(self._loss_history))
        return float(np.mean(self._loss_history[-w:]))

    def _weights_norm(self) -> float:
        w = self.encoder.get_weights_dict()
        p = self.predictor.get_weights_dict()
        total = 0.0
        for d in [w, p]:
            for v in d.values():
                total += float(np.sum(v ** 2))
        return float(np.sqrt(total))

    def _save_weights(self):
        try:
            w = self.encoder.get_weights_dict()
            p = self.predictor.get_weights_dict()
            path = os.path.join(self._tdir, "trainer_weights.npz")
            np.savez_compressed(path,
                                **{"enc_" + k: v for k, v in w.items()},
                                **{"pred_" + k: v for k, v in p.items()})
            meta = {
                "step": self._step, "avg_loss_50": self._avg_loss(50),
                "lr": self._lr, "total_loss": self._total_loss,
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            meta_path = os.path.join(self._tdir, "trainer_meta.npz")
            np.savez(meta_path, **{k: np.array(v) for k, v in meta.items()})
            self._export_to_weight_manager()
        except Exception as e:
            _logger.warning("权重保存失败: %s", e)

    def _export_to_weight_manager(self):
        try:
            from common.L2_0_tools.modeling.weights.core.manager import WeightManager
            wm = WeightManager(weights_dir=os.path.join(self._data_dir, "weights"))
            combined = np.concatenate([
                self.encoder.W1.flatten(),
                self.encoder.b1.flatten(),
                self.encoder.W2.flatten(),
                self.encoder.b2.flatten(),
                self.predictor.W1.flatten(),
                self.predictor.b1.flatten(),
                self.predictor.W2.flatten(),
                self.predictor.b2.flatten(),
            ]).astype(np.float32)
            wm.save("learn_trainer", combined)
        except Exception as e:
            _logger.debug("WeightManager导出跳过: %s", e)

    def _load_if_exists(self):
        path = os.path.join(self._tdir, "trainer_weights.npz")
        if not os.path.exists(path):
            return
        try:
            d = np.load(path, allow_pickle=True)
            enc = {"W1": d["enc_W1"], "b1": d["enc_b1"],
                   "W2": d["enc_W2"], "b2": d["enc_b2"]}
            pred = {"W1": d["pred_W1"], "b1": d["pred_b1"],
                    "W2": d["pred_W2"], "b2": d["pred_b2"]}
            self.encoder.load_weights_dict(enc)
            self.predictor.load_weights_dict(pred)
            mp = os.path.join(self._tdir, "trainer_meta.npz")
            if os.path.exists(mp):
                m = np.load(mp, allow_pickle=True)
                self._step = int(m.get("step", 0))
                self._total_loss = float(m.get("total_loss", 0))
                self._lr = float(m.get("lr", 0.002))
            _logger.info("[trainer] 权重已加载 step=%d loss_avg=%.6f", self._step, self._avg_loss(50))
        except Exception as e:
            _logger.warning("[trainer] 权重加载失败: %s", e)

    # ══════════════════════════════════════════════════════════
    # P151 统一训练接口（torch 计算图，供 LegacyTrainerWrapper 调用）
    # ══════════════════════════════════════════════════════════
    def compute_unified_loss(self, batch: Dict[str, Any]) -> torch.Tensor:
        """返回带 grad_fn 的 torch loss（供统一优化器 backward）。

        自编码逻辑：当前 sensory -> encoder -> encoded -> predictor -> 重建向量，
        与上一时刻 sensory（detach）做 MSE。
        """
        if self.encoder is None or self.predictor is None:
            # 编码器不可用时返回零-loss（仍挂计算图，保 grad_fn）
            return torch.tensor(0.0, requires_grad=True)

        sensory = batch.get("sensory")
        if sensory is None:
            sensory = batch.get("brain_state")
        if sensory is None:
            sensory = batch.get("waveform")
        if sensory is None:
            return sum(p.sum() * 0.0 for p in self.encoder.parameters())

        if not isinstance(sensory, torch.Tensor):
            sensory = torch.as_tensor(np.asarray(sensory), dtype=torch.float32)

        encoded = self.encoder.forward(sensory)

        if self._last_sensory_tensor is None:
            # 首帧只存状态，不产生有效 loss
            self._last_sensory_tensor = sensory.detach()
            return sum(p.sum() * 0.0 for p in self.encoder.parameters())

        pred = self.predictor.forward(encoded)
        target = self._last_sensory_tensor

        if target.shape[0] < pred.shape[0]:
            target = F.pad(target, (0, pred.shape[0] - target.shape[0]))
        elif target.shape[0] > pred.shape[0]:
            target = target[:pred.shape[0]]

        loss = F.mse_loss(pred, target)
        # 跨步状态必须 detach（P0-2 计算图安全）
        self._last_sensory_tensor = sensory.detach()
        return loss

    def get_unified_params(self):
        """返回 encoder + predictor 的全部可训练参数（供统一优化器）。"""
        if self.encoder is None or self.predictor is None:
            return []
        return (
            [p for p in self.encoder.parameters() if p.requires_grad] +
            [p for p in self.predictor.parameters() if p.requires_grad]
        )

    def get_state(self) -> Dict[str, Any]:
        return {
            "step": self._step,
            "loss_avg_10": self._avg_loss(10) if self._step >= 10 else -1,
            "loss_avg_50": self._avg_loss(50) if self._step >= 50 else -1,
            "loss_avg_100": self._avg_loss(100) if self._step >= 100 else -1,
            "lr": self._lr,
            "weights_norm": round(self._weights_norm(), 4),
            "is_learning": (
                self._step >= 50
                and self._avg_loss(10) < self._avg_loss(50) * 0.8
            ) if self._step >= 50 else False,
        }


LEARN_TRAINER: Optional[LearnTrainer] = None


def get_learn_trainer(data_dir: str = "data") -> LearnTrainer:
    global LEARN_TRAINER
    if LEARN_TRAINER is None:
        LEARN_TRAINER = LearnTrainer(data_dir=data_dir)
    return LEARN_TRAINER
