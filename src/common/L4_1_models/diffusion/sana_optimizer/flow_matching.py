# -*- coding: utf-8 -*-
"""FlowMatchingPredictor — Sana流匹配状态预测器 (v2.0 增强版)

迁移自: L4_0_engines/research/sana/world/opt/world.py
下沉理由: 纯模型算法,与具体业务解耦
参数化: configs/model/sana_optimizer.yaml

v2.0 增强: _FallbackSampler (NumPy) → FlowMatchScheduler (Torch, 从ABot-World提取)
"""
from __future__ import annotations

import numpy as np
import torch
from collections import deque
from typing import Any, Dict, Optional

from common.L3_0_base import BaseModule
from common.L1_0_definitions.strict_init import handle_init_error
import logging
_logger = logging.getLogger(__name__)


class FlowMatchingPredictor(BaseModule):
    """Sana Flow Matching 状态预测器 — 替换现有 DiffusionPredictor

    优势:
      - predict_flow_v: 预测速度 v = dx/dt (而非噪声 ε)
      - flow_shift: 高不确定性时更多去噪步
      - Euler确定性采样: 更少的步骤达到同等质量
      - 20→28步 Flow Euler ≈ 等效10步 DDPM的质量, 但确定性稳定

    v2.0: 降级路径升级为 Torch FlowMatchScheduler（替代纯NumPy _FallbackSampler）,
          支持 add_noise / training_target / training_weight 完整训练接口
    """

    def __init__(self, state_dim: int = 256, flow_steps: int = 20,
                 flow_shift: float = 3.0, pred_head_dim: int = 128,
                 condition_dim: int = 64):
        self._state_dim = state_dim
        self._pred_dim = pred_head_dim
        self._cond_dim = condition_dim
        self._flow_steps = flow_steps
        self._flow_shift = flow_shift

        try:
            from common.L4_0_engines.research.sana.engine_core import (
                FlowMatchSampler, AdaLNSingleModulator,
            )
            self._sampler = FlowMatchSampler(
                num_steps=flow_steps, flow_shift=flow_shift, predict_flow_v=True
            )
            self._ada_ln = AdaLNSingleModulator(dim=state_dim)
            self._has_sana_core = True
            self._use_torch_scheduler = False
        except Exception as e:  # noqa: BLE001
            handle_init_error("flow_matching_core", e, logger=_logger)
            _logger.debug("__init__ 执行失败: %s", e)
            self._has_sana_core = False
            try:
                from common.L2_0_tools.training.scheduler import FlowMatchScheduler
                self._torch_scheduler = FlowMatchScheduler(
                    num_inference_steps=flow_steps,
                    num_train_timesteps=1000,
                    shift=flow_shift,
                )
                self._torch_scheduler.set_timesteps(
                    num_inference_steps=flow_steps, training=True
                )
                self._use_torch_scheduler = True
            except Exception as e:  # noqa: BLE001
                handle_init_error("flow_matching_scheduler", e, logger=_logger)
                _logger.debug("__init__ 执行失败: %s", e)
                self._sampler = _FallbackSampler(num_steps=flow_steps, flow_shift=flow_shift)
                self._ada_ln = _FallbackAdaLN(dim=state_dim)
                self._use_torch_scheduler = False

        rng = np.random.RandomState(42)
        self._state_to_latent = rng.randn(state_dim, pred_head_dim).astype(np.float32) * 0.02
        self._condition_proj = rng.randn(condition_dim, pred_head_dim).astype(np.float32) * 0.02
        self._speed_to_state = rng.randn(pred_head_dim, state_dim).astype(np.float32) * 0.02

        self._history: deque = deque(maxlen=100)
        self._total_predictions = 0

    def train_step_with_noise(self, state: np.ndarray, noise: np.ndarray = None,
                               timestep: float = 0.5) -> Dict[str, np.ndarray]:
        """Flow Matching 训练步（v2.0新增）— 使用 Torch 调度器

        Args:
            state: 当前状态 [state_dim]
            noise: 噪声（None = 自动生成）
            timestep: 时间步 t ∈ [0, 1]

        Returns:
            {"noisy": 加噪状态, "target": 训练目标 (velocity=noise-state), "weight": 时间权重}
        """
        if not self._use_torch_scheduler:
            # 回退NumPy简单实现
            if noise is None:
                noise = np.random.randn(*state.shape).astype(np.float32)
            noisy = (1 - timestep) * state + timestep * noise
            target = noise - state
            return {"noisy": noisy, "target": target, "weight": np.array(1.0)}

        state_t = torch.from_numpy(state.reshape(1, 1, self._state_dim, 1)).float()
        if noise is None:
            noise_t = torch.randn_like(state_t)
        else:
            noise_t = torch.from_numpy(noise.reshape(1, 1, self._state_dim, 1)).float()
        ts_t = torch.tensor([timestep * 1000])

        noisy_t = self._torch_scheduler.add_noise(state_t, noise_t, ts_t)
        target_t = self._torch_scheduler.training_target(state_t, noise_t, ts_t)
        weight_t = self._torch_scheduler.training_weight(ts_t)

        return {
            "noisy": noisy_t.numpy().flatten(),
            "target": target_t.numpy().flatten(),
            "weight": weight_t.numpy().mean(),
        }

    def predict_velocity(self, state: np.ndarray, condition: np.ndarray = None,
                         t: float = 0.5) -> np.ndarray:
        """Sana predict_flow_v — 预测状态变化速度 v = dx/dt"""
        if len(state) != self._state_dim:
            state = self._resize(state)

        latent = state @ self._state_to_latent  # (pred_dim,)

        if condition is not None and len(condition) >= self._cond_dim:
            condition = condition[:self._cond_dim]
        else:
            condition = np.zeros(self._cond_dim, dtype=np.float32)
        cond_emb = condition @ self._condition_proj

        fused = latent + cond_emb
        velocity = fused @ self._speed_to_state  # (state_dim,)

        self._sampler.init_timesteps()
        shifted_t = self._sampler.flow_shifted_time(t)
        t_emb = self._ada_ln.timestep_embedding(shifted_t, self._state_dim)
        velocity = velocity * (1.0 + 0.1 * t_emb[:self._state_dim])

        return velocity

    def predict(self, state: np.ndarray, horizon: int = 1,
                condition: np.ndarray = None) -> np.ndarray:
        """Flow Matching 状态预测"""
        if len(state) != self._state_dim:
            state = self._resize(state)

        condition = np.asarray(condition) if condition is not None else np.zeros(self._cond_dim, dtype=np.float32)

        if horizon == 1:
            return self._flow_predict_single(state, condition)

        predictions = []
        current = state.copy()
        for h in range(horizon):
            t_ratio = h / max(1, horizon - 1)
            next_state = self._flow_predict_single(current, condition, t_ratio)
            predictions.append(next_state)
            current = next_state

        self._total_predictions += len(predictions)
        return np.array(predictions)

    def _flow_predict_single(self, state: np.ndarray,
                              condition: np.ndarray,
                              t_start: float = 0.0) -> np.ndarray:
        """单步流匹配预测"""
        self._sampler.init_timesteps()
        current = state.copy()

        uncertainty = self._estimate_uncertainty(state)
        resolution_factor = 1.0 + 2.0 * uncertainty

        for t_orig in self._sampler._timesteps:
            t_shifted = self._sampler.flow_shifted_time(t_orig, resolution_factor)
            velocity = self.predict_velocity(current, condition, t_shifted)
            dt = -0.05
            current = current + velocity * dt

        self._history.append({
            "t_start": t_start,
            "initial_norm": float(np.linalg.norm(state)),
            "final_norm": float(np.linalg.norm(current)),
            "change": float(np.linalg.norm(current - state)),
        })
        return current

    def _estimate_uncertainty(self, state: np.ndarray) -> float:
        """从状态范数和历史估算不确定性"""
        if len(self._history) < 3:
            return 0.2
        recent_changes = [
            h["change"] for h in list(self._history)[-5:]
        ]
        return float(np.mean(recent_changes)) / max(np.linalg.norm(state), 1e-8)

    def _resize(self, state: np.ndarray) -> np.ndarray:
        if len(state) < self._state_dim:
            return np.pad(state, (0, self._state_dim - len(state)))
        return state[:self._state_dim]

    @property
    def stats(self) -> Dict[str, Any]:
        steps = self._flow_steps
        shift = self._flow_shift
        if not self._use_torch_scheduler and self._has_sana_core:
            steps = getattr(self._sampler, '_steps', self._flow_steps)
            shift = getattr(self._sampler, '_shift', self._flow_shift)
        return {
            "state_dim": self._state_dim,
            "flow_steps": steps,
            "flow_shift": shift,
            "total_predictions": self._total_predictions,
            "method": "FlowMatching (predict_flow_v + Euler)",
            "has_sana_core": self._has_sana_core,
            "use_torch_scheduler": self._use_torch_scheduler,
        }


# ═══════════════════════════════════════════════════════
# 降级实现: 当 sana.engine_core 不可用时使用
# ═══════════════════════════════════════════════════════
class _FallbackSampler:
    """降级版流匹配采样器(纯NumPy)"""
    def __init__(self, num_steps: int = 20, flow_shift: float = 3.0):
        self._steps = num_steps
        self._shift = flow_shift
        self._timesteps = np.linspace(1.0, 0.0, num_steps + 1)[1:]

    def init_timesteps(self):
        import numpy as np
        self._timesteps = np.linspace(1.0, 0.0, self._steps + 1)[1:]

    def flow_shifted_time(self, t: float, factor: float = 1.0) -> float:
        return float(np.clip(t * self._shift * factor, 0.0, 1.0))


class _FallbackAdaLN:
    """降级版adaLN时间嵌入"""
    def __init__(self, dim: int = 256):
        self._dim = dim

    def timestep_embedding(self, t: float, dim: int) -> np.ndarray:
        half = dim // 2
        freqs = np.exp(-np.log(10000.0) * np.arange(0, half) / half)
        args = t * freqs
        emb = np.zeros(dim, dtype=np.float32)
        emb[:half] = np.sin(args)
        emb[half:half * 2] = np.cos(args)[:half]
        return emb
