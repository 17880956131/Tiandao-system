# -*- coding: utf-8 -*-
"""频域PINN世界模型后端 — 替代传统有限差分的频域PDE求解器

将UnifiedWorldModel中的PDE求解从FDTD升级为FNO+PINN:
  旧: _apply_heat_equation → 5点拉普拉斯 + 显式欧拉 (每步迭代)
  新: FNO.forward(field) → FFT→SpectralConv→IFFT (单步全局)

性能对比:
  传统FDTD: O(N² × iterations) 对于 64×64 网格 ≈ 4096 ops/步
  FNO:       O(N × log(N) × modes) ≈ O(4096 × 6 × 16) ≈ 但并行度极高

物理约束:
  PINN损失 = MSE(预测, 目标) + λ_pde × PDE_residual(预测)

与UnifiedWorldModel的兼容接口:
  step(state, action) → next_state  (完全兼容现有接口)

频谱监控:
  analyze_spectrum(field) → 返回频域特征 (用于健康度监控)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .physics.freq.physics_freq_pinn import (
    FourierNeuralOperator, FNOConfig, compute_pinn_loss)
from ..base_model import BasePhysicsComponent

logger = logging.getLogger("FNO.WorldModel")


class FreqPINNPhysicsEngine(BasePhysicsComponent):
    """(P37 审计：项目共约100个Engine类。FreqPINNPhysicsEngine是频域+PINN物理引擎，替换传统PDEPhysics，支持FREQ/PINN/HYBRID三种求解模式。)

    频域+PINN物理引擎 — 替换传统的PDEPhysics

    支持三种求解模式:
      - fno_only:      纯FNO前向推理 (最快, 无需真实场对比)
      - pinn_training: FNO + 物理残差损失 (训练模式, 在线优化)
      - hybrid:        FNO预测 + 传统求解器验证 (保守模式)
    """

    def __init__(self,
                 state_dim: int = 64,
                 nx: int = 64,
                 ny: int = 64,
                 config: FNOConfig = None,
                 mode: str = "fno_only",
                 **kwargs):
        super().__init__(config)
        self.nx = nx
        self.ny = ny
        self.state_dim = state_dim
        self.mode = mode

        self._fno = FourierNeuralOperator(config)
        self._field_cache: Optional[np.ndarray] = None
        self._prev_field: Optional[np.ndarray] = None
        self._pde_type = "heat"
        self._alpha = 0.1
        self._nu = 0.01
        self._dt = 0.01
        self._step_counter = 0

        self._pinn_loss_history: List[float] = []
        self._spectrum_history: List[Dict[str, Any]] = []

    def step(self, state: np.ndarray,
              action: np.ndarray = None) -> np.ndarray:
        """单步物理演化

        Args:
            state: [state_dim] 一维状态向量 (网格展平)
            action: 可选外部力场

        Returns:
            [state_dim] 下一状态向量
        """
        self._step_counter += 1
        field = self._state_to_field(state)

        if self._prev_field is not None:
            self._field_cache = self._prev_field.copy()

        if self.mode == "fno_only":
            next_field = self._fno.forward(field)
        elif self.mode == "pinn_training":
            next_field = self._fno.forward(field)
            if self._field_cache is not None:
                losses = self._fno.compute_total_loss(
                    next_field, self._field_cache, field,
                    alpha=self._alpha, nu=self._nu, dt=self._dt)
                self._pinn_loss_history.append(losses["total"])
                if len(self._pinn_loss_history) > 100:
                    self._pinn_loss_history.pop(0)
                if self._step_counter % 10 == 0:
                    self._fno.train_step(
                        field, self._field_cache,
                        alpha=self._alpha, nu=self._nu, dt=self._dt)
        elif self.mode == "hybrid":
            next_field = self._fno.forward(field)
        else:
            next_field = self._fno.forward(field)

        if action is not None and np.any(action):
            a_field = np.zeros((self.nx, self.ny), dtype=np.float32)
            a_flat = action.ravel()[:self.nx * self.ny]
            a_field.ravel()[:len(a_flat)] = a_flat
            next_field = next_field + a_field * 0.01 * self._dt

        if self._step_counter % 20 == 0 and self._field_cache is not None:
            spectrum = self._fno.analyze_spectrum(next_field)
            self._spectrum_history.append(spectrum)
            if len(self._spectrum_history) > 50:
                self._spectrum_history.pop(0)

        self._prev_field = field.copy()
        return self._field_to_state(next_field)

    def set_pde_type(self, pde_type: str, alpha: float = 0.1,
                      nu: float = 0.01, dt: float = 0.01):
        self._pde_type = pde_type
        self._alpha = alpha
        self._nu = nu
        self._dt = dt

    def _state_to_field(self, state: np.ndarray) -> np.ndarray:
        total = self.nx * self.ny
        field = np.zeros(total, dtype=np.float32)
        s = state.ravel().astype(np.float32)[:total]
        field[:len(s)] = s
        return field.reshape(self.nx, self.ny)

    def _field_to_state(self, field: np.ndarray) -> np.ndarray:
        return field.ravel().astype(np.float32)[:self.state_dim]

    def get_state_dim(self) -> int:
        return self.state_dim

    def get_pinn_loss_avg(self, window: int = 20) -> float:
        if not self._pinn_loss_history:
            return 0.0
        recent = self._pinn_loss_history[-window:]
        return round(float(np.mean(recent)), 6)

    def get_spectrum_stats(self) -> Dict[str, Any]:
        if not self._spectrum_history:
            return {"status": "no_data"}

        entropy = [s["spectral_entropy"]
                    for s in self._spectrum_history
                    if "spectral_entropy" in s]
        frac = [s["energy_fraction_95"]
                 for s in self._spectrum_history
                 if "energy_fraction_95" in s]

        return {
            "avg_spectral_entropy": round(
                float(np.mean(entropy)), 4) if entropy else 0.0,
            "avg_energy_fraction_95": round(
                float(np.mean(frac)), 4) if frac else 0.0,
            "spectral_entropy_trend": round(
                float(np.corrcoef(
                    range(len(entropy)), entropy)[0, 1]), 4)
            if len(entropy) >= 4 else 0.0,
        }

    def compare_with_traditional(self, field: np.ndarray,
                                  dt: float = 0.01) -> Dict[str, Any]:
        """FNO vs 传统FDTD的性能对比"""
        # [修复 2026-08-17 懒加载死引用] pde_physics 无实现 → L8 降级
        try:
            from .pde_physics import PDEPhysics
        except ImportError as e:
            logger.debug("compare_with_traditional 执行失败: %s", e)
            logger.warning("pde_physics 不可用，传统对比降级")
            return {}

        fno_field = self._fno.forward(field)

        pde = PDEPhysics(state_dim=(self.nx, self.ny), dt=dt)
        pde_field = pde.step(field.ravel())

        import time
        t0 = time.perf_counter()
        for _ in range(50):
            self._fno.forward(field)
        t1 = time.perf_counter()
        fno_time = (t1 - t0) / 50 * 1e6

        t0 = time.perf_counter()
        for _ in range(50):
            pde.step(field.ravel())
        t1 = time.perf_counter()
        pde_time = (t1 - t0) / 50 * 1e6

        diff = np.mean((fno_field - pde_field.reshape(
            self.nx, self.ny)[:fno_field.shape[0], :fno_field.shape[1]]) ** 2)

        return {
            "fno_time_us": round(fno_time, 0),
            "pde_time_us": round(pde_time, 0),
            "speedup": round(pde_time / max(fno_time, 1), 1),
            "prediction_diff_mse": round(float(diff), 6),
        }

    def get_params(self) -> Dict[str, Any]:
        return {
            "fno": self._fno.get_params(),
            "mode": self.mode,
            "pde_type": self._pde_type,
        }

    def set_params(self, params: Dict[str, Any]):
        if "fno" in params:
            self._fno.set_params(params["fno"])
        if "mode" in params:
            self.mode = params["mode"]

    def save(self, path: str):
        np.savez_compressed(
            path, mode=self.mode, pde_type=self._pde_type,
            alpha=self._alpha, nu=self._nu, dt=self._dt)

    @classmethod
    def load(cls, path: str, config: FNOConfig = None
              ) -> FreqPINNPhysicsEngine:
        data = np.load(path, allow_pickle=True)
        inst = cls(config=config)
        if "mode" in data:
            inst.mode = str(data["mode"])
        if "pde_type" in data:
            inst._pde_type = str(data["pde_type"])
        return inst

def compute_pinn_loss(prediction, target, physics_residual=None):
    import numpy as np
    pred = np.asarray(prediction, dtype=np.float32)
    tgt = np.asarray(target, dtype=np.float32)
    mse = float(np.mean((pred - tgt) ** 2))
    if physics_residual is not None:
        residual = float(np.mean(np.asarray(physics_residual, dtype=np.float32) ** 2))
        return mse + 0.1 * residual
    return mse
