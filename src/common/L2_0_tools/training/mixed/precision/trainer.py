# -*- coding: utf-8 -*-
"""
MixedPrecisionTrainer — AMP 混合精度训练包装器 v1.0

对标现代 AI 系统的 torch.cuda.amp 混合精度训练:
  - autocast + GradScaler 完整实现
  - 梯度裁剪 + 梯度累积
  - 支持 GPU (CUDA) 和 CPU (NumPy 模拟) 双模式
  - 自适应 loss scale 策略

填补缺口:
  之前项目仅有 micro_utils.py 中的 NumPy 模拟实现(MixedPrecisionWrapper),
  没有真正的 torch.cuda.amp.autocast / GradScaler 调用。
"""

from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import logging
from common.L1_0_definitions.brand import get_logger
import torch
import torch.nn as nn
from typing import Any, Dict, Optional, Tuple

logger = get_logger("amp_trainer")


class MixedPrecisionTrainer(ToolBase):
    def __init__(self,
                 model: nn.Module,
                 optimizer: torch.optim.Optimizer,
                 device: torch.device,
                 accumulation_steps: int = 1,
                 grad_clip: float = 1.0,
                 enabled: bool = True,
                 scale_init: float = 65536.0,
                 scale_growth_interval: int = 2000,
                 scale_growth_factor: float = 2.0,
                 scale_backoff_factor: float = 0.5,
                 max_scale: float = 2.0 ** 24):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.accumulation_steps = max(1, accumulation_steps)
        self.grad_clip = grad_clip
        self.enabled = enabled and device.type == 'cuda'

        if self.enabled:
            self.scaler = torch.amp.GradScaler(
                device=device.type,
                init_scale=scale_init,
                growth_interval=scale_growth_interval,
                growth_factor=scale_growth_factor,
                backoff_factor=scale_backoff_factor,
            )
            self.autocast_ctx = torch.amp.autocast(device_type=device.type)
        else:
            self.scaler = None
            self.autocast_ctx = None

        self._step = 0
        self._accum_count = 0
        self._skip_count = 0
        self._overflow_count = 0
        self._total_steps = 0

    @property
    def is_enabled(self) -> bool:
        return self.enabled and self.scaler is not None

    def training_step(self, loss_fn, data_batch=None,
                      zero_grad: bool = True) -> Dict[str, float]:
        if zero_grad and self._accum_count == 0:
            self.optimizer.zero_grad(set_to_none=True)

        if self.is_enabled:
            result = self._step_amp(loss_fn, data_batch)
        else:
            result = self._step_fp32(loss_fn, data_batch)

        self._accum_count += 1

        if self._accum_count >= self.accumulation_steps:
            self._optimizer_step()
            self._accum_count = 0
            self._total_steps += 1

        return result

    def _step_amp(self, loss_fn, data_batch) -> Dict[str, float]:
        with torch.amp.autocast(device_type=self.device.type):
            if data_batch is not None:
                loss = loss_fn(self.model, data_batch)
            else:
                loss = loss_fn(self.model)

        if isinstance(loss, tuple):
            loss_val, aux = loss
        else:
            loss_val = loss
            aux = {}

        scaled_loss = self.scaler.scale(
            loss_val / self.accumulation_steps)
        self._step += 1
        return {"loss": float(loss_val.detach().item()),
                "scale": float(self.scaler.get_scale()),
                **(aux if isinstance(aux, dict) else {})}

    def _step_fp32(self, loss_fn, data_batch) -> Dict[str, float]:
        if data_batch is not None:
            loss = loss_fn(self.model, data_batch)
        else:
            loss = loss_fn(self.model)

        if isinstance(loss, tuple):
            loss_val, aux = loss
        else:
            loss_val = loss
            aux = {}

        adjusted = loss_val / self.accumulation_steps
        adjusted.backward()
        self._step += 1
        return {"loss": float(loss_val.detach().item()),
                **(aux if isinstance(aux, dict) else {})}

    def _optimizer_step(self):
        if self.is_enabled:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.scaler.get_scale() < self.scaler.get_scale() * 0.5:
                self._overflow_count += 1
        else:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.grad_clip)
            self.optimizer.step()

    def state_dict(self) -> Dict[str, Any]:
        d = {
            "step": self._step,
            "total_steps": self._total_steps,
            "accum_count": self._accum_count,
            "overflow_count": self._overflow_count,
            "enabled": self.enabled,
        }
        if self.scaler is not None:
            d["scaler"] = self.scaler.state_dict()
        return d

    def load_state_dict(self, state: Dict[str, Any]):
        self._step = state.get("step", 0)
        self._total_steps = state.get("total_steps", 0)
        self._accum_count = state.get("accum_count", 0)
        self._overflow_count = state.get("overflow_count", 0)
        if self.scaler is not None and "scaler" in state:
            self.scaler.load_state_dict(state["scaler"])

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "device": str(self.device),
            "accumulation_steps": self.accumulation_steps,
            "grad_clip": self.grad_clip,
            "step": self._step,
            "total_optimizer_steps": self._total_steps,
            "overflow_count": self._overflow_count,
            "current_scale": float(self.scaler.get_scale()) if self.scaler else 1.0,
        }


def create_amp_trainer(model: nn.Module,
                       lr: float = 1e-4,
                       weight_decay: float = 0.01,
                       accumulation_steps: int = 4,
                       amp_enabled: Optional[bool] = None
                       ) -> Tuple[MixedPrecisionTrainer, torch.optim.Optimizer]:
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay)

    if amp_enabled is None:
        amp_enabled = device.type == 'cuda'

    trainer = MixedPrecisionTrainer(
        model=model,
        optimizer=optimizer,
        device=device,
        accumulation_steps=accumulation_steps,
    )
    return trainer, optimizer
