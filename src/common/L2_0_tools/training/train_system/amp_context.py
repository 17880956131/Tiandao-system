# -*- coding: utf-8 -*-
"""
混合精度训练上下文 — CPU/GPU 自适应 AMP

为天道训练系统提供统一的混合精度训练上下文管理。
自动检测设备类型，选择最优的 AMP 策略。

CPU 模式: 使用 bfloat16 (PyTorch 2.0+ 支持)
GPU 模式: 使用 float16 + GradScaler
"""
import logging
import torch
import torch.nn as nn
from typing import Any, Dict, Optional
from contextlib import contextmanager

_logger = logging.getLogger(__name__)


class AMPContext:
    """
    混合精度训练上下文。

    统一管理 autocast 和 GradScaler，支持 CPU/GPU 自适应。
    """

    def __init__(self, enabled: bool = True, device_type: Optional[str] = None):
        self.enabled = enabled
        if device_type is None:
            # [DeviceRole-P1 2026-08-18] 硬编码设备收口
            from common.L2_0_tools.hardware.device_role import resolve_device_default
            device_type = resolve_device_default(None, "training")
        self.device_type = device_type
        self._autocast_enabled = False

        # CPU 上 bfloat16 通常不会带来速度提升，但可以减少内存
        # 只有显式启用时才开启
        if self.device_type == "cpu":
            self._dtype = torch.bfloat16
            self._autocast_enabled = enabled
        else:
            self._dtype = torch.float16
            self._autocast_enabled = enabled

        self._scaler = None
        if self.device_type == "cuda" and enabled:
            self._scaler = torch.amp.GradScaler(device_type="cuda")

    @contextmanager
    def autocast(self):
        """AMP autocast 上下文"""
        if not self._autocast_enabled:
            yield
            return

        with torch.amp.autocast(device_type=self.device_type, dtype=self._dtype):
            yield

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        """缩放损失（GPU 模式）"""
        if self._scaler is not None:
            return self._scaler.scale(loss)
        return loss

    def step_optimizer(self, optimizer: torch.optim.Optimizer):
        """执行优化器步骤（含梯度缩放反操作）"""
        if self._scaler is not None:
            self._scaler.step(optimizer)
            self._scaler.update()
        else:
            optimizer.step()

    def unscale_gradients(self, optimizer: torch.optim.Optimizer):
        """反缩放梯度"""
        if self._scaler is not None:
            self._scaler.unscale_(optimizer)

    def state_dict(self) -> Dict[str, Any]:
        """保存状态"""
        return {
            "enabled": self.enabled,
            "device_type": self.device_type,
            "scaler": self._scaler.state_dict() if self._scaler else None,
        }

    def load_state_dict(self, state: Dict[str, Any]):
        """加载状态"""
        self.enabled = state.get("enabled", self.enabled)
        if self._scaler is not None and state.get("scaler"):
            self._scaler.load_state_dict(state["scaler"])

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        stats = {
            "enabled": self.enabled,
            "device_type": self.device_type,
            "dtype": str(self._dtype),
            "has_scaler": self._scaler is not None,
        }
        if self._scaler is not None:
            stats["scale"] = float(self._scaler.get_scale())
        return stats


@contextmanager
def amp_autocast(enabled: bool = True, device_type: Optional[str] = None):
    """
    简化的 AMP autocast 上下文管理器。

    Usage:
        with amp_autocast(enabled=True):
            output = model(input)
    """
    ctx = AMPContext(enabled=enabled, device_type=device_type)
    with ctx.autocast():
        yield ctx
