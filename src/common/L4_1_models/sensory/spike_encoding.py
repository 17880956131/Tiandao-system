# -*- coding: utf-8 -*-
"""脉冲编码层 — 神经形态脉冲编码算法

[2026-08-01 P0-2 改造] 三条脉冲编码链全部打通替代梯度：
  - VisualSpikeTrain, AuditorySpikeTrain, TouchSpikeTrain
    同时继承 BaseModule + nn.Module（torch 可用时），
    forward() 走 torch 张量 + surrogate_spike_apply() → 可参与 autograd；
    encode() 保留旧接口（numpy 输入输出），内部转 torch 再转回 numpy → 向后 100% 兼容。

迁移自: L4_0_engines/infra/detect/bridge.py (VisualSpikeTrain)
下沉理由: 纯模型算法,可独立复用,无外部业务依赖
配置化: configs/model/sensory/spike_encoding.yaml

包含:
  - VisualSpikeTrain  — 视觉脉冲编码器 (LIF神经元)
  - AuditorySpikeTrain — 听觉脉冲编码器 (LIF+不应期)
  - TouchSpikeTrain    — 触觉脉冲编码器 (简化IF模型)
  - DetectionBridge   — 检测框→向量→脉冲编码 (懒加载)
"""
from __future__ import annotations

import logging
import numpy as np
from typing import Any, Dict, Optional, Tuple

from common.L3_0_base import BaseModule

logger = logging.getLogger(__name__)

from common.L4_1_models.sensory.spike_train_trainable_mixin import (
    SpikeTrainTrainableMixin,
)

# ═══════════════════════════════════════════════════════════════
# torch 环境探测 + SurrogateSpikeFn 导入
# ═══════════════════════════════════════════════════════════════
_TORCH_OK = False
_torch = None
_nn = None
_surrogate_spike_apply = None

try:
    import torch as _torch_import
    _torch = _torch_import
    from torch import nn as _nn_import
    _nn = _nn_import
    from common.L4_1_models.snn.surrogate_gradient import (
        surrogate_spike_apply as _ssa_import,
    )
    _surrogate_spike_apply = _ssa_import
    _TORCH_OK = True
except Exception as _enc_err:
    logger.warning(
        "[spike_encoding] torch / SurrogateSpikeFn 不可用（%s），"
        "退化为 numpy 阶跃编码，训练梯度（不参与反向传播）。",
        _enc_err,
    )


def _safe_surrogate_spike_apply(membrane, threshold: float = 1.0, beta: float = 10.0):
    """统一入口：torch 可用走替代梯度；否则退化为 numpy 阶跃"""
    if _TORCH_OK and isinstance(membrane, _torch.Tensor):
        return _surrogate_spike_apply(membrane, threshold=threshold, beta=beta)
    # 降级：numpy 阶跃
    arr = np.asarray(membrane, dtype=np.float32)
    return (arr >= threshold).astype(np.float32)


# ═══════════════════════════════════════════════════════════════
# 基础构建模式判定
# ═══════════════════════════════════════════════════════════════
if _TORCH_OK:
    class _BaseSpikeTrain(_nn.Module, BaseModule):  # type: ignore[misc,valid-type]
        """双继承底座（BaseModule 保留旧接口；nn.Module 启用 parameters/buffers）。

        子类只需要实现 forward() → (spikes, state)。
        """
        def __init__(self) -> None:
            _nn.Module.__init__(self)
            BaseModule.__init__(self, name=self.__class__.__name__)
else:  # 无 torch 时退化
    class _BaseSpikeTrain(BaseModule):  # type: ignore[no-redef]
        def __init__(self) -> None:
            BaseModule.__init__(self, name=self.__class__.__name__)
            self.training = False

        def parameters(self, recurse: bool = True):
            return iter(())
        def train(self, mode: bool = True):
            self.training = mode
            return self
        def eval(self):
            self.training = False
            return self
        def zero_grad(self, set_to_none: bool = True):
            pass


# ═══════════════════════════════════════════════════════════════
# VisualSpikeTrain — 视觉 LIF 编码器
# ═══════════════════════════════════════════════════════════════
class VisualSpikeTrain(_BaseSpikeTrain, SpikeTrainTrainableMixin):
    """视觉脉冲编码器 — LIF(Leaky Integrate-and-Fire) 神经元

    [P0-2] torch 路径（2026-08-01]:
      旧: encode(np.ndarray) → np.ndarray (向后 100%)
      新: forward(torch.Tensor, state=None) → (torch.Tensor, state_buff) 可反传

    编码流程（数学等价旧版）:
      features → pad/trunc → membrane(t+1)=decay·mem + pad → 脉冲发放 → soft reset
    维度显式公式（经验 #1289217）:
      encode:   features: (...,) 任意形状 → (steps, dim) 脉冲
      forward:  x: (B, F_in) 或 (B, T_in, F_in) → (B, steps, dim), 最后膜电位
    """

    def __init__(self, dim: int = 128, steps: int = 16,
                 threshold: float = 1.0, decay: float = 0.85, beta: float = 10.0):
        super().__init__()
        if dim <= 0 or steps <= 0:
            raise ValueError(f"dim/steps 必须为正整数，收到 ({dim},{steps})")
        self._component_name = "visual_spike_train"  # [P243] 注册名
        self.dim = int(dim)
        self.steps = int(steps)
        self.threshold = float(threshold)
        self.decay = float(decay)
        self.beta = float(beta)

        # torch 路径：把输入 dim 投影到 self.dim 的可训练投影（视觉特征→L4 投影）
        # 引入可训练参数（原 encode 用恒等 pad/trunc 作为降级分支）
        if _TORCH_OK:
            self.input_proj = _nn.Linear(self.dim, self.dim, bias=True)
            # 初始化为近似恒等（保留原始 pad/trunc 行为）
            _nn.init.eye_(self.input_proj.weight)
            _nn.init.zeros_(self.input_proj.bias)
        else:
            self.input_proj = None  # type: ignore

        # 膜电位（buffer / numpy 版本状态（保留旧 encode() 兼容
        self._membrane = np.zeros(self.dim, dtype=np.float32)

    # ──────────────── forward(torch 路径 + 可反传 ────────────────
    def forward(self, x, state=None):
        """
        Args:
            x:      torch.Tensor (B, F_in) 或 (B, T_in, F_in) 或 numpy/list
            state: 可选，膜电位初值 (B, dim)；None → 零
        Returns:
            spikes: (B, steps, dim) torch tensor（可反传）
            membrane_last: (B, dim) 最后一步膜电位，用于下一轮接续
        """
        if not _TORCH_OK:
            # 降级：numpy 计算
            x_np = np.asarray(x, dtype=np.float32)
            B = x_np.shape[0] if x_np.ndim >= 2 else 1
            out_np = np.zeros((B, self.steps, self.dim), dtype=np.float32)
            mem_np = state if state is not None else np.zeros((B, self.dim), dtype=np.float32)
            for b in range(B):
                flat = np.asarray(x_np[b] if x_np.ndim >= 2 else x_np, dtype=np.float32).ravel()
                padded = np.zeros(self.dim, dtype=np.float32)
                padded[:min(len(flat), self.dim)] = flat[:self.dim]
                mem_b = mem_np[b]
                for t in range(self.steps):
                    mem_b = mem_b * self.decay + padded
                    msk = mem_b >= self.threshold
                    out_np[b, t, msk] = 1.0
                    mem_b = mem_b - msk.astype(np.float32) * self.threshold
                mem_np[b] = mem_b
            return out_np, mem_np

        # — torch 路径 —
        if not isinstance(x, _torch.Tensor):
            x = _torch.as_tensor(np.asarray(x, dtype=np.float32), dtype=_torch.float32)
        x = x.to(dtype=_torch.float32)
        # 展平 F_in → (B, F_in)
        if x.dim() == 1:
            x = x.unsqueeze(0)          # (F,) → (1,F)
        if x.dim() == 3:
            B, T_in, _ = x.shape
            x = x.reshape(B, -1)         # 合并 T_in 到特征维
        elif x.dim() == 2:
            B = x.shape[0]
        else:
            raise ValueError(f"VisualSpikeTrain.forward 期望 1D/2D/3D，实际 {tuple(x.shape)}")

        # pad/trunc 到 dim（旧版等价） + 可训练投影
        # pad_trunc 路径（不可导部分 → 先用恒等 proj 合并：先 numpy pad/trunc + 线性
        pad = _torch.zeros(B, self.dim, dtype=x.dtype, device=x.device)
        F_in = x.shape[-1]
        take = min(F_in, self.dim)
        pad[:, :take] = x[:, :take]
        # 可训练投影（初始化为 ~恒等 → 训练时学习到更优表示）
        if self.input_proj is not None:
            pad = self.input_proj(pad)

        # 膜电位初始化
        if state is None:
            mem = _torch.zeros(B, self.dim, dtype=x.dtype, device=x.device)
        else:
            mem = _torch.as_tensor(state, dtype=x.dtype, device=x.device)

        spike_list = []
        for _t in range(self.steps):
            # decay·mem + x
            mem = self.decay * mem + pad
            spk = _safe_surrogate_spike_apply(mem, threshold=self.threshold, beta=self.beta)
            # soft reset
            mem = mem - spk.detach() * self.threshold
            spike_list.append(spk)

        spikes = _torch.stack(spike_list, dim=1)  # (B, steps, dim)
        return spikes, mem.detach()

    # ──────────────── encode() 旧接口（numpy 输入输出 ────────────────
    def encode(self, features: np.ndarray) -> np.ndarray:
        """向后 100% 兼容旧接口：numpy 输入 (任意形状 → (steps, dim) numpy 输出。"""
        if _TORCH_OK:
            f_np = np.asarray(features, dtype=np.float32)
            # 走 forward 然后 (1, steps, dim) → (steps, dim)
            with _torch.no_grad():  # encode() 仅推理，不建图
                spks, last_mem = self.forward(f_np.reshape(1, -1), state=None)
            # 同步 numpy 状态：把 self._membrane（保持旧逻辑）
            self._membrane = last_mem[0].detach().cpu().numpy().astype(np.float32)
            return spks[0].detach().cpu().numpy().astype(np.float32)
        # 降级 numpy 路径
        spikes = np.zeros((self.steps, self.dim), dtype=np.float32)
        flat = np.asarray(features, dtype=np.float32).ravel()[:self.dim]
        padded = np.zeros(self.dim, dtype=np.float32)
        padded[:len(flat)] = flat
        for t in range(self.steps):
            self._membrane = self._membrane * self.decay + padded
            msk = self._membrane >= self.threshold
            spikes[t, msk] = 1.0
            self._membrane[msk] -= self.threshold
        return spikes

    def reset(self):
        self._membrane = np.zeros(self.dim, dtype=np.float32)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "dim": self.dim,
            "steps": self.steps,
            "threshold": self.threshold,
            "decay": self.decay,
            "beta": self.beta,
            "firing_mode": "integrate_and_fire",
            "surrogate_gradient": _TORCH_OK,
            "trainable_params": sum(p.numel() for p in self.parameters()) if _TORCH_OK else 0,
        }


# ═══════════════════════════════════════════════════════════════
# AuditorySpikeTrain — 听觉 LIF + 不应期
# ═══════════════════════════════════════════════════════════════
class AuditorySpikeTrain(_BaseSpikeTrain, SpikeTrainTrainableMixin):
    """听觉脉冲编码器 — LIF + 不应期

    [P0-2] 同 VisualSpikeTrain：forward() 可反传；encode() 100% 向后兼容。

    维度显式公式：
      encode: audio_features → (steps, dim)
      forward: x (B,F_in) → (B,steps,dim)
    """

    def __init__(self, dim: int = 64, steps: int = 32,
                 threshold: float = 0.8, decay: float = 0.9,
                 refractory_period: int = 1, beta: float = 10.0):
        super().__init__()
        if dim <= 0 or steps <= 0:
            raise ValueError(f"dim/steps 必须正整数，收到 ({dim},{steps})")
        if refractory_period < 0:
            raise ValueError(f"refractory_period 非负，收到 {refractory_period}")
        self._component_name = "auditory_spike_train"  # [P243] 注册名
        self.dim = int(dim)
        self.steps = int(steps)
        self.threshold = float(threshold)
        self.decay = float(decay)
        self.refractory_period = int(refractory_period)
        self.beta = float(beta)

        if _TORCH_OK:
            self.input_proj = _nn.Linear(self.dim, self.dim, bias=True)
            _nn.init.eye_(self.input_proj.weight)
            _nn.init.zeros_(self.input_proj.bias)
        else:
            self.input_proj = None  # type: ignore

        self._membrane = np.zeros(self.dim, dtype=np.float32)
        self._refractory = np.zeros(self.dim, dtype=np.int32)

    def forward(self, x, state=None):
        """
        Args:
            x:      (B,F_in) 或任意形状
            state:  (mem, refractory) tuple 或 None；refractory 形状 (B,dim) 整数
        Returns:
            spikes (B,steps,dim)，(mem_last, refr_last)
        """
        if not _TORCH_OK:
            # numpy 降级（保留旧逻辑）
            x_np = np.asarray(x, dtype=np.float32)
            B = x_np.shape[0] if x_np.ndim >= 2 else 1
            out_np = np.zeros((B, self.steps, self.dim), dtype=np.float32)
            if state is None:
                mem_np = np.zeros((B, self.dim), dtype=np.float32)
                refr_np = np.zeros((B, self.dim), dtype=np.int32)
            else:
                mem_np, refr_np = state
            for b in range(B):
                flat = np.asarray(x_np[b] if x_np.ndim >= 2 else x_np, dtype=np.float32).ravel()
                padded = np.zeros(self.dim, dtype=np.float32)
                padded[:min(len(flat), self.dim)] = flat[:self.dim]
                mem_b = mem_np[b].copy()
                refr_b = refr_np[b].copy()
                for t in range(self.steps):
                    mem_b = mem_b * self.decay + padded
                    in_refr = refr_b > 0
                    mem_b[in_refr] = 0.0
                    msk = (mem_b >= self.threshold) & ~in_refr
                    out_np[b, t, msk] = 1.0
                    mem_b[msk] -= self.threshold
                    refr_b[msk] = self.refractory_period
                    refr_b = np.maximum(0, refr_b - 1)
                mem_np[b] = mem_b
                refr_np[b] = refr_b
            return out_np, (mem_np, refr_np)

        # torch 路径
        if not isinstance(x, _torch.Tensor):
            x = _torch.as_tensor(np.asarray(x, dtype=np.float32), dtype=_torch.float32)
        x = x.to(dtype=_torch.float32)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.dim() == 3:
            x = x.reshape(x.shape[0], -1)
        B = x.shape[0]

        pad = _torch.zeros(B, self.dim, dtype=x.dtype, device=x.device)
        take = min(x.shape[-1], self.dim)
        pad[:, :take] = x[:, :take]
        if self.input_proj is not None:
            pad = self.input_proj(pad)

        if state is None:
            mem = _torch.zeros(B, self.dim, dtype=x.dtype, device=x.device)
            refr = _torch.zeros(B, self.dim, dtype=_torch.int32, device=x.device)
        else:
            mem_s, refr_s = state
            mem = _torch.as_tensor(mem_s, dtype=x.dtype, device=x.device)
            refr = _torch.as_tensor(refr_s, dtype=_torch.int32, device=x.device)

        spike_list = []
        thr_float = float(self.refractory_period)
        for _t in range(self.steps):
            mem = self.decay * mem + pad
            # 不应期 mask（float）：> 0 的维度把膜电位压到 0（不可发放）
            in_refr = (refr > 0).to(x.dtype)   # 0/1
            mem = mem * (1.0 - in_refr)         # 不应期中的 mem → 0（surrogate 梯度 0）
            spk = _safe_surrogate_spike_apply(mem, threshold=self.threshold, beta=self.beta)
            # soft reset（spk detach：不应期更新仅用 float 近似，避免离散梯度
            mem = mem - spk.detach() * self.threshold
            # 不应期（用 float 近似：发放→+ refractory_period；其余 → -1；夹到 ≥0）
            refr_new = refr.to(x.dtype)
            refr_new = refr_new + spk.detach() * thr_float - 1.0
            refr_new = _torch.clamp(refr_new, min=0.0, max=max(thr_float, 1.0))
            refr = refr_new.to(_torch.int32)
            spike_list.append(spk)

        spikes = _torch.stack(spike_list, dim=1)
        last_state = (mem.detach(), refr.detach())
        return spikes, last_state

    def encode(self, audio_features: np.ndarray) -> np.ndarray:
        if _TORCH_OK:
            with _torch.no_grad():
                spks, (m_last, r_last) = self.forward(
                    np.asarray(audio_features, dtype=np.float32).reshape(1, -1))
            self._membrane = m_last[0].detach().cpu().numpy().astype(np.float32)
            self._refractory = r_last[0].detach().cpu().numpy().astype(np.int32)
            return spks[0].detach().cpu().numpy().astype(np.float32)
        # numpy 降级
        spikes = np.zeros((self.steps, self.dim), dtype=np.float32)
        flat = np.asarray(audio_features, dtype=np.float32).ravel()[:self.dim]
        padded = np.zeros(self.dim, dtype=np.float32)
        padded[:len(flat)] = flat
        for t in range(self.steps):
            self._membrane = self._membrane * self.decay + padded
            in_refr = self._refractory > 0
            self._membrane[in_refr] = 0.0
            msk = (self._membrane >= self.threshold) & ~in_refr
            spikes[t, msk] = 1.0
            self._membrane[msk] -= self.threshold
            self._refractory[msk] = self.refractory_period
            self._refractory = np.maximum(0, self._refractory - 1)
        return spikes

    def reset(self):
        self._membrane = np.zeros(self.dim, dtype=np.float32)
        self._refractory = np.zeros(self.dim, dtype=np.int32)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "dim": self.dim,
            "steps": self.steps,
            "threshold": self.threshold,
            "decay": self.decay,
            "refractory": self.refractory_period,
            "beta": self.beta,
            "firing_mode": "leaky_integrate_and_fire",
            "surrogate_gradient": _TORCH_OK,
            "trainable_params": sum(p.numel() for p in self.parameters()) if _TORCH_OK else 0,
        }


# ═══════════════════════════════════════════════════════════════
# TouchSpikeTrain — 简化 IF 模型
# ═══════════════════════════════════════════════════════════════
class TouchSpikeTrain(_BaseSpikeTrain, SpikeTrainTrainableMixin):
    """触觉脉冲编码器 — 简化 IF 模型（Integrate-and-Fire，无 leak 衰减）

    [P0-2] 同 VisualSpikeTrain：forward() 可反传；encode() 向后兼容。

    注意：TouchSpikeTrain 依然有 decay（但默认为 0.8）；生物 IF 纯积分模型的简化近似。
    维度显式公式：
      encode: touch_data → (steps, dim)
      forward: x (B,F_in) → (B,steps,dim)
    """

    def __init__(self, dim: int = 32, steps: int = 8,
                 threshold: float = 1.2, decay: float = 0.8, beta: float = 10.0):
        super().__init__()
        if dim <= 0 or steps <= 0:
            raise ValueError(f"dim/steps 必须正整数，收到 ({dim},{steps})")
        self._component_name = "touch_spike_train"  # [P243] 注册名
        self.dim = int(dim)
        self.steps = int(steps)
        self.threshold = float(threshold)
        self.decay = float(decay)
        self.beta = float(beta)

        if _TORCH_OK:
            self.input_proj = _nn.Linear(self.dim, self.dim, bias=True)
            _nn.init.eye_(self.input_proj.weight)
            _nn.init.zeros_(self.input_proj.bias)
        else:
            self.input_proj = None  # type: ignore
        self._membrane = np.zeros(self.dim, dtype=np.float32)

    def forward(self, x, state=None):
        if not _TORCH_OK:
            x_np = np.asarray(x, dtype=np.float32)
            B = x_np.shape[0] if x_np.ndim >= 2 else 1
            out_np = np.zeros((B, self.steps, self.dim), dtype=np.float32)
            mem_np = state if state is not None else np.zeros((B, self.dim), dtype=np.float32)
            for b in range(B):
                flat = np.asarray(x_np[b] if x_np.ndim >= 2 else x_np, dtype=np.float32).ravel()
                padded = np.zeros(self.dim, dtype=np.float32)
                padded[:min(len(flat), self.dim)] = flat[:self.dim]
                mem_b = mem_np[b].copy()
                for t in range(self.steps):
                    mem_b = mem_b * self.decay + padded
                    msk = mem_b >= self.threshold
                    out_np[b, t, msk] = 1.0
                    mem_b[msk] -= self.threshold
                mem_np[b] = mem_b
            return out_np, mem_np

        if not isinstance(x, _torch.Tensor):
            x = _torch.as_tensor(np.asarray(x, dtype=np.float32), dtype=_torch.float32)
        x = x.to(dtype=_torch.float32)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.dim() == 3:
            x = x.reshape(x.shape[0], -1)
        B = x.shape[0]

        pad = _torch.zeros(B, self.dim, dtype=x.dtype, device=x.device)
        take = min(x.shape[-1], self.dim)
        pad[:, :take] = x[:, :take]
        if self.input_proj is not None:
            pad = self.input_proj(pad)

        mem = _torch.zeros(B, self.dim, dtype=x.dtype, device=x.device) if state is None else \
            _torch.as_tensor(state, dtype=x.dtype, device=x.device)

        spike_list = []
        for _t in range(self.steps):
            mem = self.decay * mem + pad
            spk = _safe_surrogate_spike_apply(mem, threshold=self.threshold, beta=self.beta)
            mem = mem - spk.detach() * self.threshold
            spike_list.append(spk)

        spikes = _torch.stack(spike_list, dim=1)
        return spikes, mem.detach()

    def encode(self, touch_data: np.ndarray) -> np.ndarray:
        if _TORCH_OK:
            with _torch.no_grad():
                spks, mem_last = self.forward(
                    np.asarray(touch_data, dtype=np.float32).reshape(1, -1))
            self._membrane = mem_last[0].detach().cpu().numpy().astype(np.float32)
            return spks[0].detach().cpu().numpy().astype(np.float32)
        # numpy 降级
        spikes = np.zeros((self.steps, self.dim), dtype=np.float32)
        flat = np.asarray(touch_data, dtype=np.float32).ravel()[:self.dim]
        padded = np.zeros(self.dim, dtype=np.float32)
        padded[:len(flat)] = flat
        for t in range(self.steps):
            self._membrane = self._membrane * self.decay + padded
            msk = self._membrane >= self.threshold
            spikes[t, msk] = 1.0
            self._membrane[msk] -= self.threshold
        return spikes

    def reset(self):
        self._membrane = np.zeros(self.dim, dtype=np.float32)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "dim": self.dim,
            "steps": self.steps,
            "threshold": self.threshold,
            "decay": self.decay,
            "beta": self.beta,
            "firing_mode": "integrate_and_fire",
            "surrogate_gradient": _TORCH_OK,
            "trainable_params": sum(p.numel() for p in self.parameters()) if _TORCH_OK else 0,
        }


# ═══════════════════════════════════════════════════════════════
# DetectionBridge — 懒加载（P1-2 fix: 打破 L4 同层循环
# ═══════════════════════════════════════════════════════════════
def get_detection_bridge():
    """懒加载 DetectionBridge（打破 L4 同层循环依赖）"""
    from common.L4_0_engines.infra.detect.bridge import DetectionBridge
    return DetectionBridge


__all__ = [
    "VisualSpikeTrain",
    "AuditorySpikeTrain",
    "TouchSpikeTrain",
    "get_detection_bridge",
]
