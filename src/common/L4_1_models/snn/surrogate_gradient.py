# -*- coding: utf-8 -*-
"""感知脉冲替代梯度核心 — SNN 反向传播的数学底座

[2026-08-01 P0-1 新增] 实现 Surrogate Gradient 替代梯度算法，
解决 Heaviside 阶跃函数（脉冲发放）几乎处处导数为 0 导致 autograd 断流的问题。

核心公式（经典 Fast Sigmoid 近似）：
    forward:  spike = Θ(membrane − threshold)                 # 阶跃（不可导）
    backward: d(spike)/d(membrane)
                = σ(β·ΔV) · (1 − σ(β·ΔV)) · β                # sigmoid 导数近似
                    其中 ΔV = membrane − threshold，β 默认 10.0

出口（3 层 API，按调用方需求选择）：
  1. 低层：SurrogateSpikeFn          ← torch.autograd.Function（最灵活）
  2. 中层：surrogate_spike_apply     ← 带 beta/threshold 参数 + 优雅降级
  3. 高层：SurrogateLIF(nn.Module)   ← 标准 LIF 层，膜电位累积 + 脉冲发放 + reset

优雅降级（硬约束 L8 / L16：替代梯度不可用时不 crash 整体）：
  - torch.autograd.Function 不可用 → 退化为阶跃直通（脉冲=阶跃，梯度=0），不反向传播
  - torch 整个不可用 → 退化为 pure numpy 阶跃函数（用于推理路径）
  - 降级路径均打印 WARNING 日志，标注具体失败原因（不是静默 skip）
"""

from __future__ import annotations

import logging
import math
from typing import Optional, Tuple, Any

logger = logging.getLogger(__name__)

# ────────────────────────────────────────────────────────────────
# 环境探测：torch 是否可用
# ────────────────────────────────────────────────────────────────
_TORCH_OK = False
_torch = None  # type: ignore
try:
    import torch as _torch_import  # type: ignore
    _torch = _torch_import
    _TORCH_OK = True
except Exception as _torch_err:  # pragma: no cover - 降级路径
    logger.warning(
        "[surrogate_gradient] torch 不可用（%s），"
        "退化为 numpy 阶跃函数，仅用于推理路径，不参与反向传播。",
        _torch_err,
    )


# ────────────────────────────────────────────────────────────────
# 降级路径 1：pure numpy 阶跃（torch 完全缺失时使用）
# ────────────────────────────────────────────────────────────────
def _numpy_spike_step(membrane: Any, threshold: float = 1.0) -> Any:
    """纯 numpy 阶跃函数（优雅降级，推理路径安全）。"""
    import numpy as np
    arr = np.asarray(membrane, dtype=np.float32)
    return (arr >= threshold).astype(np.float32)


# ────────────────────────────────────────────────────────────────
# P0-1 核心：SurrogateSpikeFn — torch.autograd.Function
# ────────────────────────────────────────────────────────────────
if _TORCH_OK:
    class SurrogateSpikeFn(_torch.autograd.Function):
        """替代梯度脉冲发放函数 — 全局唯一的脉冲发放进入 autograd 的入口。

        签名:
            forward(ctx, membrane, threshold=1.0, beta=10.0) -> spike

        参数:
            membrane:   (...,) 膜电位张量（或任何形状）
            threshold:  float, 发放阈值（标量，不可导）
            beta:       float, sigmoid 陡度（标量，不可导）；越大越接近阶跃，但梯度越窄

        返回:
            spike:      (...,) 0/1 浮点脉冲张量，dtype=membrane.dtype

        梯度回传（仅对 membrane）：
            g = σ(β·ΔV)·(1−σ(β·ΔV))·β （ΔV = membrane − threshold）
        """

        @staticmethod
        def forward(  # type: ignore[override]
            ctx,
            membrane: "_torch.Tensor",
            threshold: float = 1.0,
            beta: float = 10.0,
        ) -> "_torch.Tensor":
            # 保存 backward 需要的 ΔV = membrane − threshold
            delta_v = membrane - float(threshold)
            ctx.save_for_backward(delta_v.detach())
            ctx.beta = float(beta)
            # 阶跃：Θ(ΔV)
            spike = (delta_v >= 0.0).to(membrane.dtype)
            return spike

        @staticmethod
        def backward(ctx, grad_output: "_torch.Tensor") -> Tuple[Optional["_torch.Tensor"], None, None]:  # type: ignore[override]
            (delta_v,) = ctx.saved_tensors
            beta = getattr(ctx, "beta", 10.0)
            # sigmoid(β·ΔV) · (1 − sigmoid(β·ΔV)) · β   —— 梯度近似
            scaled = delta_v * beta
            # 数值稳定：避免 exp 溢出（scaled 过大时用 piecewise 近似）
            with _torch.no_grad():
                sig = _torch.sigmoid(scaled)
            surrogate = sig * (1.0 - sig) * beta
            # 链式回传
            grad_membrane = grad_output * surrogate
            return grad_membrane, None, None  # threshold/beta 标量不回传

    # 短别名，便于 apply
    _spike_apply = SurrogateSpikeFn.apply

else:  # pragma: no cover - 降级路径
    SurrogateSpikeFn = None  # type: ignore

    def _spike_apply(membrane, threshold=1.0, beta=10.0):  # type: ignore[misc]
        logger.warning(
            "[surrogate_gradient] SurrogateSpikeFn 不可用（torch 缺失），"
            "退化为 numpy 阶跃，无梯度。",
        )
        return _numpy_spike_step(membrane, float(threshold))


# ────────────────────────────────────────────────────────────────
# 中层 API：surrogate_spike_apply — 参数校验 + 优雅降级
# ────────────────────────────────────────────────────────────────
def surrogate_spike_apply(
    membrane,
    threshold: float = 1.0,
    beta: float = 10.0,
    allow_fallback: bool = True,
):
    """中层 API：替代梯度脉冲发放 + 健壮参数校验 + 优雅降级。

    典型调用（SNN / 感知编码层统一使用）：
        spikes = surrogate_spike_apply(membrane, threshold=1.0, beta=10.0)

    Args:
        membrane:        torch.Tensor（requires_grad 可开启）或 numpy.ndarray 或 list
        threshold:       发放阈值（> 0 正数校验）
        beta:            sigmoid 陡度（正数校验，经验：5 宽 ~ 20 窄）
        allow_fallback:  True → 失败走 numpy 降级；False → 失败直接抛错

    Returns:
        与 membrane 同形状的 0/1 脉冲张量（torch 时为 tensor，否则 numpy）
    """
    # 参数校验（正数约束）
    if threshold <= 0:
        raise ValueError(f"threshold 必须为正数，收到 {threshold}")
    if beta <= 0:
        raise ValueError(f"beta 必须为正数，收到 {beta}")

    # 路径 1：torch 可用 + 输入为 torch.Tensor → 走 SurrogateSpikeFn
    if _TORCH_OK and isinstance(membrane, _torch.Tensor):
        try:
            return _spike_apply(membrane, float(threshold), float(beta))
        except Exception as _e:
            if allow_fallback:
                logger.warning(
                    "[surrogate_gradient] SurrogateSpikeFn 执行失败（%s），"
                    "退化为 torch 阶跃直通（梯度=0）。", _e,
                )
                return ((membrane - float(threshold)) >= 0.0).to(membrane.dtype)
            raise

    # 路径 2：torch 不可用 或 输入非 tensor → 纯 numpy 阶跃
    if allow_fallback:
        return _numpy_spike_step(membrane, float(threshold))
    raise RuntimeError(
        "surrogate_spike_apply: torch 不可用且 allow_fallback=False；"
        "需安装 torch 或设置 allow_fallback=True 使用 numpy 降级路径。"
    )


# ────────────────────────────────────────────────────────────────
# 高层 API：SurrogateLIF — 标准 LIF 层（nn.Module，给 P0-2 / P0-3 直接用）
# ────────────────────────────────────────────────────────────────
if _TORCH_OK:
    from torch import nn as _nn

    class SurrogateLIF(_nn.Module):
        """标准替代梯度 LIF 层 — 可直接堆叠的 nn.Module。

        状态转移（每 step，dim=-1 为时间维或直接在 forward 外部循环多步）：
            membrane[t+1] = decay · membrane[t] + input · gain  +  reset_mask·(−threshold·refr)
            spike[t+1]    = surrogate_spike_apply(membrane[t+1], threshold, beta)
            reset_mask    = spike[t+1]（软 reset：−spike·threshold；hard reset 改为 reset_zero）

        维度注释（显式公式，遵守经验 #1289217）：
            input:    (batch, in_features)   或 (batch, time_steps, in_features)
            output:   (batch, out_features)  或 (batch, time_steps, out_features)
            若有时间维：沿 dim=1 逐步推进，membrane 持久化
        """

        def __init__(
            self,
            in_features: int,
            out_features: int,
            *,
            threshold: float = 1.0,
            decay: float = 0.8,
            beta: float = 10.0,
            gain: float = 1.0,
            reset_mode: str = "soft",   # "soft" / "zero"
            bias: bool = True,
        ) -> None:
            super().__init__()
            if in_features <= 0 or out_features <= 0:
                raise ValueError(f"in/out features 必须为正整数，收到 ({in_features},{out_features})")
            if not (0.0 < decay <= 1.0):
                raise ValueError(f"decay 必须在 (0, 1]，收到 {decay}")
            if reset_mode not in ("soft", "zero"):
                raise ValueError(f"reset_mode 必须 'soft' 或 'zero'，收到 {reset_mode}")

            # 可训练参数
            self.proj = _nn.Linear(in_features, out_features, bias=bias)
            # 膜电位衰减（可训练或固定；此处默认固定，与生物 LIF 一致）
            self.decay = float(decay)
            self.gain = float(gain)
            self.threshold = float(threshold)
            self.beta = float(beta)
            self.reset_mode = reset_mode
            self.in_features = in_features
            self.out_features = out_features

        def forward(self, x, state=None):
            """
            Args:
                x:      (B, F_in) 单步 或 (B, T, F_in) 时间序列
                state:  可选，外部传入的膜电位 (B, F_out)；None → 零初始化
            Returns:
                spikes: (B, F_out) 或 (B, T, F_out)
                membrane: 最后一步膜电位 (B, F_out)，供下一轮接续
            """
            # 显式维度
            if x.dim() == 2:
                B, F_in = x.shape
                T = 1
                x_3d = x.unsqueeze(1)  # (B, 1, F_in)
            elif x.dim() == 3:
                B, T, F_in = x.shape
                x_3d = x
            else:
                raise ValueError(f"SurrogateLIF.forward 期望 2D/3D 输入，实际 {tuple(x.shape)}")

            # 初始化 / 接收膜电位
            if state is None:
                mem = _torch.zeros(B, self.out_features, dtype=x.dtype, device=x.device)
            else:
                mem = state.to(dtype=x.dtype, device=x.device)

            spike_list = []
            for t in range(T):
                # 1) proj + 累积: 维度公式 — mem(B,F_out) += proj(x_t(B,F_in))(B,F_out)·gain
                mem = self.decay * mem + self.gain * self.proj(x_3d[:, t, :])
                # 2) 脉冲发放（替代梯度）
                spk = surrogate_spike_apply(mem, threshold=self.threshold, beta=self.beta)
                # 3) reset（soft：−spike·threshold   zero：mem ∗= (1−spike)）
                if self.reset_mode == "soft":
                    mem = mem - spk * self.threshold
                else:  # zero
                    mem = mem * (1.0 - spk)
                spike_list.append(spk)

            if T == 1:
                return spike_list[0], mem.detach()
            return _torch.stack(spike_list, dim=1), mem.detach()

        def extra_repr(self) -> str:
            return (
                f"in_features={self.in_features}, out_features={self.out_features}, "
                f"threshold={self.threshold}, decay={self.decay}, beta={self.beta}, "
                f"reset_mode={self.reset_mode}"
            )

else:  # pragma: no cover - 降级路径
    class SurrogateLIF:  # type: ignore[no-redef]
        """优雅降级占位类 — torch 不可用时仅实例化 + 推理不 crash。"""

        def __init__(self, *args, **kwargs):
            logger.warning(
                "[surrogate_gradient] SurrogateLIF 降级占位：torch 缺失，"
                "所有 forward 调用返回 (zeros, zeros) 且不训练。"
            )
            self.in_features = kwargs.get("in_features", 0)
            self.out_features = kwargs.get("out_features", 0)
            self.threshold = kwargs.get("threshold", 1.0)
            self.decay = kwargs.get("decay", 0.8)

        def forward(self, x, state=None):
            import numpy as np
            x_arr = np.asarray(x, dtype=np.float32)
            if x_arr.ndim == 2:
                B = x_arr.shape[0]
            elif x_arr.ndim == 3:
                B, T, _ = x_arr.shape
            else:
                B, T = 1, 1
            out = np.zeros((B, self.out_features), dtype=np.float32)
            if x_arr.ndim == 3:
                out = np.zeros((B, T, self.out_features), dtype=np.float32)
            mem = np.zeros((B, self.out_features), dtype=np.float32)
            return out, mem

        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)


# ────────────────────────────────────────────────────────────────
# 兼容性导出（保持与 orchestrator.get_surrogate_gradient 旧名互通，避免 L37）
# ────────────────────────────────────────────────────────────────
def get_surrogate_gradient(membrane, threshold=1.0, beta=10.0):
    """兼容旧接口：返回替代梯度值（纯 numpy）— 与 orchestrator.get_surrogate_gradient 同签名。

    注意：此函数**不接入 autograd**，仅返回数值近似梯度。训练请用 SurrogateSpikeFn / SurrogateLIF。
    """
    import numpy as np
    m = np.asarray(membrane, dtype=np.float64)
    dv = m - float(threshold)
    scaled = dv * float(beta)
    # sigmoid 近似（sigmoid(x)*(1-sigmoid(x)) = 1/(4 cosh²(x/2))，此处直接算）
    s = 1.0 / (1.0 + np.exp(-scaled))
    return s * (1.0 - s) * float(beta)


__all__ = [
    "SurrogateSpikeFn",
    "SurrogateLIF",
    "surrogate_spike_apply",
    "get_surrogate_gradient",
]
