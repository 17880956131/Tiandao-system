# -*- coding: utf-8 -*-
"""
LIF（Leaky Integrate-and-Fire）神经元基类

统一7个LIF神经元变体的共同接口：
- 膜电位衰减、阈值比较、脉冲发射、发射后重置
- 膜电位查询与脉冲计数统计
- 可训练参数（threshold/decay/reset_value 为 nn.Parameter）

所有具体 LIF 神经元变体应继承本基类，只实现 forward 中的差异化逻辑。

v2.0 (2026-07-23): 从 BaseModule 改为 (nn.Module, BaseModule) 多重继承，
    使 threshold/decay/reset_value 成为可训练的 nn.Parameter，
    支持 PyTorch 优化器注册和 .to(device) 自动迁移。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from common.L3_0_base import BaseModule


class BaseLIFNeuron(nn.Module, BaseModule):
    """LIF 神经元基类 — 统一7个变体的共同接口

    提供：
    - 膜电位（membrane_potential）状态管理
    - 可训练参数：threshold（阈值）、decay（衰减）、reset_value（重置值）
    - 累计脉冲计数（spike_count）
    - PyTorch 优化器兼容：.parameters() / .to(device) / .train() / .eval()

    子类必须实现：
    - forward(x): 生成脉冲并更新膜电位

    用法:
        class MyLIF(BaseLIFNeuron):
            def forward(self, x):
                # 差异化实现：衰减 + 积分 + 阈值比较 + 重置
                ...
                return spikes

        # 自动注册到优化器
        optimizer = torch.optim.Adam(model.parameters())
        model.to('cuda')  # 自动迁移所有参数
    """

    def __init__(
        self,
        input_dim: int,
        threshold: float = 1.0,
        decay: float = 0.9,
        reset_value: float = 0.0,
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        # 注意：nn.Module.__init__ 必须先调用（PyTorch 要求）
        nn.Module.__init__(self)
        BaseModule.__init__(self, name=name, config=config)

        self.input_dim = int(input_dim)

        # ── 可训练参数（nn.Parameter）─
        self.threshold = nn.Parameter(torch.tensor(float(threshold)))
        self.decay = nn.Parameter(torch.tensor(float(decay)))
        self.reset_value = nn.Parameter(torch.tensor(float(reset_value)))

        # 膜电位延迟到首次 forward 时初始化
        self._membrane_potential: Optional[torch.Tensor] = None
        self._spike_count: int = 0

    # ---- 抽象方法 ----
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """生成脉冲并更新膜电位 - 默认LIF实现

        标准LIF神经元动力学：
        1. 膜电位衰减：V = V * decay
        2. 膜电位积分：V = V + x
        3. 阈值比较：spike = (V >= threshold)
        4. 发射后重置：V = where(spike, reset_value, V)

        Args:
            x: 输入电流张量

        Returns:
            脉冲张量（0/1 二值），与输入形状相同
        """
        if self._membrane_potential is None:
            self._membrane_potential = torch.zeros_like(x)
        if self._membrane_potential.shape != x.shape:
            self._membrane_potential = torch.zeros_like(x)

        self._membrane_potential = self._membrane_potential * self.decay
        self._membrane_potential = self._membrane_potential + x
        spikes = (self._membrane_potential >= self.threshold).float()
        self._membrane_potential = torch.where(
            spikes > 0,
            torch.full_like(self._membrane_potential, self.reset_value.item()),
            self._membrane_potential
        )
        self._spike_count += int(spikes.sum().item())
        return spikes

    # ---- 状态管理 ----
    def reset(self) -> None:
        """重置膜电位和脉冲计数

        覆盖 BaseModule.reset，仅重置 LIF 相关状态，
        不重置模块统计信息（如需重置统计请单独调用）。
        """
        self._membrane_potential = None
        self._spike_count = 0

    def get_membrane_potential(self) -> torch.Tensor:
        """获取当前膜电位

        Returns:
            当前膜电位张量

        Raises:
            RuntimeError: 膜电位尚未初始化（未调用过 forward）
        """
        if self._membrane_potential is None:
            raise RuntimeError("膜电位尚未初始化，请先调用 forward")
        return self._membrane_potential

    def get_spike_count(self) -> int:
        """获取累计脉冲数

        Returns:
            自上次 reset 以来累计发射的脉冲总数
        """
        return self._spike_count

    @property
    def membrane_potential(self) -> Optional[torch.Tensor]:
        """当前膜电位（forward 前为 None）"""
        return self._membrane_potential

    def extra_repr(self) -> str:
        """nn.Module 标准方法：返回额外表示信息"""
        return (f"input_dim={self.input_dim}, threshold={self.threshold.item():.3f}, "
                f"decay={self.decay.item():.3f}, reset={self.reset_value.item():.3f}")


__all__ = ["BaseLIFNeuron"]
