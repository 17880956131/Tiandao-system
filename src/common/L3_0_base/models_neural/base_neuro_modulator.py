# -*- coding: utf-8 -*-
"""
神经调制基类（BioLinear 三重调制）
====================================================

P567 吸收自知乎 BioLinear 文章：
https://zhuanlan.zhihu.com/p/2091182902373520164

核心公式：
    W_eff[o,i] = W_base[o,i] * edge_speed[o,i] * beta[i] * gamma[o]

三重调制因子：
  - W_base        基础突触权重（无约束直接学习）
  - edge_speed    通道传导速度（softplus > 0）
  - beta[i]       突触前神经元酶活性（sigmoid in [0,1]）
  - gamma[o]      突触后神经元酶活性（sigmoid in [0,1]）

酶活性聚合：
  - S in [in_dim, enzyme_dim]   源酶 logits
  - D in [out_dim, enzyme_dim]  目标酶 logits
  - theta in [enzyme_dim]       酶类型聚合权重
  - beta = sigmoid(S @ theta)
  - gamma = sigmoid(D @ theta)

设计原则：
  1. 约束在前向路径（softplus/sigmoid），非初始化后 clamp
  2. 初始化用 randn*0.1 规避 sigmoid 饱和
  3. matmul 支持任意批次维度 [B,T,in] -> [B,T,out]
  4. register_module 注册子层，parameters() 完整收集
  5. 激活函数可热插拔（identity/relu/tanh/sigmoid）
  6. 偏置可选（bias_enabled 控制）
  7. 零回归兜底：enabled=false 退回普通 nn.Linear 前向

概念分级：C1 层基类（不是 C2 组件/C3 模块/C4 系统）
依赖方向：仅依赖 torch（L0 外部），无项目内部反向依赖

消费方（L5 声明）：
  - basal_ganglia.yaml     多巴胺门控（P568 已接入 state_encoder[0]）
  - amygdala_system.yaml   情绪调制（P569 已接入 _slow_path[0]）
  - thalamus.yaml          注意门控（P570 已接入 relay[0]）

创建时间：2026-10-09（P567）
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


logger = logging.getLogger(__name__)


class BaseNeuroModulator(nn.Module):
    """神经调制基类（BioLinear 三重调制）。

    输入: (B, *, in_dim)   任意批次维度
    输出: (B, *, out_dim)  调制后线性变换

    机制链（前向）：
      1. edge_speed = softplus(edge_speed_raw) + 1   # > 0 的通道传导
      2. beta  = sigmoid(S @ theta)                  # 突触前门控 [in]
      3. gamma = sigmoid(D @ theta)                  # 突触后门控 [out]
      4. W_eff = W_base * edge_speed * beta * gamma
      5. output = matmul(input, W_eff.T) + bias
      6. output = activation(output)

    用法：
        layer = BaseNeuroModulator(
            in_dim=64, out_dim=128, enzyme_dim=5,
            activation='identity', bias_enabled=True, enabled=True,
        )
        y = layer(x)  # x: (B, T, 64) -> y: (B, T, 128)
        stats = layer.get_modulation_stats()  # 训练监控

    零回归兜底：
        enabled=False 时退回普通 nn.Linear 前向，保证旧路径可用
    """

    # 激活函数名白名单
    _ACTIVATIONS = ('identity', 'relu', 'tanh', 'sigmoid')

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        enzyme_dim: int = 5,
        activation: str = 'identity',
        bias_enabled: bool = True,
        enabled: bool = True,
    ) -> None:
        super().__init__()

        # 参数校验
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError(
                f"in_dim/out_dim 必须 > 0，得到 in_dim={in_dim}, "
                f"out_dim={out_dim}"
            )
        if enzyme_dim <= 0:
            raise ValueError(
                f"enzyme_dim 必须 > 0，得到 {enzyme_dim}"
            )
        if activation.lower() not in self._ACTIVATIONS:
            raise ValueError(
                f"activation 必须是 {self._ACTIVATIONS} 之一，"
                f"得到 {activation}"
            )

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.enzyme_dim = enzyme_dim
        self._activation_name = activation.lower()
        self._bias_enabled = bias_enabled
        self.enabled = enabled

        # 基础权重（与 nn.Linear 默认初始化一致）
        self.W_base = nn.Parameter(
            torch.empty(out_dim, in_dim)
        )
        nn.init.kaiming_uniform_(self.W_base, a=math.sqrt(5))

        if self.enabled:
            # 通道传导 logits（softplus 后 > 0）
            self.edge_speed_raw = nn.Parameter(
                torch.randn(out_dim, in_dim) * 0.1
            )
            # 突触前酶活性 logits（sigmoid 后 in [0,1]）
            self.source_enzyme_logits = nn.Parameter(
                torch.randn(in_dim, enzyme_dim) * 0.1
            )
            # 突触后酶活性 logits（sigmoid 后 in [0,1]）
            self.dest_enzyme_logits = nn.Parameter(
                torch.randn(out_dim, enzyme_dim) * 0.1
            )
            # 酶类型聚合权重
            self.theta = nn.Parameter(
                torch.randn(enzyme_dim) * 0.1
            )
            logger.debug(
                "BaseNeuroModulator 启用三重调制："
                f"in={in_dim} out={out_dim} enzyme={enzyme_dim}"
            )
        else:
            logger.debug(
                "BaseNeuroModulator 禁用调制，退回普通 Linear 前向"
            )

        # 偏置（可选）
        if bias_enabled:
            self.bias = nn.Parameter(torch.zeros(out_dim))
        else:
            self.register_parameter('bias', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向：三重调制线性变换。

        参数：
            x: (B, *, in_dim)  任意批次维度
        返回：
            (B, *, out_dim) 调制后输出
        """
        if not self.enabled:
            # 零回归兜底：退回普通 Linear
            out = torch.matmul(x, self.W_base.T)
            if self._bias_enabled and self.bias is not None:
                out = out + self.bias
            return self._apply_activation(out)

        # 1. 通道传导（softplus > 0，+1 保证 >= 1）
        edge_speed = F.softplus(self.edge_speed_raw) + 1.0

        # 2. 突触前门控（sigmoid in [0,1]）
        beta = torch.sigmoid(
            torch.matmul(self.source_enzyme_logits, self.theta)
        )  # [in_dim]

        # 3. 突触后门控（sigmoid in [0,1]）
        gamma = torch.sigmoid(
            torch.matmul(self.dest_enzyme_logits, self.theta)
        )  # [out_dim]

        # 4. 有效权重：W * E * beta * gamma
        #    edge_speed/beta/gamma 广播到 [out, in]
        W_eff = (
            self.W_base
            * edge_speed
            * beta[None, :]      # 沿 out 维广播
            * gamma[:, None]     # 沿 in 维广播
        )  # [out_dim, in_dim]

        # 5. 线性变换（matmul 支持任意批次）
        out = torch.matmul(x, W_eff.T)  # (B,*,out)

        if self._bias_enabled and self.bias is not None:
            out = out + self.bias

        # 6. 激活函数
        return self._apply_activation(out)

    def _apply_activation(self, x: torch.Tensor) -> torch.Tensor:
        """应用激活函数（可热插拔）。"""
        name = self._activation_name
        if name == 'identity':
            return x
        if name == 'relu':
            return F.relu(x)
        if name == 'tanh':
            return torch.tanh(x)
        if name == 'sigmoid':
            return torch.sigmoid(x)
        return x  # 兜底

    def get_modulation_stats(self) -> Dict[str, Any]:
        """返回调制统计信息（供训练监控）。

        调用方：训练监控钩子、tensorboard 日志、调试断点。
        """
        if not self.enabled:
            return {
                'enabled': False,
                'in_dim': self.in_dim,
                'out_dim': self.out_dim,
            }

        with torch.no_grad():
            edge_speed = F.softplus(self.edge_speed_raw) + 1.0
            beta = torch.sigmoid(
                torch.matmul(self.source_enzyme_logits, self.theta)
            )
            gamma = torch.sigmoid(
                torch.matmul(self.dest_enzyme_logits, self.theta)
            )

        return {
            'enabled': True,
            'in_dim': self.in_dim,
            'out_dim': self.out_dim,
            'enzyme_dim': self.enzyme_dim,
            'activation': self._activation_name,
            'bias_enabled': self._bias_enabled,
            'edge_speed_mean': float(edge_speed.mean().item()),
            'edge_speed_std': float(edge_speed.std().item()),
            'edge_speed_min': float(edge_speed.min().item()),
            'edge_speed_max': float(edge_speed.max().item()),
            'beta_mean': float(beta.mean().item()),
            'beta_std': float(beta.std().item()),
            'beta_min': float(beta.min().item()),
            'beta_max': float(beta.max().item()),
            'gamma_mean': float(gamma.mean().item()),
            'gamma_std': float(gamma.std().item()),
            'gamma_min': float(gamma.min().item()),
            'gamma_max': float(gamma.max().item()),
            'theta': self.theta.detach().cpu().numpy().tolist(),
        }

    def extra_repr(self) -> str:
        """nn.Module 标准方法，repr 时显示核心参数。"""
        return (
            f"in_dim={self.in_dim}, out_dim={self.out_dim}, "
            f"enzyme_dim={self.enzyme_dim}, "
            f"activation={self._activation_name!r}, "
            f"bias_enabled={self._bias_enabled}, "
            f"enabled={self.enabled}"
        )


def create_neuro_modulator_from_config(
    config: Optional[Dict[str, Any]] = None,
) -> BaseNeuroModulator:
    """从配置字典创建 BaseNeuroModulator 实例。

    配置缺失时退回默认值 + 日志警告（不崩溃）。
    消费方：basal_ganglia/amygdala/thalamus 等脑区 yaml 加载入口。
    """
    if config is None:
        logger.warning(
            "BaseNeuroModulator 配置缺失，退回默认值："
            "in=64 out=128 enzyme=5 activation=identity bias=true"
        )
        return BaseNeuroModulator(
            in_dim=64, out_dim=128, enzyme_dim=5,
            activation='identity', bias_enabled=True, enabled=True,
        )

    try:
        return BaseNeuroModulator(
            in_dim=int(config.get('in_dim', 64)),
            out_dim=int(config.get('out_dim', 128)),
            enzyme_dim=int(config.get('enzyme_dim', 5)),
            activation=str(config.get('activation', 'identity')),
            bias_enabled=bool(config.get('bias_enabled', True)),
            enabled=bool(config.get('enabled', True)),
        )
    except (ValueError, TypeError) as e:
        logger.error(
            f"BaseNeuroModulator 配置解析失败：{e}，退回默认实例"
        )
        return BaseNeuroModulator(
            in_dim=64, out_dim=128, enzyme_dim=5,
            activation='identity', bias_enabled=True, enabled=True,
        )
