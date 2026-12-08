# -*- coding: utf-8 -*-
"""
通用循环Transformer包装器 - 可应用于任何Transformer模型

[P169] 循环Transformer架构的通用实现
参考OpenAI Astra架构的"循环深度"（recurrent depth）思路

核心思想：
- 将任何Transformer模型包装为循环版本
- 同一组层反复循环使用，隐藏状态送回起点继续加工
- k层循环L次 ≈ k×L层效果，参数量不变、显存基本不变
- 拿时间换空间，特别适合资源有限的设备

使用方式：
    from common.L4_1_models.transformer.recurrent_wrapper import RecurrentTransformerWrapper
    
    base_model = MyTransformerModel(...)
    recurrent_model = RecurrentTransformerWrapper(
        base_model=base_model,
        num_loops=4,
        d_model=256,
    )
    
    # 使用方式与原模型相同
    output = recurrent_model(x)
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional, Dict, Any, Tuple


class RecurrentTransformerWrapper(nn.Module):
    """通用循环Transformer包装器
    
    可以将任何Transformer模型包装为循环版本，在不增加参数量的情况下提高有效计算深度。
    支持循环间门控、循环位置编码、自适应循环次数。
    """
    
    def __init__(
        self,
        base_model: nn.Module,
        num_loops: int = 4,
        d_model: Optional[int] = None,
        use_loop_gate: bool = True,
        adaptive_loops: bool = False,
        max_loops: int = 8,
        forward_method_name: str = 'forward',
        bptt_warmup: Optional[Dict[str, Any]] = None,
    ):
        """初始化循环Transformer包装器

        Args:
            base_model: 基础Transformer模型
            num_loops: 循环次数，默认4
            d_model: 模型维度，用于创建门控和位置编码。如果为None，尝试从base_model获取
            use_loop_gate: 是否使用循环间门控机制
            adaptive_loops: 是否使用自适应循环次数
            max_loops: 最大循环次数
            forward_method_name: 前向传播方法名，默认'forward'
            bptt_warmup: BPTT warmup ramp 配置dict，包含：
                - enabled: bool，默认False（不启用，行为与原有完全一致）
                - start_steps: int，起始只反传最后N步，默认1
                - step_increment: int，每多少训练步拉长1步，默认100
                - max_steps: int|None，反传深度上限，None=num_loops（全深度）
                设计思想参考 HRM-Text BPTT warmup ramp（P584/P589）：
                训练早期只反传最后N个循环步，随global_step线性拉长到全深度，
                缓解有限显存上长循环的反传显存压力。
        """
        super().__init__()

        self.base_model = base_model
        self.num_loops = num_loops
        self.use_loop_gate = use_loop_gate
        self.adaptive_loops = adaptive_loops
        self.max_loops = max_loops
        self.forward_method_name = forward_method_name

        # ── BPTT warmup ramp 配置（P589 HRM-Text 增量点）──
        # 默认 disabled，行为与原有完全一致（整链反传）。
        # 启用后：训练早期只反传最后 start_steps 个循环，随 global_step 每
        # step_increment 步拉长1步，直到 max_steps（默认=num_loops=全深度）。
        self._bptt_warmup_cfg = bptt_warmup or {}
        self._bptt_enabled = bool(self._bptt_warmup_cfg.get("enabled", False))
        self._bptt_start_steps = int(self._bptt_warmup_cfg.get("start_steps", 1))
        self._bptt_step_increment = int(self._bptt_warmup_cfg.get("step_increment", 100))
        self._bptt_max_steps = self._bptt_warmup_cfg.get("max_steps", None)
        self._bptt_global_step = 0  # 由训练引擎通过 set_global_step() 注入
        
        # 尝试自动获取d_model
        if d_model is None:
            d_model = self._detect_d_model(base_model)
        
        self.d_model = d_model
        
        # 循环间门控机制（只有num_loops>1时才创建）
        if num_loops > 1 and use_loop_gate and d_model is not None:
            self.loop_gate = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.Sigmoid()
            )
            # 循环位置编码（区分不同轮次）
            pe_size = max_loops if adaptive_loops else num_loops
            self.loop_position_encoding = nn.Parameter(
                torch.randn(pe_size, d_model) * 0.02
            )
            # 单独的循环归一化层
            self.loop_norm = nn.LayerNorm(d_model)
        else:
            self.loop_gate = None
            self.loop_position_encoding = None
            self.loop_norm = None
        
        # 自适应循环控制器
        if adaptive_loops and d_model is not None:
            self.loop_controller = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, d_model // 4),
                nn.LayerNorm(d_model // 4),
                nn.GELU(),
                nn.Linear(d_model // 4, 1),
                nn.Sigmoid()
            )
            self.loop_smoothing_factor = 0.9
            self._last_num_loops = num_loops
            self.loop_warmup_steps = 100
            self._current_step = 0
        else:
            self.loop_controller = None
            self.loop_smoothing_factor = None
            self._last_num_loops = None
            self.loop_warmup_steps = None
            self._current_step = None
    
    def _detect_d_model(self, model: nn.Module) -> Optional[int]:
        """尝试从模型中自动检测d_model"""
        # 尝试从常见属性获取
        for attr_name in ['d_model', 'hidden_size', 'embed_dim', 'dim']:
            if hasattr(model, attr_name):
                value = getattr(model, attr_name)
                if isinstance(value, int):
                    return value
        
        # 尝试从第一个Linear层获取
        for module in model.modules():
            if isinstance(module, nn.Linear):
                return module.in_features
        
        return None
    
    def _compute_adaptive_loops(self, x: torch.Tensor) -> int:
        """计算自适应循环次数（根据输入复杂度）"""
        if self.loop_controller is None:
            return self.num_loops
        
        # 训练warmup：初期使用固定循环次数
        if self.training and self._current_step is not None:
            self._current_step += 1
            if self._current_step < self.loop_warmup_steps:
                return self.num_loops
        
        # 使用多种特征评估输入复杂度
        pooled_mean = x.mean(dim=1)
        pooled_max = x.max(dim=1).values
        pooled_std = x.std(dim=1)
        
        complexity_features = pooled_mean + pooled_max + pooled_std
        complexity = self.loop_controller(complexity_features)
        
        raw_num_loops = int(torch.ceil(complexity.mean() * self.max_loops).item())
        raw_num_loops = max(1, min(raw_num_loops, self.max_loops))
        
        # 循环次数平滑
        if self.training and self._last_num_loops is not None:
            smoothed_num_loops = int(
                self.loop_smoothing_factor * self._last_num_loops +
                (1 - self.loop_smoothing_factor) * raw_num_loops
            )
            smoothed_num_loops = max(1, min(smoothed_num_loops, self.max_loops))
            self._last_num_loops = smoothed_num_loops
            return smoothed_num_loops
        
        return raw_num_loops
    
    def get_effective_depth(self, num_layers: int) -> int:
        """获取有效计算深度"""
        return num_layers * self.num_loops

    # ── BPTT warmup ramp（P589 HRM-Text 增量点）──

    def set_global_step(self, step: int) -> None:
        """由训练引擎注入当前全局训练步数，用于BPTT warmup ramp计算。

        调用时机：每个训练步开始前（forward之前）调用一次。
        """
        self._bptt_global_step = int(step)

    def _compute_bptt_retained_depth(self, current_num_loops: int) -> int:
        """根据当前global_step计算允许反传的循环深度（保留最后N步的梯度）。

        Returns:
            保留梯度的循环步数（从末尾往前数）。
            - disabled / 非训练模式 → 返回 current_num_loops（全深度，不截断）
            - enabled 且训练中 → 返回 min(start_steps + global_step // step_increment, max_steps)
        """
        if not self._bptt_enabled:
            return current_num_loops
        if not self.training:
            return current_num_loops

        # 计算保留步数
        retained = self._bptt_start_steps + self._bptt_global_step // max(1, self._bptt_step_increment)

        # 上限
        max_retained = self._bptt_max_steps
        if max_retained is None:
            max_retained = current_num_loops  # 默认上限=全深度
        retained = min(retained, max_retained, current_num_loops)

        # 至少保留1步
        retained = max(1, retained)
        return retained

    def get_bptt_warmup_config(self) -> Dict[str, Any]:
        """获取BPTT warmup当前配置与状态（调试/监控用）"""
        return {
            'enabled': self._bptt_enabled,
            'start_steps': self._bptt_start_steps,
            'step_increment': self._bptt_step_increment,
            'max_steps': self._bptt_max_steps,
            'global_step': self._bptt_global_step,
        }

    def forward(self, x: torch.Tensor, *args, **kwargs) -> Any:
        """前向传播（循环版本）
        
        Args:
            x: 输入张量
            *args, **kwargs: 传递给base_model的其他参数
            
        Returns:
            循环后的输出
        """
        # 确定循环次数
        if self.adaptive_loops and self.training:
            current_num_loops = self._compute_adaptive_loops(x)
        else:
            current_num_loops = self.num_loops
        
        # 不循环的情况
        if current_num_loops <= 1:
            forward_fn = getattr(self.base_model, self.forward_method_name)
            return forward_fn(x, *args, **kwargs)

        # ── BPTT warmup ramp（P589）：计算本步允许反传的循环深度 ──
        # disabled / eval → retained=current_num_loops（不截断，原逻辑）
        # enabled 且训练中 → retained 从 start_steps 随 global_step 线性拉长到 max_steps
        retained_depth = self._compute_bptt_retained_depth(current_num_loops)
        retain_boundary = current_num_loops - retained_depth  # 从此循环步开始保留梯度

        # 循环执行
        output = None
        for loop_idx in range(current_num_loops):
            # BPTT warmup: 在保留边界处切断计算图（detach）
            # 边界之前的循环步不参与反传，节省显存
            if loop_idx == retain_boundary and retained_depth < current_num_loops:
                x = x.detach()

            # 添加循环位置编码
            if self.loop_position_encoding is not None and loop_idx > 0:
                loop_pe = self.loop_position_encoding[loop_idx].unsqueeze(0).unsqueeze(0)
                x = x + loop_pe
            
            # 前向传播
            forward_fn = getattr(self.base_model, self.forward_method_name)
            output = forward_fn(x, *args, **kwargs)
            
            # 处理输出（可能是张量或元组）
            if isinstance(output, tuple):
                x = output[0]
                extra_outputs = output[1:]
            else:
                x = output
                extra_outputs = None
            
            # 循环间门控机制
            if self.loop_gate is not None and loop_idx < current_num_loops - 1:
                gate = self.loop_gate(x.mean(dim=1, keepdim=True))
                x = self.loop_norm(x + gate * x)
        
        # 返回输出
        if extra_outputs is not None:
            return (x,) + extra_outputs
        return x
    
    def get_loop_config(self) -> Dict[str, Any]:
        """获取循环机制配置"""
        return {
            'num_loops': self.num_loops,
            'use_loop_gate': self.use_loop_gate,
            'adaptive_loops': self.adaptive_loops,
            'max_loops': self.max_loops,
            'd_model': self.d_model,
            'has_loop_gate': self.loop_gate is not None,
            'has_loop_position_encoding': self.loop_position_encoding is not None,
        }


def create_recurrent_transformer(
    model_class: type,
    num_loops: int = 4,
    d_model: Optional[int] = None,
    use_loop_gate: bool = True,
    adaptive_loops: bool = False,
    max_loops: int = 8,
    bptt_warmup: Optional[Dict[str, Any]] = None,
    **model_kwargs
) -> RecurrentTransformerWrapper:
    """创建循环Transformer的工厂函数

    Args:
        model_class: 基础模型类
        num_loops: 循环次数
        d_model: 模型维度
        use_loop_gate: 是否使用循环间门控
        adaptive_loops: 是否使用自适应循环
        max_loops: 最大循环次数
        bptt_warmup: BPTT warmup ramp 配置dict（见RecurrentTransformerWrapper.__init__）
        **model_kwargs: 传递给基础模型的参数

    Returns:
        循环Transformer包装器实例
    """
    base_model = model_class(**model_kwargs)
    return RecurrentTransformerWrapper(
        base_model=base_model,
        num_loops=num_loops,
        d_model=d_model,
        use_loop_gate=use_loop_gate,
        adaptive_loops=adaptive_loops,
        max_loops=max_loops,
        bptt_warmup=bptt_warmup,
    )
