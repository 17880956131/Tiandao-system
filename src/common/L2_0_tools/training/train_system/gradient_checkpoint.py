# -*- coding: utf-8 -*-
"""
梯度检查点模块 — 内存优化核心组件

梯度检查点通过在反向传播时重新计算中间激活值，
换取内存占用的大幅减少（通常 30-50%）。

参考: https://pytorch.org/docs/stable/checkpoint.html
"""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint, checkpoint_sequential
from typing import Dict, Any, List, Optional, Callable, Tuple
import logging
import threading
from collections import OrderedDict

_logger = logging.getLogger(__name__)


class CheckpointWrapper(nn.Module):
    """
    梯度检查点包装器。

    将任意 nn.Module 包装，在 forward 时使用梯度检查点机制。
    """

    def __init__(self, module: nn.Module, use_checkpoint: bool = True):
        super().__init__()
        self.module = module
        self.use_checkpoint = use_checkpoint

    def forward(self, *args, **kwargs):
        if self.use_checkpoint and self.training:
            def _forward(*inputs):
                return self.module(*inputs, **kwargs)
            # [P1007] use_reentrant=False：可重入 checkpoint 在输入全部 detached
            #   （生产视觉链路 GVE no_grad 产出 vision_z）时按 no_grad 跑、输出
            #   requires_grad=False，切断被包装 Linear 参数梯度（P891 loss 无
            #   requires_grad 根因）。非可重入 checkpoint 对「输入无 requires_grad
            #   但参数有 requires_grad」仍正确建图，与本文件 L271/L282 既有用法一致。
            return checkpoint(_forward, *args, use_reentrant=False)
        return self.module(*args, **kwargs)

    def __getattr__(self, name):
        # [P1006] 属性透传：包装后 .weight/.pos_params 代理到被包装模块，
        # 修 P1004 回退根因（CheckpointWrapper object has no attribute weight）。
        if name in ("_parameters", "_buffers", "_modules", "use_checkpoint"):
            raise AttributeError(name)
        if name == "module":
            return self._modules["module"]
        return getattr(self._modules["module"], name)

    # [P1014] 下标/长度透传：__getattr__ 不拦截双下方法，被包装的
    # ModuleList/ParameterList 经 checkpoint 包装后 outer[i] 抛
    # TypeError: 'CheckpointWrapper' object is not subscriptable。
    # 消费侧虽有 3 处 _unwrap_ckpt_wrappers 解包兜底，但解包只在生成/装配路径调用，
    # 任何未解包的索引即崩。此处直接代理到被包装模块，解包逻辑保持幂等不变。
    def __getitem__(self, index):
        return self.module[index]

    def __len__(self):
        return len(self.module)


class SequentialCheckpointWrapper(nn.Module):
    """
    序列梯度检查点包装器。

    适用于 nn.Sequential 或类似的层序列，将其分成多个段进行检查点。
    """

    def __init__(self, modules: List[nn.Module], segments: int = 2, use_checkpoint: bool = True):
        super().__init__()
        self.segments = segments
        self.use_checkpoint = use_checkpoint
        self.module_list = nn.ModuleList(modules)

    def forward(self, x):
        if self.use_checkpoint and self.training:
            return checkpoint_sequential(self.module_list, self.segments, x)
        for module in self.module_list:
            x = module(x)
        return x


class GradientCheckpointManager:
    """
    梯度检查点管理器。

    统一管理整个模型的梯度检查点配置，支持：
    - 全局开启/关闭
    - 按模块选择性开启
    - 嵌套模块配置
    - 性能统计
    """

    def __init__(self):
        self._enabled = False
        self._per_module_config: Dict[str, bool] = {}
        self._stats = {
            "checkpointed_modules": 0,
            "total_modules": 0,
            "forward_calls": 0,
            "checkpoint_activations": 0,
            "recomputations": 0,
        }
        self._lock = threading.RLock()

    def enable(self) -> None:
        """全局启用梯度检查点"""
        with self._lock:
            self._enabled = True
            _logger.info("[梯度检查点] 全局启用")

    def disable(self) -> None:
        """全局禁用梯度检查点"""
        with self._lock:
            self._enabled = False
            _logger.info("[梯度检查点] 全局禁用")

    def set_module_config(self, module_name: str, use_checkpoint: bool) -> None:
        """设置特定模块的检查点配置"""
        with self._lock:
            self._per_module_config[module_name] = use_checkpoint
            _logger.debug("[梯度检查点] 模块 %s: %s", module_name, "启用" if use_checkpoint else "禁用")

    def should_checkpoint(self, module_name: str) -> bool:
        """判断模块是否应该使用检查点"""
        with self._lock:
            if module_name in self._per_module_config:
                return self._per_module_config[module_name]
            return self._enabled

    def wrap_module(self, module: nn.Module, name: str = "") -> nn.Module:
        """
        根据配置包装模块。

        如果该模块应该使用检查点，返回包装后的模块；否则返回原模块。
        """
        if self.should_checkpoint(name):
            with self._lock:
                self._stats["checkpointed_modules"] += 1
            return CheckpointWrapper(module, use_checkpoint=True)
        return module

    def wrap_sequential(self, modules: List[nn.Module], name: str = "", segments: int = 2) -> nn.Module:
        """
        包装序列模块。

        适用于 Transformer 层序列等。
        """
        if self.should_checkpoint(name):
            with self._lock:
                self._stats["checkpointed_modules"] += 1
            return SequentialCheckpointWrapper(modules, segments=segments, use_checkpoint=True)
        return nn.Sequential(*modules)

    def record_forward(self, checkpointed: bool = False) -> None:
        """记录前向传播统计"""
        with self._lock:
            self._stats["forward_calls"] += 1
            if checkpointed:
                self._stats["checkpoint_activations"] += 1

    def record_recomputation(self) -> None:
        """记录重计算次数"""
        with self._lock:
            self._stats["recomputations"] += 1

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        with self._lock:
            return {
                "enabled": self._enabled,
                "per_module_config": dict(self._per_module_config),
                **self._stats,
                "checkpoint_ratio": (
                    self._stats["checkpoint_activations"] / max(self._stats["forward_calls"], 1)
                ),
            }

    def clear_stats(self) -> None:
        """清除统计信息"""
        with self._lock:
            self._stats = {
                "checkpointed_modules": 0,
                "total_modules": 0,
                "forward_calls": 0,
                "checkpoint_activations": 0,
                "recomputations": 0,
            }


def apply_checkpointing(
    model: nn.Module,
    manager: GradientCheckpointManager,
    checkpoint_layers: Optional[List[str]] = None,
) -> nn.Module:
    """
    递归地为模型中的模块应用梯度检查点。

    Args:
        model: 目标模型
        manager: 梯度检查点管理器
        checkpoint_layers: 需要检查点的层名列表（可选）

    Returns:
        应用了检查点的模型
    """
    for name, child in model.named_children():
        full_name = name

        if checkpoint_layers is not None:
            if full_name in checkpoint_layers:
                manager.set_module_config(full_name, True)
                wrapped = manager.wrap_module(child, full_name)
                setattr(model, name, wrapped)
            elif any(layer.startswith(full_name + ".") for layer in checkpoint_layers):
                apply_checkpointing(child, manager, checkpoint_layers)
        else:
            if manager.should_checkpoint(full_name):
                wrapped = manager.wrap_module(child, full_name)
                setattr(model, name, wrapped)

        if isinstance(child, nn.Module) and len(list(child.children())) > 0:
            apply_checkpointing(child, manager, checkpoint_layers)

    return model


def checkpointed_forward(
    func: Callable[..., torch.Tensor],
    *args,
    use_checkpoint: bool = True,
    **kwargs
) -> torch.Tensor:
    """
    函数级别的梯度检查点装饰器。

    在训练模式下使用梯度检查点，推理模式下直接执行。

    Example:
        @checkpointed_forward
        def my_forward(x):
            # ... 复杂计算 ...
            return result
    """
    if use_checkpoint and torch.is_grad_enabled():
        def _wrapped(*inputs):
            return func(*inputs, **kwargs)
        return checkpoint(_wrapped, *args)
    return func(*args, **kwargs)


class CheckpointedTransformerLayer(nn.Module):
    """
    支持梯度检查点的 Transformer 层。

    可以选择性地对注意力层或前馈层启用检查点。
    """

    def __init__(
        self,
        attention: nn.Module,
        feed_forward: nn.Module,
        norm1: Optional[nn.Module] = None,
        norm2: Optional[nn.Module] = None,
        checkpoint_attention: bool = False,
        checkpoint_ffn: bool = False,
    ):
        super().__init__()
        self.attention = attention
        self.feed_forward = feed_forward
        self.norm1 = norm1 or nn.Identity()
        self.norm2 = norm2 or nn.Identity()
        self.checkpoint_attention = checkpoint_attention
        self.checkpoint_ffn = checkpoint_ffn

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        residual = x

        if self.checkpoint_attention and self.training:
            x_norm = self.norm1(x)
            def _attn_forward(q, k, v):
                return self.attention(q, k, v, **kwargs)[0] if isinstance(self.attention, nn.MultiheadAttention) else self.attention(q, **kwargs)
            x = checkpoint(_attn_forward, x_norm, x_norm, x_norm, use_reentrant=False)
        else:
            x_norm = self.norm1(x)
            attn_out = self.attention(x_norm, x_norm, x_norm, **kwargs)
            x = attn_out[0] if isinstance(attn_out, tuple) else attn_out

        x = residual + x
        residual = x

        if self.checkpoint_ffn and self.training:
            x_norm = self.norm2(x)
            x = checkpoint(self.feed_forward, x_norm, use_reentrant=False)
        else:
            x_norm = self.norm2(x)
            x = self.feed_forward(x_norm)

        x = residual + x
        return x


def estimate_memory_savings(
    num_layers: int,
    hidden_dim: int,
    seq_len: int,
    batch_size: int,
    checkpoint_ratio: float = 0.5,
) -> Dict[str, float]:
    """
    估算梯度检查点的内存节省。

    Args:
        num_layers: Transformer 层数
        hidden_dim: 隐藏层维度
        seq_len: 序列长度
        batch_size: 批量大小
        checkpoint_ratio: 检查点覆盖比例

    Returns:
        内存节省估算（MB）
    """
    activation_size_bytes = batch_size * seq_len * hidden_dim * 4

    total_activations_bytes = num_layers * activation_size_bytes

    saved_bytes = total_activations_bytes * checkpoint_ratio

    return {
        "activation_size_mb": activation_size_bytes / (1024 ** 2),
        "total_activations_mb": total_activations_bytes / (1024 ** 2),
        "saved_mb": saved_bytes / (1024 ** 2),
        "saved_pct": checkpoint_ratio * 100,
    }