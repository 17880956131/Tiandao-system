# -*- coding: utf-8 -*-
"""TiledLinear — 从 ABot-World helios_kernels/tiled_linear.py 提取

TiledLinear 基于 DeepSpeed TiledMLP 的分片前向/反向计算，在极长序列时
大幅降低 MLP 计算的内存占用。

前向: 将输入沿 seqlen 分片，逐片计算后拼接
反向: 逐片重计算 forward + grad，累积到参数

来源: ABot-World-main/wan/modules/helios_kernels/tiled_linear.py (Apache 2.0)
参考: DeepSpeed TiledMLP
"""
import functools
import math
from typing import Callable, List, Optional

import torch
import torch.nn as nn


def replace_linear_with_tiled_linear(
    model: nn.Module,
    num_shards: Optional[int] = None,
    patch_by_names: bool = True,
    patch_by_types: bool = True,
) -> nn.Module:
    """将模型中的指定 Linear 层替换为 tiled 计算。

    Args:
        model: 任意 nn.Module
        num_shards: 分片数 (None=自动)
        patch_by_names: 是否按层名称匹配 (to_q/to_k/to_v等)
        patch_by_types: 是否按类型匹配

    Returns:
        修改后的模型
    """
    target_names = ["to_q", "to_k", "to_v", "add_k_proj", "add_v_proj"]

    patched_count = 0

    def tiled_forward(self, x):
        compute_params = list(self.parameters())
        return apply_tiled_linear(
            fn=lambda module, inp: module._original_forward(inp),
            mlp_module=self,
            x=x,
            num_shards=num_shards,
            compute_params=compute_params,
        )

    for name, module in model.named_modules():
        layer_name = name.rsplit(".", 1)[-1] if "." in name else name
        module_type = type(module).__name__

        should_patch = False
        if patch_by_types:
            should_patch = True
        if patch_by_names and layer_name in target_names and isinstance(module, torch.nn.Linear):
            should_patch = True

        if should_patch:
            module._original_forward = module.forward
            module.forward = tiled_forward.__get__(module, module.__class__)
            patched_count += 1

    return model


def ensure_contiguous(fn):
    @functools.wraps(fn)
    def wrapper(ctx, *args, **kwargs):
        def maybe_to_contiguous(x):
            return x.contiguous() if isinstance(x, torch.Tensor) else x

        args = [maybe_to_contiguous(arg) for arg in args]
        kwargs = {k: maybe_to_contiguous(v) for k, v in kwargs.items()}
        return fn(ctx, *args, **kwargs)

    return wrapper


class TiledLinear(torch.autograd.Function):
    """基于 DeepSpeed TiledMLP 的分片 MLP 计算。

    在极长序列时将 MLP 计算分片执行，大幅降低峰值显存。
    注意: forward 在 backward 中会重计算，配合 activation checkpointing 会执行三次。

    Args:
        fn: 分片输入上的计算函数 (e.g., mlp_module.forward)
        mlp_module: MLP nn.Module 对象
        x: 输入 hidden_states [bs, seqlen, hidden_size] 或 [seqlen, hidden_size]
        shards: 分片数
        compute_params: 参与计算的参数列表
    """

    @staticmethod
    @ensure_contiguous
    def forward(
        ctx,
        fn: Callable,
        mlp_module: nn.Module,
        x: torch.Tensor,
        shards: int,
        compute_params: Optional[List[nn.Parameter]] = None,
    ) -> torch.Tensor:
        ctx.fn = fn
        ctx.mlp_module = mlp_module
        ctx.shards = shards
        ctx.save_for_backward(x)

        x_shards = list(torch.chunk(x, chunks=shards, dim=-2))
        with torch.no_grad():
            output_shards = [fn(mlp_module, x_shard) for x_shard in x_shards]
        output_unsharded = torch.cat(output_shards, dim=-2)

        return output_unsharded

    @staticmethod
    @ensure_contiguous
    def backward(ctx, *grads) -> tuple:
        fn = ctx.fn
        (x,) = ctx.saved_tensors
        mlp_module = ctx.mlp_module
        shards = ctx.shards

        x_requires_grad = x.requires_grad
        x = x.detach()
        x.requires_grad_(x_requires_grad)

        hidden_size = x.shape[-1]
        x_shape_orig = x.shape

        x = x.view(-1, hidden_size)
        incoming_grad = grads[0].view(-1, hidden_size)
        x_grad = torch.zeros_like(x)

        x_shards = list(torch.chunk(x, chunks=shards, dim=0))
        trainable_params = [p for p in mlp_module.parameters() if p.requires_grad]

        for i, x_shard in enumerate(x_shards):
            x_shard = x_shard.detach().requires_grad_(x_requires_grad)

            shard_step = x_shards[i].shape[0]
            shard_offset = i * x_shards[0].shape[0]

            incoming_grad_shard = incoming_grad.narrow(
                0, shard_offset, shard_step
            ).view_as(x_shard)

            with torch.enable_grad():
                output = fn(mlp_module, x_shard)

            grads_tuple = torch.autograd.grad(
                outputs=output,
                inputs=[x_shard] + trainable_params,
                grad_outputs=incoming_grad_shard,
                allow_unused=True,
                retain_graph=False,
            )

            x_grad.narrow(0, shard_offset, shard_step).copy_(grads_tuple[0])

            for param, grad_ in zip(trainable_params, grads_tuple[1:]):
                if grad_ is not None:
                    if param.grad is None:
                        param.grad = grad_
                    else:
                        param.grad.add_(grad_)

        x_grad = x_grad.view(x_shape_orig)
        return (None, None, x_grad, None, None)


def apply_tiled_linear(
    fn: Callable,
    mlp_module: nn.Module,
    x: torch.Tensor,
    num_shards: Optional[int] = None,
    compute_params: Optional[List[nn.Parameter]] = None,
) -> torch.Tensor:
    """对 MLP 前向应用分片计算以节省显存。

    Args:
        fn: 分片输入上的计算函数，签名 (module, x) -> output
        mlp_module: MLP nn.Module 对象
        x: [bs, seqlen, hidden_size] 或 [seqlen, hidden_size]
        num_shards: 分片数，None 则自动计算 ceil(seqlen / hidden_size)

    Returns:
        与输入同形状的输出
    """
    if num_shards is None:
        hidden_size = x.shape[-1]
        seqlen = x.shape[-2]
        num_shards = math.ceil(seqlen / hidden_size)

    num_shards = max(1, num_shards)

    return TiledLinear.apply(fn, mlp_module, x, num_shards, compute_params)
