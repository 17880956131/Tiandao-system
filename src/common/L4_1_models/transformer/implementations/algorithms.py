# -*- coding: utf-8 -*-
"""
Transformer 算法集 — 重导出真实实现

从 modular_attention 和 hermes_transformer 重新导出核心注意力类。
"""

from common.L4_1_models.transformer.variants.modular_attention import (
    ModularAttention as _ModularAttention,
    AttentionVariant
)
from common.L4_1_models.transformer.variants.hermes import (
    GroupedQueryAttention, HermesTransformer,
)

from types import SimpleNamespace


def get_transformer_algorithms():
    """
    工厂函数 — _system_mount.yaml init_method 入口。

    sub: sparse_attn, social_attn, moe 由独立模块注入。
    """

    def _mk_four_head(**kw):
        return _ModularAttention(variant=AttentionVariant.FOUR_HEAD, **kw)

    def _mk_enhanced(**kw):
        return _ModularAttention(variant=AttentionVariant.ENHANCED, **kw)

    return SimpleNamespace(
        four_head=_mk_four_head,
        attention=_mk_four_head,
        enhanced=_mk_enhanced,
        sparse_attn=None,
        social_attn=None,
        moe=None,
    )


__all__ = [
    "GroupedQueryAttention", "HermesTransformer",
    "get_transformer_algorithms",
]
