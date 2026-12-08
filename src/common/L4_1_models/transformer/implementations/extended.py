# -*- coding: utf-8 -*-
"""
增强 Transformer — 重导出真实实现

从 hermes_transformer 重新导出。
"""

from common.L4_1_models.transformer.variants.hermes import (
    GroupedQueryAttention, InstructionAwareAttention,
    HermesTransformerBlock, HermesTransformer,
    HermesEncoder, HermesDecoder,
)

from types import SimpleNamespace
import logging

_logger = logging.getLogger(__name__)


def get_transformer_extended():
    """
    工厂函数 — _system_mount.yaml init_method 入口。

    sub: reflection_engine, enhanced_attn, complete_trainer — 由独立模块注入。
    """
    return SimpleNamespace(
        hermes=HermesTransformer,
        hermes_encoder=HermesEncoder,
        hermes_decoder=HermesDecoder,
        enhanced_attn=InstructionAwareAttention,
        reflection_engine=None,    # 由反射引擎模块动态注入
        complete_trainer=None,     # 由训练器模块动态注入
    )


__all__ = [
    "GroupedQueryAttention", "InstructionAwareAttention",
    "HermesTransformerBlock", "HermesTransformer",
    "HermesEncoder", "HermesDecoder",
    "get_transformer_extended",
]
