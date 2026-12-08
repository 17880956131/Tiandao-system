# -*- coding: utf-8 -*-
"""Transformer 变体 — 沉积子目录

所有变体应继承 base.py 中的 BaseTransformer。
工具组件在 components.py 中。
"""
from .hermes import (
    HermesTransformer, GroupedQueryAttention, InstructionAwareAttention,
    HermesTransformerBlock, HermesEncoder, HermesDecoder,
)
from .deep_stack import DeepTransformerStack
from .modular_attention import ModularAttention, AttentionVariant
from .sparse_attention import SlidingWindowFourHeadAttention
from .sana import LiteLA, LinearAttentionWithRope, AttentionRegistry, modulate
from .sana_blocks import MLP, DWMlp, MultiHeadCrossAttention, SanaBlock
from .consciousness_gate import ConsciousnessGate, ConsciousnessState
from .social import SocialAttention
from .ttt import TTTAttention
from .rope import RotaryPositionEmbedding
from .ensemble import MultiHeadAttentionEnsemble
from .adaln import TimestepEmbedder, CaptionEmbedder, AdaLNModulation, PatchEmbed, FinalLayer
from .intent import IntentVectorMatrix, IntentClassificationHead, IntentAwareWrapper, IntentResult
from .language_hub import LanguageUnderstandingHub, HubMode, HubOutput

__all__ = [
    "HermesTransformer", "GroupedQueryAttention", "InstructionAwareAttention",
    "HermesTransformerBlock", "HermesEncoder", "HermesDecoder",
    "DeepTransformerStack", "ModularAttention", "AttentionVariant",
    "SlidingWindowFourHeadAttention", "LiteLA", "LinearAttentionWithRope",
    "AttentionRegistry", "modulate", "MLP", "DWMlp", "MultiHeadCrossAttention",
    "SanaBlock", "ConsciousnessGate", "ConsciousnessState", "SocialAttention",
    "TTTAttention", "RotaryPositionEmbedding", "MultiHeadAttentionEnsemble",
    "TimestepEmbedder", "CaptionEmbedder", "AdaLNModulation", "PatchEmbed",
    "FinalLayer", "IntentVectorMatrix", "IntentClassificationHead",
    "IntentAwareWrapper", "IntentResult", "LanguageUnderstandingHub",
    "HubMode", "HubOutput",
]
