# -*- coding: utf-8 -*-
"""Transformer 模型模块 — 金字塔沉积架构

目录结构：
  transformer/
  ├── base.py                ← 基类（BaseTransformer 抽象骨架）
  ├── components/            ← 基础组件
  │   ├── __init__.py
  │   └── components.py      ← RMSNorm/HermesRoPE/SwiGLU
  ├── implementations/       ← 实现重导出
  │   ├── __init__.py
  │   ├── algorithms.py      ← Transformer算法集
  │   └── extended.py        ← 增强Transformer
  ├── utils/                 ← 工具
  │   ├── __init__.py
  │   └── model_loader.py    ← 模型加载器
  ├── variants/              ← 变体（实现层）
  │   ├── hermes.py          ← Hermes 风格 Transformer
  │   ├── deep_stack.py      ← 深层 Transformer 栈
  │   ├── modular_attention.py ← 统一模块化注意力
  │   ├── sparse_attention.py ← 稀疏滑动窗口注意力
  │   ├── sana.py            ← SANA 线性注意力
  │   ├── sana_blocks.py     ← SANA 模块组件
  │   ├── consciousness_gate.py ← 意识门控注意力
  │   ├── social.py          ← 社会化注意力
  │   ├── ttt.py             ← 测试时训练注意力
  │   ├── rope.py            ← 旋转位置编码
  │   ├── ensemble.py        ← 多头注意力集成
  │   ├── adaln.py           ← 自适应层归一化
  │   ├── intent.py          ← 意图向量矩阵
  │   └── language_hub.py    ← 语言理解中枢
  ├── four/head/             ← 四头注意力（含 compat 兼容层）
  ├── cognitive/             ← 认知 Transformer 变体
  ├── final/optimized/       ← 最终优化版注意力
  └── archive/               ← 已废弃归档
"""

import logging

logger = logging.getLogger(__name__)

# ── 基类 ──
from .base import BaseTransformer

# ── 变体统一工厂 (v2.0 配置驱动) ──
# 使用工厂消除硬编码变体接线:
#   model = create_transformer("hermes_transformer", dim=512)
#   cls  = get_transformer_class("sana_block")
from .factory import (
    get_transformer_factory,
    create_transformer,
    get_transformer_class,
    list_transformer_variants,
)

# ── 工具组件 ──
from .components.components import RMSNorm, HermesRoPE, SwiGLU

# ── 变体（懒加载） ──
_SUBMODULES = {
    "variants": [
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
    ],
}


def create_transformer_component(component_name: str, **kwargs):
    """创建 Transformer 组件实例（组件级工厂，配置驱动）

    补丁11 P0-2：补齐悬空引用（此前 daemon/认知系统 import 该函数但从未实现，
    __getattr__ 也解析不到 → 调用方被 except 兜住，语言中枢恒走模板回退）。

    实现：复用 v2.0 变体统一工厂（create_transformer），配置驱动消除硬编码接线。
    组件名即变体名（snake_case），如 "language_understanding_hub" →
    LanguageUnderstandingHub。

    Args:
        component_name: 组件/变体标识名
        **kwargs: 传给组件构造函数的参数（如 config=...）

    Returns:
        组件实例（nn.Module）

    Raises:
        ValueError: 组件名未注册
    """
    from .factory import create_transformer
    return create_transformer(component_name, **kwargs)


def __getattr__(name):
    """顶层没找到 → 自动去子模块里找"""
    import importlib
    _pkg = "common.L4_1_models.transformer"
    for submod, exports in _SUBMODULES.items():
        if name in exports:
            mod = importlib.import_module(f"{_pkg}.{submod}")
            obj = getattr(mod, name)
            globals()[name] = obj
            return obj
    raise AttributeError(f"module '{_pkg}' has no attribute '{name}'")


# ── 四头注意力兼容层（立即导入，外部依赖） ──
try:
    from .four.head.compat import FourHeadAttention, EnhancedFourHeadAttention
except ImportError as e:
    logger.debug("__init__ 执行失败: %s", e)

# ── 四头本地化 Transformer ──
try:
    from .four.head.localized.transformer import FourHeadLocalizedTransformer
except ImportError as e:
    logger.debug("__init__ 执行失败: %s", e)

# ── 混合专家 ──
try:
    from .mix.of.experts import MixtureOfExperts, Expert
except ImportError as e:
    logger.debug("__init__ 执行失败: %s", e)

# ── 认知 Transformer ──
try:
    from .cognitive.world.transformer import (
        CognitiveWorldTransformer, IntegratedCognitiveSystem,
        CognitiveState, WorldState, TransformerMode, TransformerOutput,
    )
except ImportError as e:
    logger.debug("__init__ 执行失败: %s", e)

try:
    import importlib as _importlib
    _cog_with = _importlib.import_module(".cognitive.system.with.transformer", __package__)
    CognitiveSystemWithTransformer = _cog_with.CognitiveSystemWithTransformer
    ConsciousnessSnapshot = _cog_with.ConsciousnessSnapshot
except ImportError as e:
    logger.debug("__init__ 执行失败: %s", e)


__all__ = [
    # 基类
    "BaseTransformer",
    # 变体工厂 (v2.0 配置驱动)
    "get_transformer_factory",
    "create_transformer",
    "create_transformer_component",
    "get_transformer_class",
    "list_transformer_variants",
    # 组件
    "RMSNorm", "HermesRoPE", "SwiGLU",
    # 四头注意力
    "FourHeadAttention", "EnhancedFourHeadAttention",
    "FourHeadLocalizedTransformer",
    # 混合专家
    "MixtureOfExperts", "Expert",
    # 认知 Transformer
    "CognitiveWorldTransformer", "IntegratedCognitiveSystem",
    "CognitiveState", "WorldState", "TransformerMode", "TransformerOutput",
    "CognitiveSystemWithTransformer", "ConsciousnessSnapshot",
    # 变体 (DEPRECATED: 请改用 create_transformer)
] + [name for names in _SUBMODULES.values() for name in names]
