# -*- coding: utf-8 -*-
"""
AdapterRegistry — SOTA Adapter 注册中心 (Phase 2 嫁接架构)

为 UnifiedTrainingOrchestrator 提供:
  1. 集中注册所有 Adapter (Backbone / Embedding / ...)
  2. 一键切换 SOTA 模型 (lightweight ↔ sota)
  3. 自动处理 freeze / projection / 训练参数分离
  4. 状态保存时只保存自主训练的 projection (规避侵权)

使用模式:
  registry = AdapterRegistry()
  registry.register_backbone("vision", LightweightBackboneAdapter())
  registry.register_embedding("text", LightweightEmbeddingAdapter())

  # 接入 UnifiedTrainingOrchestrator
  orch = UnifiedTrainingOrchestrator()
  for adapter_name in registry.get_all_trainable_components():
      orch.register(adapter_name, registry.get(adapter_name))
  orch.build_optimizer()
"""

from __future__ import annotations

import logging
from typing import Dict, Any, List, Optional, Type
from dataclasses import dataclass, field

import torch
import torch.nn as nn

try:
    from common.L4_1_models.sensory.backbone_adapter import SafeBackboneAdapter
except ImportError:
    SafeBackboneAdapter = None  # type: ignore

try:
    from common.L4_1_models.matrix.embedding_adapter import EmbeddingAdapter
except ImportError:
    EmbeddingAdapter = None  # type: ignore

logger = logging.getLogger("AdapterRegistry")


@dataclass
class AdapterConfig:
    """Adapter 配置"""
    name: str
    adapter_type: str  # "backbone" | "embedding"
    mode: str  # "lightweight" | "stub_sota" | "stub_llm" | "custom"
    feature_dim: int = 128
    weights_path: Optional[str] = None
    freeze: bool = True
    device: str = "cpu"
    extra: Dict[str, Any] = field(default_factory=dict)


class L5TrainingAdapterRegistry:
    """
    SOTA Adapter 注册中心

    职责:
      - 注册 Backbone / Embedding Adapter
      - 提供统一的 trainable_params 访问 (用于 UnifiedTrainingOrchestrator)
      - 提供 state_dict / load_state_dict (只保存自主训练部分)
    """

    def __init__(self):
        self._adapters: Dict[str, nn.Module] = {}
        self._configs: Dict[str, AdapterConfig] = {}
        logger.info("AdapterRegistry 初始化完成")

    def register(self, name: str, adapter: nn.Module, config: Optional[AdapterConfig] = None):
        """注册一个 Adapter"""
        if not isinstance(adapter, nn.Module):
            raise TypeError(f"adapter 必须是 nn.Module, 收到 {type(adapter)}")
        self._adapters[name] = adapter
        if config is not None:
            self._configs[name] = config
        logger.info(
            "注册 Adapter: %s (%s, mode=%s, params=%d)",
            name,
            config.adapter_type if config else "unknown",
            config.mode if config else "unknown",
            sum(p.numel() for p in adapter.parameters() if p.requires_grad),
        )

    def register_backbone(
        self,
        name: str,
        adapter: "SafeBackboneAdapter",
        mode: str = "lightweight",
        weights_path: Optional[str] = None,
        freeze: bool = True,
    ):
        """注册视觉 Backbone Adapter"""
        config = AdapterConfig(
            name=name,
            adapter_type="backbone",
            mode=mode,
            feature_dim=adapter.feature_dim,
            weights_path=weights_path,
            freeze=freeze,
        )
        self.register(name, adapter, config)

    def register_embedding(
        self,
        name: str,
        adapter: "EmbeddingAdapter",
        mode: str = "lightweight",
        weights_path: Optional[str] = None,
        freeze: bool = True,
    ):
        """注册语言 Embedding Adapter"""
        config = AdapterConfig(
            name=name,
            adapter_type="embedding",
            mode=mode,
            feature_dim=adapter.embed_dim,
            weights_path=weights_path,
            freeze=freeze,
        )
        self.register(name, adapter, config)

    def get(self, name: str) -> Optional[nn.Module]:
        """获取已注册的 Adapter"""
        return self._adapters.get(name)

    def get_config(self, name: str) -> Optional[AdapterConfig]:
        """获取 Adapter 的配置"""
        return self._configs.get(name)

    def get_all_trainable_params(self) -> List[nn.Parameter]:
        """收集所有 Adapter 的可训练参数 (只有 projection / norm 层)"""
        params = []
        for name, adapter in self._adapters.items():
            if hasattr(adapter, "get_trainable_params"):
                adapter_params = adapter.get_trainable_params()
                params.extend(adapter_params)
                logger.debug(
                    "Adapter '%s' 提供 %d 个可训练参数",
                    name, len(adapter_params),
                )
        return params

    def get_all_adapters(self) -> Dict[str, nn.Module]:
        """获取所有 Adapter (用于 UnifiedTrainingOrchestrator 注册)"""
        return dict(self._adapters)

    def state_dict(self) -> Dict[str, Any]:
        """保存状态 (只保存自主训练部分, 不保存 SOTA 权重)"""
        sd = {}
        for name, adapter in self._adapters.items():
            # 只保存 projection / norm 层, 不保存 SOTA backbone 权重
            if isinstance(adapter, SafeBackboneAdapter):
                if adapter.projection is not None and not isinstance(adapter.projection, nn.Identity):
                    sd[f"{name}.projection"] = adapter.projection.state_dict()
                if adapter.norm is not None:
                    sd[f"{name}.norm"] = adapter.norm.state_dict()
            elif isinstance(adapter, EmbeddingAdapter):
                if adapter.projection is not None and not isinstance(adapter.projection, nn.Identity):
                    sd[f"{name}.projection"] = adapter.projection.state_dict()
                if adapter.norm is not None:
                    sd[f"{name}.norm"] = adapter.norm.state_dict()
        sd["_configs"] = {n: vars(c) for n, c in self._configs.items()}
        return sd

    def load_state_dict(self, state: Dict[str, Any]):
        """加载状态 (只加载自主训练部分)"""
        loaded = 0
        for name, adapter in self._adapters.items():
            proj_key = f"{name}.projection"
            norm_key = f"{name}.norm"
            if isinstance(adapter, SafeBackboneAdapter):
                if proj_key in state and adapter.projection is not None and not isinstance(adapter.projection, nn.Identity):
                    adapter.projection.load_state_dict(state[proj_key])
                    loaded += 1
                if norm_key in state and adapter.norm is not None:
                    adapter.norm.load_state_dict(state[norm_key])
                    loaded += 1
            elif isinstance(adapter, EmbeddingAdapter):
                if proj_key in state and adapter.projection is not None and not isinstance(adapter.projection, nn.Identity):
                    adapter.projection.load_state_dict(state[proj_key])
                    loaded += 1
                if norm_key in state and adapter.norm is not None:
                    adapter.norm.load_state_dict(state[norm_key])
                    loaded += 1
        logger.info("AdapterRegistry 加载 %d 个子模块状态", loaded)
        return loaded

    def summary(self) -> str:
        """打印所有 Adapter 的摘要信息"""
        lines = ["=" * 60, "AdapterRegistry Summary", "=" * 60]
        for name, adapter in self._adapters.items():
            cfg = self._configs.get(name)
            total_params = sum(p.numel() for p in adapter.parameters())
            trainable_params = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
            lines.append(
                f"  [{name}] type={cfg.adapter_type if cfg else '?'}, "
                f"mode={cfg.mode if cfg else '?'}, "
                f"total_params={total_params}, trainable={trainable_params}"
            )
        lines.append("=" * 60)
        return "\n".join(lines)


def create_default_registry(
    vision_feature_dim: int = 128,
    text_embed_dim: int = 128,
    vocab_size: int = 500,
    device: str = "cpu",
) -> AdapterRegistry:
    """
    工厂函数：创建默认的 Adapter Registry (全部使用自主轻量级 Adapter)

    Returns:
        包含 "vision_backbone" 和 "text_embedding" 两个 Adapter 的 Registry
    """
    from common.L4_1_models.sensory.backbone_adapter import LightweightBackboneAdapter
    from common.L4_1_models.matrix.embedding_adapter import LightweightEmbeddingAdapter

    registry = AdapterRegistry()

    vision_adapter = LightweightBackboneAdapter(
        feature_dim=vision_feature_dim,
        freeze_backbone=False,
        device=device,
    )
    registry.register_backbone("vision_backbone", vision_adapter, mode="lightweight")

    text_adapter = LightweightEmbeddingAdapter(
        vocab_size=vocab_size,
        embed_dim=text_embed_dim,
        freeze_embedding=False,
        device=device,
    )
    registry.register_embedding("text_embedding", text_adapter, mode="lightweight")

    logger.info("默认 AdapterRegistry 创建完成: vision + text")
    return registry
