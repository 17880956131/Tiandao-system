# -*- coding: utf-8 -*-
"""
EmbeddingAdapter — SOTA 语言 Embedding 安全嫁接适配器

设计哲学 (Phase 2: 分层嫁接):
  - 不直接集成阿里模型/LLaMA 的"对话头"或"完整 Transformer"
  - 只集成它们的"Embedding 层 + 前几层 Transformer"作为通用语义皮层
  - 通过抽象基类统一接口，未来可无缝切换 SOTA 模型
  - 不下载任何预训练权重 (规避侵权风险)，仅提供接口规范

使用模式:
  # 阶段一 (当前): 使用自研随机初始化 Embedding
  adapter = LightweightEmbeddingAdapter(vocab_size=500, embed_dim=128)

  # 阶段二 (未来): 替换为 SOTA Embedding
  adapter = LLMEmbeddingAdapter(weights="path/to/llama-embedding.safetensors")
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Any

import torch
import torch.nn as nn

logger = logging.getLogger("EmbeddingAdapter")


class EmbeddingAdapter(ABC, nn.Module):
    """
    语言 Embedding 安全适配器抽象基类

    核心契约:
      1. 输入: token_ids (B, L) LongTensor
      2. 输出: token_embeddings (B, L, embed_dim) FloatTensor
      3. 可选 freeze: 是否冻结 Embedding 参数 (避免破坏 SOTA 预训练)
      4. 必须提供 projection: 把任意维度的 SOTA Embedding 投影到 embed_dim
    """

    def __init__(
        self,
        vocab_size: int = 500,
        embed_dim: int = 128,
        freeze_embedding: bool = True,
        device: str = "cpu",
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.freeze_embedding = freeze_embedding
        self.device = device

        # 子类必须填充
        self.embedding: Optional[nn.Module] = None
        self.source_embed_dim: int = 0
        self.source_name: str = "unknown"

        # 投影层: source_embed_dim → embed_dim
        # 这层是本系统自主训练的，不涉及任何第三方权重
        self.projection: Optional[nn.Linear] = None
        self.norm: Optional[nn.LayerNorm] = None

        self._build_projection()

    @abstractmethod
    def _build_embedding(self) -> nn.Module:
        """子类必须实现：构建具体的 Embedding 层"""
        raise NotImplementedError

    def _build_projection(self):
        """构建投影层：source_embed_dim → embed_dim"""
        if self.source_embed_dim > 0 and self.source_embed_dim != self.embed_dim:
            self.projection = nn.Linear(self.source_embed_dim, self.embed_dim)
            self.norm = nn.LayerNorm(self.embed_dim)
            logger.info(
                "[%s] 投影层: %d → %d",
                self.source_name, self.source_embed_dim, self.embed_dim,
            )
        elif self.source_embed_dim == self.embed_dim:
            self.projection = nn.Identity()
            self.norm = nn.LayerNorm(self.embed_dim)
        else:
            self.projection = None
            self.norm = None

    def set_embedding(self, embedding: nn.Module, source_dim: int, name: str):
        """由子类在 _build_embedding 完成后调用此方法注册"""
        self.embedding = embedding
        self.source_embed_dim = source_dim
        self.source_name = name
        if self.freeze_embedding:
            for p in self.embedding.parameters():
                p.requires_grad = False
            logger.info("[%s] embedding 已冻结", name)
        self._build_projection()
        self.to(self.device)

    def encode_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        编码 token 序列为 Embedding 向量

        Args:
            token_ids: (B, L) LongTensor, 值域 [0, vocab_size)

        Returns:
            (B, L, embed_dim) FloatTensor
        """
        if self.embedding is None:
            raise RuntimeError("embedding 未构建，请先调用 set_embedding()")

        # Embedding 查找
        with torch.set_grad_enabled(not self.freeze_embedding):
            raw_embeds = self.embedding(token_ids)  # (B, L, source_embed_dim)

        # 投影到统一维度
        if self.projection is not None:
            projected = self.projection(raw_embeds)
        else:
            projected = raw_embeds

        # 归一化
        if self.norm is not None:
            projected = self.norm(projected)

        return projected

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.encode_tokens(token_ids)

    def get_trainable_params(self) -> List[nn.Parameter]:
        """获取可训练参数 (只有 projection 层)"""
        params = []
        if isinstance(self.projection, nn.Linear):
            params.extend(self.projection.parameters())
        if self.norm is not None:
            params.extend(self.norm.parameters())
        return params


class LightweightEmbeddingAdapter(EmbeddingAdapter):
    """
    自研轻量级 Embedding 适配器 (当前阶段默认使用)

    - 全自主设计，零侵权风险
    - 标准 nn.Embedding
    - 适合小词汇表 (500字) 和 CPU 训练
    """

    def __init__(
        self,
        vocab_size: int = 500,
        embed_dim: int = 128,
        freeze_embedding: bool = False,
        device: str = "cpu",
    ):
        super().__init__(vocab_size, embed_dim, freeze_embedding, device)
        self._build_embedding()

    def _build_embedding(self) -> nn.Module:
        """构建自研 nn.Embedding"""
        embedding = nn.Embedding(self.vocab_size, self.embed_dim)
        self.set_embedding(embedding, source_dim=self.embed_dim, name="LightweightEmbedding")
        return embedding


class DegradedLLMEmbeddingAdapter(EmbeddingAdapter):
    """
    LLM Embedding 离线兜底适配器 (规范名；旧名 StubLLMEmbeddingAdapter 为兼容别名；未来阶段使用)

    - 不实际加载任何 LLM 权重 (规避侵权风险)
    - 仅演示"如何接入" SOTA Embedding 的接口规范
    - 当用户拥有合法授权的 LLaMA/阿里/Qwen 权重时，
      只需将 self._build_embedding() 替换为真实实现即可
    """

    def __init__(
        self,
        llm_type: str = "qwen",
        vocab_size: int = 152064,  # Qwen 词表大小
        embed_dim: int = 128,
        weights_path: Optional[str] = None,
        freeze_embedding: bool = True,
        device: str = "cpu",
    ):
        self.llm_type = llm_type
        self.weights_path = weights_path
        # 调用父类时需要给一个 source_embed_dim 临时值
        super().__init__(vocab_size, embed_dim, freeze_embedding, device)
        self._build_embedding()

    def _build_embedding(self) -> nn.Module:
        """
        桩实现：仅当用户提供合法授权的 LLM 权重时才真正加载

        未来真实实现示例 (用户自行提供合规权重时启用):
        if self.llm_type == "qwen" and self.weights_path:
            from safetensors.torch import load_file
            state_dict = load_file(self.weights_path)
            # 提取 embedding 层权重
            embed_weight = state_dict["model.embed_tokens.weight"]
            embedding = nn.Embedding.from_pretrained(
                embed_weight, freeze=self.freeze_embedding
            )
        elif self.llm_type == "llama" and self.weights_path:
            from safetensors.torch import load_file
            state_dict = load_file(self.weights_path)
            embed_weight = state_dict["model.embed_tokens.weight"]
            embedding = nn.Embedding.from_pretrained(
                embed_weight, freeze=self.freeze_embedding
            )
        else:
            raise ValueError(f"未提供合规的 LLM 权重: {self.llm_type}")
        """
        # 当前为安全桩: 不加载任何第三方权重
        logger.warning(
            "[StubLLM] 未加载真实 LLM 权重 (llm_type=%s, weights=%s). "
            "这是安全桩实现，需要提供合规授权的权重文件才能启用。",
            self.llm_type,
            self.weights_path or "<未提供>",
        )
        # 退化为自研 nn.Embedding，但记录原始期望的维度
        fallback = nn.Embedding(self.vocab_size, self.embed_dim)
        self.set_embedding(fallback, source_dim=self.embed_dim, name=f"StubLLM-{self.llm_type}")
        return fallback


def get_embedding_adapter(
    mode: str = "lightweight",
    vocab_size: int = 500,
    embed_dim: int = 128,
    llm_weights_path: Optional[str] = None,
    freeze_embedding: bool = True,
    device: str = "cpu",
) -> EmbeddingAdapter:
    """
    Embedding 适配器工厂函数

    Args:
        mode: "lightweight" (自主) | "stub_llm" (LLM 桩)
        vocab_size: 词表大小
        embed_dim: 输出维度
        llm_weights_path: LLM 权重文件路径 (需用户自行确保合规授权)
        freeze_embedding: 是否冻结 Embedding
        device: 设备

    Returns:
        EmbeddingAdapter 实例
    """
    if mode == "lightweight":
        return LightweightEmbeddingAdapter(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            freeze_embedding=freeze_embedding,
            device=device,
        )
    elif mode == "stub_llm":
        return DegradedLLMEmbeddingAdapter(
            llm_type="qwen" if llm_weights_path is None else "custom",
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            weights_path=llm_weights_path,
            freeze_embedding=freeze_embedding,
            device=device,
        )
    else:
        raise ValueError(f"未知的 embedding 模式: {mode}")


# 兼容别名：旧名 / 既有 import 继续指向本 LLM Embedding 离线兜底适配器。
StubLLMEmbeddingAdapter = DegradedLLMEmbeddingAdapter
