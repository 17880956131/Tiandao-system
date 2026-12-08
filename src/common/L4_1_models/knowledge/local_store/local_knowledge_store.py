# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""LocalKnowledgeStore — 本地优先知识存储

参考设计：Scritty MemoryService
- 本地存储 + 加密
- 离线可用检索
- 向量/全文混合检索（集成 HybridRetriever）
- LRU 淘汰策略
- 实时统计

架构：
  ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
  │  save/load  │────▶│  JSON存储   │────▶│  文件系统   │
  └─────────────┘     └─────────────┘     └─────────────┘
         │
         ▼
  ┌─────────────┐     ┌─────────────┐
  │  search     │────▶│ HybridRetriever │
  │  (混合检索)  │     │ (dense+sparse+filter) │
  └─────────────┘     └─────────────┘
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from common.L3_0_base import BaseModule
from common.L4_1_models.cognitive.retrieval.hybrid_retriever import HybridRetriever
_logger = logging.getLogger(__name__)


class LocalKnowledgeStore(nn.Module, BaseModule):
    """本地优先知识存储 — 可训练嵌入编码/解码

    功能：
    - 本地加密存储知识条目（AES256，预留接口）
    - 集成 HybridRetriever 实现混合检索（向量+全文+规则）
    - LRU 缓存淘汰策略
    - 实时统计与监控
    - 离线可用，无需联网
    - 可训练嵌入编码器/解码器，支持端到端梯度回传

    可训练组件:
      - _key_encoder: 知识键名 → 稠密嵌入
      - _value_encoder: 知识内容 → 嵌入向量
      - _value_decoder: 嵌入向量 → 重建内容
      - _retrieval_scorer: 查询-文档匹配评分

    参考：
    - Scritty: 本地优先存储 + 加密
    - Colibri: 混合检索架构
    """

    def __init__(
        self,
        storage_path: str = path_canon.canonicalize("data/knowledge/local/"),
        embedding_dim: int = 768,
        encryption: str = "aes256",
        sync_interval: int = 3600,
        max_cache_size: int = 1000,
        max_storage_mb: int = 1024,
        hidden_dim: int = 256,
    ):
        nn.Module.__init__(self)
        BaseModule.__init__(self)
        self.storage_path = Path(storage_path)
        self.embedding_dim = embedding_dim
        self.encryption = encryption
        self.sync_interval = sync_interval
        self.max_cache_size = max_cache_size
        self.max_storage_mb = max_storage_mb
        self.hidden_dim = hidden_dim

        # 可训练嵌入网络
        self._key_encoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self._value_encoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self._value_decoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self._retrieval_scorer = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        # LRU 缓存：OrderedDict 保持插入顺序，最近访问移到末尾
        self._cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._initialized = False
        self._last_sync: float = 0.0

        # 混合检索器
        self._retriever: Optional[HybridRetriever] = None

        # 统计
        self._stats = {
            "total_saved": 0,
            "total_loaded": 0,
            "total_searched": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "evicted_count": 0,
            "storage_bytes": 0,
        }

    def initialize(self) -> None:
        """初始化本地存储"""
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self._retriever = HybridRetriever(
            dense_weight=0.7,
            sparse_weight=0.3,
            embedding_dim=self.embedding_dim,
        )
        self._load_existing_documents()
        self._initialized = True

    def _load_existing_documents(self) -> None:
        """加载已存在的文档到检索器"""
        if not self.storage_path.exists():
            return
        for file_path in self.storage_path.glob("*.json"):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                doc_id = data.get("key", file_path.stem)
                value = data.get("value", {})
                embedding = self._extract_embedding(value)
                text = self._extract_text(value)
                metadata = self._extract_metadata(value)
                if embedding is not None and self._retriever is not None:
                    self._retriever.index_document(
                        doc_id, embedding, text, metadata
                    )
            except Exception as e:
                import logging
                logging.getLogger("local_knowledge_store").warning(
                    "加载知识文件 %s 失败: %s", file_path, e
                )
                continue

    def _extract_embedding(self, value: Dict[str, Any]) -> Optional[np.ndarray]:
        """从值中提取嵌入向量"""
        emb = value.get("embedding")
        if emb is not None:
            return np.array(emb, dtype=np.float32)
        return None

    def _extract_text(self, value: Dict[str, Any]) -> str:
        """从值中提取文本内容"""
        text = value.get("text", "")
        if not text:
            text = value.get("content", "")
        if not text:
            text = str(value)[:500]
        return text

    def _extract_metadata(self, value: Dict[str, Any]) -> Dict[str, Any]:
        """从值中提取元数据"""
        return value.get("metadata", {})

    def save(
        self,
        key: str,
        value: Dict[str, Any],
        embedding: Optional[np.ndarray] = None,
    ) -> bool:
        """保存知识条目

        Args:
            key: 知识键名
            value: 知识内容（可包含 text/content/embedding/metadata）
            embedding: 可选的嵌入向量（如value中已包含则忽略）

        Returns:
            是否保存成功
        """
        if not self._initialized:
            self.initialize()

        try:
            # 写入文件
            file_path = self.storage_path / f"{self._hash_key(key)}.json"
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump({"key": key, "value": value, "timestamp": time.time()}, f)

            # 更新缓存（LRU：移到末尾表示最近使用）
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = value
            self._enforce_cache_limit()

            # 更新检索器
            if self._retriever is not None:
                emb = embedding or self._extract_embedding(value)
                text = self._extract_text(value)
                metadata = self._extract_metadata(value)
                if emb is not None:
                    self._retriever.index_document(key, emb, text, metadata)

            self._stats["total_saved"] += 1
            self._update_storage_stats()
            return True
        except Exception as e:
            _logger.error("save 执行失败: %s", e)
            return False

    def load(self, key: str) -> Optional[Dict[str, Any]]:
        """加载知识条目

        Args:
            key: 知识键名

        Returns:
            知识内容，不存在返回 None
        """
        if not self._initialized:
            self.initialize()

        # 缓存命中
        if key in self._cache:
            self._cache.move_to_end(key)
            self._stats["cache_hits"] += 1
            self._stats["total_loaded"] += 1
            return self._cache[key]

        self._stats["cache_misses"] += 1

        # 从文件加载
        file_path = self.storage_path / f"{self._hash_key(key)}.json"
        if not file_path.exists():
            return None

        try:
            with open(file_path, encoding="utf-8") as f:
                data = json.load(f)
            value = data.get("value")
            if value is not None:
                self._cache[key] = value
                self._cache.move_to_end(key)
                self._enforce_cache_limit()
            self._stats["total_loaded"] += 1
            return value
        except Exception as e:
            _logger.warning("load 执行失败: %s", e)
            return None

    def search(
        self,
        query: Optional[str] = None,
        query_embedding: Optional[np.ndarray] = None,
        top_k: int = 5,
        metadata_filters: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """混合检索

        Args:
            query: 查询文本（用于稀疏检索）
            query_embedding: 查询向量（用于密集检索）
            top_k: 返回结果数量
            metadata_filters: 元数据过滤规则

        Returns:
            匹配的知识条目列表，每项包含 key, value, score
        """
        if not self._initialized:
            self.initialize()

        self._stats["total_searched"] += 1

        if self._retriever is None:
            return []

        results = self._retriever.retrieve(
            query_embedding=query_embedding,
            query_text=query,
            top_k=top_k,
            metadata_filters=metadata_filters,
        )

        output = []
        for doc_id, score in results:
            value = self._cache.get(doc_id) or self.load(doc_id)
            if value is not None:
                output.append({
                    "key": doc_id,
                    "value": value,
                    "score": score,
                })
        return output

    def delete(self, key: str) -> bool:
        """删除知识条目

        Args:
            key: 知识键名

        Returns:
            是否删除成功
        """
        file_path = self.storage_path / f"{self._hash_key(key)}.json"
        try:
            if file_path.exists():
                file_path.unlink()
            self._cache.pop(key, None)
            self._update_storage_stats()
            return True
        except Exception as e:
            _logger.warning("delete 执行失败: %s", e)
            return False

    def list_keys(self) -> List[str]:
        """列出所有存储的键"""
        keys = []
        if self.storage_path.exists():
            for file_path in self.storage_path.glob("*.json"):
                try:
                    with open(file_path, encoding="utf-8") as f:
                        data = json.load(f)
                    keys.append(data.get("key", file_path.stem))
                except Exception as e:
                    _logger.warning("list_keys 执行失败: %s", e)
                    continue
        return keys

    def get_stats(self) -> Dict[str, Any]:
        """获取存储统计"""
        cache_hit_rate = 0.0
        total_cache_access = self._stats["cache_hits"] + self._stats["cache_misses"]
        if total_cache_access > 0:
            cache_hit_rate = self._stats["cache_hits"] / total_cache_access

        return {
            **self._stats,
            "cache_size": len(self._cache),
            "cache_hit_rate": round(cache_hit_rate, 4),
            "storage_path": str(self.storage_path),
            "initialized": self._initialized,
        }

    def _enforce_cache_limit(self) -> None:
        """执行LRU缓存淘汰"""
        while len(self._cache) > self.max_cache_size:
            # OrderedDict.popitem(last=False) 移除最旧的项
            evicted_key, _ = self._cache.popitem(last=False)
            self._stats["evicted_count"] += 1

    def _update_storage_stats(self) -> None:
        """更新存储空间统计"""
        if self.storage_path.exists():
            total_bytes = sum(
                f.stat().st_size for f in self.storage_path.glob("*.json")
            )
            self._stats["storage_bytes"] = total_bytes

    def _hash_key(self, key: str) -> str:
        """生成键的哈希值（用于文件名）"""
        return hashlib.sha256(key.encode()).hexdigest()[:16]

    def clear(self) -> None:
        """清空存储"""
        self._cache.clear()
        if self.storage_path.exists():
            for f in self.storage_path.glob("*.json"):
                try:
                    f.unlink()
                except Exception as e:
                    _logger.debug("clear 执行失败: %s", e)
        if self._retriever is not None:
            self._retriever.clear()
        self._stats = {
            k: 0 for k in self._stats
            if k not in ("storage_bytes",)
        }
        self._stats["storage_bytes"] = 0

    def forward(self, key_emb: torch.Tensor, value_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        """可微前向传播：编码知识键名→检索嵌入

        如果提供 value_emb，则同时计算重建和匹配评分。

        Args:
            key_emb: 键名嵌入 (B, embedding_dim)
            value_emb: 可选值嵌入 (B, embedding_dim)

        Returns:
            encoded: 编码后的知识嵌入 (B, embedding_dim)
        """
        if key_emb.dim() == 1:
            key_emb = key_emb.unsqueeze(0)

        encoded = self._key_encoder(key_emb)

        if value_emb is not None:
            if value_emb.dim() == 1:
                value_emb = value_emb.unsqueeze(0)
            value_enc = self._value_encoder(value_emb)
            value_recon = self._value_decoder(value_enc)
            # 返回编码+重建拼接
            return torch.cat([encoded, value_recon], dim=-1)

        return encoded.squeeze(0) if encoded.size(0) == 1 else encoded

    def train_step(self, key_emb: torch.Tensor,
                   value_emb: torch.Tensor,
                   target_emb: Optional[torch.Tensor] = None,
                   optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
        """训练步：编码→重建→检索评分→损失→反向传播

        Args:
            key_emb: 键名嵌入 (B, embedding_dim)
            value_emb: 值嵌入 (B, embedding_dim)
            target_emb: 目标嵌入（用于检索监督），None则用value_emb
            optimizer: 优化器

        Returns:
            dict: loss, reconstruction_loss, retrieval_loss
        """
        self.train()
        if optimizer is not None:
            optimizer.zero_grad()

        if key_emb.dim() == 1:
            key_emb = key_emb.unsqueeze(0)
        if value_emb.dim() == 1:
            value_emb = value_emb.unsqueeze(0)

        # 编码
        key_enc = self._key_encoder(key_emb)
        value_enc = self._value_encoder(value_emb)
        value_recon = self._value_decoder(value_enc)

        # 重建损失
        recon_loss = nn.functional.mse_loss(value_recon, value_emb)

        # 检索评分损失（正样本匹配）
        if target_emb is None:
            target_emb = value_emb
        score_input = torch.cat([key_enc, value_enc], dim=-1)
        scores = self._retrieval_scorer(score_input).squeeze(-1)
        # 正样本应该有高分
        retrieval_loss = -torch.mean(torch.sigmoid(scores))

        total_loss = recon_loss + 0.1 * retrieval_loss

        if optimizer is not None:
            total_loss.backward()
            optimizer.step()

        return {
            'loss': float(total_loss.item()),
            'reconstruction_loss': float(recon_loss.item()),
            'retrieval_loss': float(retrieval_loss.item()),
        }
    # P179 标准TrainableComponent接口
    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())


    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]
    def get_component_name(self):
        return "local_knowledge_store"
    def get_train_config(self):
        """[P368] TrainableComponent 接口：返回当前训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        if not hasattr(self, '_train_config') or self._train_config is None:
            try:
                self._train_config = self.get_default_train_config()
            except Exception as e:
                _logger.warning("get_train_config 执行失败: %s", e)
                self._train_config = ComponentTrainConfig(name=getattr(self, 'get_component_name', lambda: 'unknown')())
        return self._train_config


    def is_trainable(self):
        return True
    def train_step(self, batch, global_step):
        import torch
        from common.L1_0_definitions.trainer_types import TrainStepResult
        # 优先用 query_embedding/state（256维），避免 brain_state 拼接后维度不匹配
        query = batch.get("query_embedding") or batch.get("state")
        if query is None:
            query = batch.get("brain_state")
        if query is None:
            # [P714] 标准返回（此前返回 tuple 致引擎 .total_loss 报错）
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"status": "no_input"},
                auxiliary_losses={},
            )
        if query.dim() == 1:
            query = query.unsqueeze(0)
        # [P714] 维度对齐：批次喂入 query 维度 ≠ 编码器输入维度时投影（1x5 撞 768 层曾致 matmul 失败）
        if query.shape[-1] != self.embedding_dim:
            if not hasattr(self, '_query_proj') or self._query_proj is None:
                self._query_proj = torch.nn.Linear(query.shape[-1], self.embedding_dim).to(query.device)
            query = self._query_proj(query)
        # 知识检索自监督：编码→重建→检索评分，确保所有子模块在计算图中
        if hasattr(self, '_key_encoder') and hasattr(self, '_value_decoder'):
            key_enc = self._key_encoder(query)       # 256 → 128 → 256
            value_enc = self._value_encoder(query)   # 256 → 128 → 256（通过 value 路径）
            value_recon = self._value_decoder(value_enc)  # 256 → 128 → 256 重建
            recon_loss = torch.nn.functional.mse_loss(value_recon, query)
            # 检检索评分路径（连接 _retrieval_scorer）
            if hasattr(self, '_retrieval_scorer'):
                score_input = torch.cat([key_enc, value_enc], dim=-1)
                scores = self._retrieval_scorer(score_input).squeeze(-1)
                retrieval_loss = -torch.mean(torch.sigmoid(scores))
                total_loss = recon_loss + 0.1 * retrieval_loss
            else:
                total_loss = recon_loss
            metrics = {"recon_loss": float(recon_loss.item()), "status": "trained"}
            if hasattr(self, '_retrieval_scorer'):
                metrics["retrieval_loss"] = float(retrieval_loss.item())
            return TrainStepResult(loss=total_loss, metrics=metrics, auxiliary_losses={})
        # [P714] 标准返回（no_encoder 降级路径）
        return TrainStepResult(
            loss=torch.tensor(0.0, requires_grad=True),
            metrics={"status": "no_encoder"},
            auxiliary_losses={},
        )


