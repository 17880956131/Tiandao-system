# -*- coding: utf-8 -*-
"""多模态概念对齐器 — 一个概念绑定语义+视觉+听觉+触觉，统一256维空间

设计目标（2026-08-28 用户要求）：
  一个概念 = 语义向量 + 视觉图像 + 声音来源 + 触觉感知
  所有模态编码到统一256维latent空间，同一概念的不同模态嵌入相互接近。

架构：
  MultimodalConceptAligner
    ├─ concept_embeddings: Dict[str, np.ndarray]  概念名→统一256维嵌入
    ├─ concept_samples: Dict[str, Dict[str, list]]  概念名→各模态样本列表
    ├─ unified_encoder: UnifiedMultimodalEncoder  共享编码器
    ├─ align(concept, modality, data)  绑定模态样本到概念
    ├─ retrieve(modality, data, top_k)  跨模态概念检索
    ├─ train_step()  对比学习对齐训练
    └─ get_concept_multimodal(concept)  获取概念的所有模态表示

核心机制：
  - 每个概念有一个"原型嵌入"（prototype），是该概念所有模态样本的均值
  - 对比损失：同一概念的模态样本→原型接近，不同概念的原型远离
  - 检索：任意模态输入编码后，找最近的概念原型
"""
from __future__ import annotations

import logging
import os
import json
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class MultimodalConcept:
    """单个多模态概念 — 绑定语义+视觉+听觉+触觉"""

    def __init__(self, name: str, embedding_dim: int = 256):
        self.name = name
        self.embedding_dim = embedding_dim
        # 概念原型嵌入（所有模态样本的均值）
        self.prototype: np.ndarray = np.zeros(embedding_dim, dtype=np.float32)
        # 各模态样本列表
        self.samples: Dict[str, List[np.ndarray]] = {
            "semantic": [],   # 语义文本编码
            "vision": [],     # 视觉图像编码
            "audio": [],      # 声音编码
            "touch": [],      # 触觉编码
        }
        # 元数据
        self.metadata: Dict[str, Any] = {
            "created_at": time.time(),
            "access_count": 0,
            "last_access": 0,
        }

    def add_sample(self, modality: str, embedding: np.ndarray) -> None:
        """添加一个模态样本，并更新原型"""
        if modality not in self.samples:
            self.samples[modality] = []
        emb = np.asarray(embedding, dtype=np.float32).flatten()
        if emb.size != self.embedding_dim:
            emb = np.pad(emb, (0, max(0, self.embedding_dim - emb.size)))[:self.embedding_dim]
        self.samples[modality].append(emb)
        # 最多保留20个样本/模态，防止内存膨胀
        if len(self.samples[modality]) > 20:
            self.samples[modality].pop(0)
        self._update_prototype()

    def _update_prototype(self) -> None:
        """更新原型嵌入 = 所有模态所有样本的均值"""
        all_samples = []
        for mod_samples in self.samples.values():
            all_samples.extend(mod_samples)
        if all_samples:
            self.prototype = np.mean(all_samples, axis=0).astype(np.float32)
            # 归一化
            norm = np.linalg.norm(self.prototype)
            if norm > 0:
                self.prototype = self.prototype / norm

    def get_modality_embedding(self, modality: str) -> Optional[np.ndarray]:
        """获取某模态的平均嵌入（无样本返回None）"""
        samples = self.samples.get(modality, [])
        if not samples:
            return None
        return np.mean(samples, axis=0).astype(np.float32)

    def has_modality(self, modality: str) -> bool:
        return bool(self.samples.get(modality))

    def modality_count(self) -> Dict[str, int]:
        return {k: len(v) for k, v in self.samples.items() if v}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "prototype": self.prototype.tolist(),
            "samples": {k: [v.tolist() for v in vals] for k, vals in self.samples.items() if vals},
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], embedding_dim: int = 256) -> "MultimodalConcept":
        concept = cls(name=data["name"], embedding_dim=embedding_dim)
        concept.prototype = np.array(data.get("prototype", np.zeros(embedding_dim)), dtype=np.float32)
        for mod, vals in data.get("samples", {}).items():
            concept.samples[mod] = [np.array(v, dtype=np.float32) for v in vals]
        concept.metadata.update(data.get("metadata", {}))
        return concept


class MultimodalConceptAligner:
    """多模态概念对齐器 — 概念绑定语义+视觉+听觉+触觉

    全局单例，全脑模型共享。
    """

    _instance: Optional["MultimodalConceptAligner"] = None
    _lock = __import__("threading").Lock()

    def __init__(self, embedding_dim: int = 256, storage_path: Optional[str] = None):
        self.embedding_dim = embedding_dim
        self.concepts: Dict[str, MultimodalConcept] = {}
        self._encoder = None  # 懒加载UnifiedMultimodalEncoder
        self._storage_path = storage_path or os.path.join(
            "data", "knowledge", "multimodal_concepts.json"
        )
        self._train_stats = {"align_steps": 0, "last_loss": 0.0}

    @classmethod
    def get_instance(cls, embedding_dim: int = 256) -> "MultimodalConceptAligner":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls(embedding_dim=embedding_dim)
        return cls._instance

    # ══════════════════════════════════════════════════════════
    # 编码器懒加载
    # ══════════════════════════════════════════════════════════

    def _get_encoder(self):
        if self._encoder is None:
            from common.L4_1_models.integrations.unified_multimodal_encoder import get_unified_encoder
            self._encoder = get_unified_encoder(latent_dim=self.embedding_dim)
        return self._encoder

    def _encode(self, modality: str, data: Any) -> np.ndarray:
        """用统一编码器编码任意模态数据→256维嵌入"""
        enc = self._get_encoder()
        if modality == "semantic":
            # 语义文本：用hash+投影编码（无文本编码器时的降级）
            if isinstance(data, str):
                # 简单文本编码：字符hash→256维
                h = __import__("hashlib").sha256(data.encode("utf-8")).digest()
                vec = np.zeros(self.embedding_dim, dtype=np.float32)
                for i in range(self.embedding_dim):
                    vec[i] = (h[i % len(h)] / 255.0 - 0.5) * 0.5
                return vec
            return np.asarray(data, dtype=np.float32).flatten()[:self.embedding_dim]
        elif modality == "vision":
            return enc.encode_vision(data)
        elif modality == "audio":
            return enc.encode_audio(data)
        elif modality == "touch":
            return enc.encode_touch(data)
        else:
            # 未知模态：尝试直接当作向量
            arr = np.asarray(data, dtype=np.float32).flatten()
            if arr.size >= self.embedding_dim:
                return arr[:self.embedding_dim]
            return np.pad(arr, (0, self.embedding_dim - arr.size))

    # ══════════════════════════════════════════════════════════
    # 概念管理
    # ══════════════════════════════════════════════════════════

    def create_concept(self, name: str) -> MultimodalConcept:
        """创建新概念（已存在则返回现有）"""
        if name not in self.concepts:
            self.concepts[name] = MultimodalConcept(name, self.embedding_dim)
            logger.info("新概念创建: %s", name)
        return self.concepts[name]

    def align(self, concept_name: str, modality: str, data: Any) -> MultimodalConcept:
        """绑定模态样本到概念

        Args:
            concept_name: 概念名（如"猫"、"汽车"、"你好"）
            modality: semantic / vision / audio / touch
            data: 该模态的原始数据（文本、图像、音频波形、触觉坐标）
        """
        concept = self.create_concept(concept_name)
        embedding = self._encode(modality, data)
        concept.add_sample(modality, embedding)
        concept.metadata["access_count"] += 1
        concept.metadata["last_access"] = time.time()
        return concept

    def align_multimodal(self, concept_name: str,
                         semantic: Optional[str] = None,
                         vision: Optional[Any] = None,
                         audio: Optional[Any] = None,
                         touch: Optional[Any] = None) -> MultimodalConcept:
        """一次性绑定多个模态到同一概念"""
        concept = self.create_concept(concept_name)
        if semantic is not None:
            concept.add_sample("semantic", self._encode("semantic", semantic))
        if vision is not None:
            concept.add_sample("vision", self._encode("vision", vision))
        if audio is not None:
            concept.add_sample("audio", self._encode("audio", audio))
        if touch is not None:
            concept.add_sample("touch", self._encode("touch", touch))
        concept.metadata["access_count"] += 1
        concept.metadata["last_access"] = time.time()
        return concept

    # ══════════════════════════════════════════════════════════
    # 跨模态检索
    # ══════════════════════════════════════════════════════════

    def retrieve(self, modality: str, data: Any,
                 top_k: int = 5) -> List[Tuple[str, float]]:
        """跨模态概念检索：给定任意模态输入，找最接近的概念

        Returns:
            [(concept_name, similarity), ...] 按相似度降序
        """
        if not self.concepts:
            return []
        query = self._encode(modality, data)
        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            return []
        query = query / query_norm

        scores = []
        for name, concept in self.concepts.items():
            proto_norm = np.linalg.norm(concept.prototype)
            if proto_norm == 0:
                continue
            sim = float(np.dot(query, concept.prototype / proto_norm))
            scores.append((name, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def retrieve_by_embedding(self, embedding: np.ndarray,
                              top_k: int = 5) -> List[Tuple[str, float]]:
        """直接用嵌入向量检索"""
        if not self.concepts:
            return []
        query = np.asarray(embedding, dtype=np.float32).flatten()
        norm = np.linalg.norm(query)
        if norm == 0:
            return []
        query = query / norm

        scores = []
        for name, concept in self.concepts.items():
            proto_norm = np.linalg.norm(concept.prototype)
            if proto_norm == 0:
                continue
            sim = float(np.dot(query, concept.prototype / proto_norm))
            scores.append((name, sim))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    # ══════════════════════════════════════════════════════════
    # 对比学习对齐训练
    # ══════════════════════════════════════════════════════════

    def train_step(self, temperature: float = 0.07) -> Dict[str, float]:
        """对比学习训练步骤

        对所有有≥2个模态的概念，计算InfoNCE损失：
        - 正样本：同一概念的不同模态样本对
        - 负样本：不同概念的原型
        """
        if len(self.concepts) < 2:
            return {"loss": 0.0, "aligned_concepts": 0, "message": "概念不足2个，跳过训练"}

        # 收集所有有≥2个模态的概念
        trainable = []
        for name, concept in self.concepts.items():
            active_mods = [m for m, s in concept.samples.items() if s]
            if len(active_mods) >= 2:
                trainable.append(concept)

        if not trainable:
            return {"loss": 0.0, "aligned_concepts": 0, "message": "无多模态概念"}

        total_loss = 0.0
        pair_count = 0

        for concept in trainable:
            active_mods = [m for m, s in concept.samples.items() if s]
            # 对每对模态计算对比损失
            for i, mod_i in enumerate(active_mods):
                for mod_j in active_mods[i+1:]:
                    # 取每个模态的最新样本
                    emb_i = concept.samples[mod_i][-1]
                    emb_j = concept.samples[mod_j][-1]

                    # 正样本相似度
                    pos_sim = float(np.dot(emb_i, emb_j) /
                                    (np.linalg.norm(emb_i) * np.linalg.norm(emb_j) + 1e-8))

                    # 负样本：与其他概念原型的相似度
                    neg_sims = []
                    for other_name, other in self.concepts.items():
                        if other_name == concept.name:
                            continue
                        proto_norm = np.linalg.norm(other.prototype)
                        if proto_norm > 0:
                            neg_sim = float(np.dot(emb_i, other.prototype / proto_norm))
                            neg_sims.append(neg_sim)

                    # InfoNCE损失
                    if neg_sims:
                        logits = np.array([pos_sim] + neg_sims) / temperature
                        logits = logits - np.max(logits)  # 数值稳定
                        exp_logits = np.exp(logits)
                        loss = -np.log(exp_logits[0] / (np.sum(exp_logits) + 1e-8))
                        total_loss += float(loss)
                        pair_count += 1

        avg_loss = total_loss / max(pair_count, 1)
        self._train_stats["align_steps"] += 1
        self._train_stats["last_loss"] = avg_loss

        return {
            "loss": avg_loss,
            "aligned_concepts": len(trainable),
            "modal_pairs": pair_count,
            "total_concepts": len(self.concepts),
        }

    # ══════════════════════════════════════════════════════════
    # 概念查询
    # ══════════════════════════════════════════════════════════

    def get_concept(self, name: str) -> Optional[MultimodalConcept]:
        return self.concepts.get(name)

    def get_concept_multimodal(self, name: str) -> Optional[Dict[str, Any]]:
        """获取概念的所有模态表示"""
        concept = self.concepts.get(name)
        if concept is None:
            return None
        return {
            "name": name,
            "prototype": concept.prototype,
            "modalities": concept.modality_count(),
            "semantic_embedding": concept.get_modality_embedding("semantic"),
            "vision_embedding": concept.get_modality_embedding("vision"),
            "audio_embedding": concept.get_modality_embedding("audio"),
            "touch_embedding": concept.get_modality_embedding("touch"),
        }

    def list_concepts(self) -> List[Dict[str, Any]]:
        """列出所有概念及其模态覆盖"""
        result = []
        for name, concept in self.concepts.items():
            result.append({
                "name": name,
                "modalities": concept.modality_count(),
                "total_samples": sum(len(v) for v in concept.samples.values()),
                "prototype_norm": float(np.linalg.norm(concept.prototype)),
            })
        return result

    def concept_count(self) -> int:
        return len(self.concepts)

    # ══════════════════════════════════════════════════════════
    # 持久化
    # ══════════════════════════════════════════════════════════

    def save(self, path: Optional[str] = None) -> bool:
        """保存概念库到JSON"""
        save_path = path or self._storage_path
        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            data = {
                "embedding_dim": self.embedding_dim,
                "concepts": {name: c.to_dict() for name, c in self.concepts.items()},
                "train_stats": self._train_stats,
                "saved_at": time.time(),
            }
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            logger.info("多模态概念库已保存: %s (%d概念)", save_path, len(self.concepts))
            return True
        except Exception as e:
            logger.warning("概念库保存失败: %s", e)
            return False

    def load(self, path: Optional[str] = None) -> bool:
        """从JSON加载概念库"""
        load_path = path or self._storage_path
        if not os.path.exists(load_path):
            logger.info("概念库文件不存在: %s", load_path)
            return False
        try:
            with open(load_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.embedding_dim = data.get("embedding_dim", self.embedding_dim)
            self.concepts = {}
            for name, cdata in data.get("concepts", {}).items():
                self.concepts[name] = MultimodalConcept.from_dict(cdata, self.embedding_dim)
            self._train_stats.update(data.get("train_stats", {}))
            logger.info("多模态概念库已加载: %s (%d概念)", load_path, len(self.concepts))
            return True
        except Exception as e:
            logger.warning("概念库加载失败: %s", e)
            return False

    def get_status(self) -> Dict[str, Any]:
        return {
            "concept_count": len(self.concepts),
            "embedding_dim": self.embedding_dim,
            "multimodal_concepts": sum(
                1 for c in self.concepts.values()
                if len([m for m, s in c.samples.items() if s]) >= 2
            ),
            "train_stats": dict(self._train_stats),
            "storage_path": self._storage_path,
        }


__all__ = ["MultimodalConceptAligner", "MultimodalConcept"]
