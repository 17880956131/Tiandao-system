# -*- coding: utf-8 -*-
"""天书系统 — 概念向量化与认知矩阵同步

每个实体保存低维嵌入向量，与认知矩阵的 entity_dim 对齐
"""

import hashlib
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger("tianshu.embedding")

# 项目根目录（src/systems/tianshu/embedding.py → 上溯 3 层到仓库根）
_PROJECT_ROOT = Path(__file__).resolve().parents[3]


from common.L3_0_base import BaseModule
class ConceptEmbedding(BaseModule):
    """概念向量化 — 实体级嵌入管理 + 认知矩阵双向同步"""

    _tiandao_meta = {
        "name": "concept_embedding",
        "brain_region": "mtl_embedding",
        "brain_function": "内侧颞叶概念嵌入层",
        "role": "encoder",
        "modality": "text",
        "trainable": True,
        "call_method": "init_from_hash",
        "train_method": "train_step",
        "description": "实体级嵌入管理与认知矩阵双向同步",
    }

    def __init__(self, embed_dim: int = 64, storage_path: str = ""):
        self._dim = embed_dim
        self._embeddings: Dict[str, np.ndarray] = {}
        self._lock = threading.RLock()
        self._dirty: bool = False
        self._storage_path = storage_path or str(_PROJECT_ROOT / "data/tianshu/embeddings.npy")
        self._tick_sync_count: int = 0
        self._last_sync_tick: int = 0

    @property
    def dim(self) -> int:
        return self._dim

    def get(self, entity_id: str) -> Optional[np.ndarray]:
        with self._lock:
            return self._embeddings.get(entity_id)

    def set(self, entity_id: str, embedding: np.ndarray) -> None:
        vec = np.asarray(embedding, dtype=np.float32).ravel()
        if len(vec) != self._dim:
            vec = self._pad_or_truncate(vec)
        with self._lock:
            self._embeddings[entity_id] = vec
            self._dirty = True

    def init_from_hash(self, entity_id: str) -> np.ndarray:
        h = hashlib.sha256(entity_id.encode("utf-8")).digest()
        vec = np.frombuffer(h[:self._dim], dtype=np.uint8).astype(np.float32) / 255.0
        with self._lock:
            self._embeddings[entity_id] = vec
        return vec

    def init_from_average(self, entity_id: str, parent_ids: List[str]) -> np.ndarray:
        parents = []
        with self._lock:
            for pid in parent_ids:
                if pid in self._embeddings:
                    parents.append(self._embeddings[pid])
        if parents:
            vec = np.mean(parents, axis=0)
        else:
            vec = self.init_from_hash(entity_id)
        with self._lock:
            self._embeddings[entity_id] = vec
        return vec

    def similarity(self, id1: str, id2: str) -> float:
        v1 = self.get(id1)
        v2 = self.get(id2)
        if v1 is None or v2 is None:
            return 0.0
        norm = np.linalg.norm(v1) * np.linalg.norm(v2)
        if norm == 0:
            return 0.0
        return float(np.dot(v1, v2) / norm)

    def nearest(self, entity_id: str, top_k: int = 10
                 ) -> List[Tuple[str, float]]:
        target = self.get(entity_id)
        if target is None:
            return []
        with self._lock:
            sims = [(eid, float(np.dot(target, emb) /
                      (np.linalg.norm(target) * np.linalg.norm(emb) + 1e-8)))
                    for eid, emb in self._embeddings.items() if eid != entity_id]
        sims.sort(key=lambda x: -x[1])
        return sims[:top_k]

    def push_to_matrix(self, matrix: Any, entity_ids: List[str]) -> int:
        """将实体嵌入推送到认知矩阵的 entity_dim 位置"""
        if matrix is None:
            return 0
        pushed = 0
        for idx, eid in enumerate(entity_ids[:matrix.entity_dim] if hasattr(matrix, 'entity_dim') else entity_ids[:64]):
            emb = self.get(eid)
            if emb is not None:
                try:
                    dim = min(len(emb), matrix.entity_dim if hasattr(matrix, 'entity_dim') else 64)
                    matrix.matrix[matrix.time_idx, idx, :, :] += np.outer(emb[:dim], np.ones(128 if hasattr(matrix, 'state_dim') else 32)) * 0.01
                    pushed += 1
                except Exception as e:
                    logger.debug("push_to_matrix 操作失败: %s", e)
        return pushed

    def pull_from_matrix(self, matrix: Any, entity_ids: List[str]) -> int:
        """从认知矩阵拉取更新的嵌入向量"""
        if matrix is None:
            return 0
        pulled = 0
        for idx, eid in enumerate(entity_ids[:64]):
            try:
                current = matrix.get_current_state()
                slice_start = idx * min(self._dim, 64)
                new_emb = current[slice_start:slice_start + self._dim]
                if len(new_emb) == self._dim:
                    old = self.get(eid)
                    if old is not None:
                        new_emb = old * 0.9 + new_emb * 0.1
                    self.set(eid, new_emb)
                    pulled += 1
            except Exception as e:
                import logging
                logging.getLogger("tianshu.embedding").debug("嵌入拉取失败: %s", e)

    def embed_batch(self, entity_ids: List[str]) -> np.ndarray:
        matrix = np.zeros((len(entity_ids), self._dim), dtype=np.float32)
        for i, eid in enumerate(entity_ids):
            emb = self.get(eid)
            if emb is not None:
                matrix[i] = emb
        return matrix

    def save(self, path: str = "") -> str:
        path = path or self._storage_path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with self._lock:
            data = {"dim": self._dim, "embeddings": {}}
            for eid, emb in self._embeddings.items():
                data["embeddings"][eid] = emb.tolist()
            import json
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            self._dirty = False
        return path

    def load(self, path: str = "") -> int:
        path = path or self._storage_path
        if not os.path.exists(path):
            return 0
        import json
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        with self._lock:
            for eid, emb_list in data.get("embeddings", {}).items():
                self._embeddings[eid] = np.array(emb_list, dtype=np.float32)
            self._dirty = False
        return len(self._embeddings)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "entity_count": len(self._embeddings),
                "dim": self._dim, "dirty": self._dirty,
                "sync_tick": self._tick_sync_count,
                "memory_mb": sum(v.nbytes for v in self._embeddings.values()) / 1e6,
            }

    def _pad_or_truncate(self, vec: np.ndarray) -> np.ndarray:
        if len(vec) < self._dim:
            padded = np.zeros(self._dim, dtype=np.float32)
            padded[:len(vec)] = vec
            return padded
        return vec[:self._dim].astype(np.float32)
