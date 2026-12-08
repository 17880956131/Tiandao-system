# -*- coding: utf-8 -*-
"""天书系统 — 与认知矩阵双向同步

从认知矩阵拉/推实体状态，注意力驱动子图预加载
"""

import logging
import threading
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger("tianshu.sync")


from common.L3_0_base import BaseModule
class CognitiveMatrixSync(BaseModule):
    """认知矩阵同步器 — 天书 ↔ 认知矩阵双向数据流"""

    _tiandao_meta = {
        "name": "cognitive_matrix_sync",
        "brain_region": "corpus_callosum_memory",
        "brain_function": "胼胝体记忆通路 — 天书↔认知矩阵双向同步",
        "role": "auxiliary",
        "trainable": False,
        "call_method": "tick",
        "description": "注意力驱动子图预加载+双向同步",
    }

    def __init__(self, sync_interval: int = 10):
        self._sync_interval = sync_interval
        self._tick: int = 0
        self._lock = threading.RLock()
        self._matrix: Optional[Any] = None
        self._embedding: Optional[Any] = None
        self._storage: Optional[Any] = None
        self._push_count: int = 0
        self._pull_count: int = 0

    def bind_matrix(self, matrix: Any) -> None:
        self._matrix = matrix

    def bind_embedding(self, embedding: Any) -> None:
        self._embedding = embedding

    def bind_storage(self, storage: Any) -> None:
        self._storage = storage

    def tick(self, active_entities: Optional[List[str]] = None) -> Dict[str, Any]:
        """与认知矩阵同步一次"""
        self._tick += 1
        result: Dict[str, Any] = {"tick": self._tick}

        if active_entities:
            result["preload_count"] = self._preload_subgraphs(active_entities)

        if self._tick % self._sync_interval == 0:
            if self._embedding is not None and self._matrix is not None:
                if self._storage is not None:
                    entities = self._storage.get_all_entities(limit=200)
                    eids = [e["id"] for e in entities if e.get("id")]
                    if eids:
                        result["push_count"] = self._embedding.push_to_matrix(
                            self._matrix, eids)
                        self._push_count += result["push_count"]
                        result["pull_count"] = self._embedding.pull_from_matrix(
                            self._matrix, eids)
                        self._pull_count += result["pull_count"]

        return result

    def _preload_subgraphs(self, entity_ids: List[str]) -> int:
        """注意力驱动：按活跃实体预加载邻域子图"""
        preloaded = 0
        for eid in entity_ids[:20]:
            if self._storage is not None:
                self._storage.get_relations_of(eid)
            preloaded += 1
        return preloaded

    def get_stats(self) -> Dict[str, Any]:
        return {
            "tick": self._tick,
            "interval": self._sync_interval,
            "push_count": self._push_count,
            "pull_count": self._pull_count,
        }
