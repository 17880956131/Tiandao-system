"""
AdaptiveEntitySlots — 自适应实体槽位（从 adaptive_entity_slots 重建）

原文件 common.L4_0_engines.data.adaptive_entity_slots 已删除，
类下沉到本目录内聚管理。
"""

from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
from typing import Any, Dict, List, Optional

import numpy as np

_logger = get_logger("entity_slots")


class AdaptiveEntitySlots:
    """自适应实体槽位 — 动态分配/释放实体的矩阵存储"""

    def __init__(
        self,
        spatial_dim: int = 128,
        relation_dim: int = 64,
        state_dim: int = 240,
        initial_entities: int = 16,
        max_entities: int = 4096,
    ):
        self.spatial_dim = spatial_dim
        self.relation_dim = relation_dim
        self.state_dim = state_dim
        self.max_entities = max_entities

        total_dim = spatial_dim + relation_dim + state_dim
        self._kernel = np.zeros((max_entities, total_dim), dtype=np.float32)
        self._free_slots = list(range(initial_entities, max_entities))
        self._used_slots: Dict[int, str] = {}
        for i in range(initial_entities):
            self._used_slots[i] = ""

    @property
    def kernel(self) -> np.ndarray:
        return self._kernel

    @property
    def count(self) -> int:
        return len(self._used_slots)

    @classmethod
    def load(cls, path: str) -> Optional["AdaptiveEntitySlots"]:
        try:
            data = np.load(path, allow_pickle=True)
            if data.ndim == 0:
                data = data.item()
                slots = cls(
                    spatial_dim=data.get("spatial_dim", 128),
                    relation_dim=data.get("relation_dim", 64),
                    state_dim=data.get("state_dim", 240),
                    initial_entities=1,
                    max_entities=data.get("max_entities", 4096),
                )
                slots._kernel = data.get("kernel", slots._kernel)
                slots._used_slots = data.get("used_slots", slots._used_slots)
                slots._free_slots = data.get("free_slots", slots._free_slots)
                return slots
            return None
        except Exception as e:
            _logger.warning("load 执行失败: %s", e)
            return None

    def save(self, path: str) -> None:
        try:
            data = {
                "spatial_dim": self.spatial_dim,
                "relation_dim": self.relation_dim,
                "state_dim": self.state_dim,
                "max_entities": self.max_entities,
                "kernel": self._kernel,
                "used_slots": self._used_slots,
                "free_slots": self._free_slots,
            }
            np.save(path, data)
        except Exception as e:
            _logger.debug("实体槽位保存失败: %s", e)

    def allocate(self, name: str = "") -> int:
        if not self._free_slots:
            raise RuntimeError(f"实体槽位已满 (max={self.max_entities})")
        slot = self._free_slots.pop(0)
        self._used_slots[slot] = name
        return slot

    def free(self, slot: int) -> None:
        if slot in self._used_slots:
            del self._used_slots[slot]
            self._kernel[slot].fill(0.0)
            self._free_slots.append(slot)
            self._free_slots.sort()

    def get(self, slot: int) -> Optional[np.ndarray]:
        if slot in self._used_slots:
            return self._kernel[slot].copy()
        return None

    def set(self, slot: int, value: np.ndarray) -> None:
        if slot in self._used_slots:
            self._kernel[slot] = value

    def list_entities(self) -> List[Dict[str, Any]]:
        result = []
        for slot, name in sorted(self._used_slots.items()):
            result.append({"slot": slot, "name": name})
        return result


__all__ = ["AdaptiveEntitySlots"]
