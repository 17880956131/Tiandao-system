# -*- coding: utf-8 -*-
"""自生长神经核心 — 类型定义（L1 定义层）

从 core/_neural_types.py 下沉的纯数据类型，包含：
  - FreshnessCategory: 神经元新鲜度分类
  - ProtectionLevel: 神经元保护级别
  - GrowingNeuron: 元数据丰富神经元
  - NetworkState: 网络状态快照
"""
from __future__ import annotations

import struct
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, Tuple

import numpy as np


class FreshnessCategory(IntEnum):
    """神经元新鲜度分类"""
    FRESH = 0
    RECENT = 1
    STALE = 2
    ARCHIVED = 3


class ProtectionLevel(IntEnum):
    """神经元保护级别"""
    UNPROTECTED = 0
    SOFT_PROTECT = 1
    HARD_PROTECT = 2
    IMMUTABLE = 3


@dataclass
class GrowingNeuron:
    """对标 Manas 的元数据丰富神经元 — 8字段完整记忆"""
    neuron_id: int = 0
    layer: int = 0
    weights: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    bias: float = 0.0
    source: str = ""
    freshness: FreshnessCategory = FreshnessCategory.FRESH
    importance: float = 0.5
    protection: ProtectionLevel = ProtectionLevel.UNPROTECTED
    created_at: float = 0.0
    last_activated: float = 0.0
    activation_count: int = 0
    is_source_anchor: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "id": self.neuron_id,
            "layer": self.layer,
            "bias": round(self.bias, 4),
            "source": self.source[:40] if self.source else "",
            "freshness": self.freshness.name,
            "importance": round(self.importance, 3),
            "protection": self.protection.name,
            "activations": self.activation_count,
            "anchor": self.is_source_anchor,
            "n_weights": len(self.weights),
        }

    def serialize(self) -> bytes:
        header = struct.pack(
            "<I i f B B f f I ?",
            self.neuron_id, self.layer, self.bias,
            int(self.freshness), int(self.protection),
            self.importance, self.created_at,
            self.activation_count, self.is_source_anchor,
        )
        source_bytes = self.source.encode("utf-8")[:256]
        source_len = struct.pack("<I", len(source_bytes))
        weight_data = self.weights.astype(np.float32).tobytes()
        weight_len = struct.pack("<I", len(weight_data))
        return header + source_len + source_bytes + weight_len + weight_data

    @classmethod
    def deserialize(cls, data: bytes, offset: int = 0) -> Tuple["GrowingNeuron", int]:
        header_size = struct.calcsize("<I i f B B f f I ?")
        (
            nid, layer, bias, freshness, protection,
            importance, created_at, activation_count, is_anchor,
        ) = struct.unpack("<I i f B B f f I ?", data[offset:offset + header_size])
        offset += header_size

        src_len = struct.unpack("<I", data[offset:offset + 4])[0]
        offset += 4
        source = data[offset:offset + src_len].decode("utf-8")
        offset += src_len

        w_len = struct.unpack("<I", data[offset:offset + 4])[0]
        offset += 4
        weights = np.frombuffer(data[offset:offset + w_len], dtype=np.float32)
        offset += w_len

        return cls(
            neuron_id=nid, layer=layer, weights=weights, bias=bias,
            source=source, freshness=FreshnessCategory(freshness),
            importance=importance, protection=ProtectionLevel(protection),
            created_at=created_at, activation_count=activation_count,
            is_source_anchor=is_anchor,
        ), offset


@dataclass
class NetworkState:
    """网络状态快照"""
    n_layers: int = 2
    neurons_per_layer: Dict[int, int] = field(default_factory=dict)
    total_neurons: int = 0
    vocab_size: int = 0
    network_params: int = 0
    embedding_params: int = 0
    total_params: int = 0
    brain_bytes: int = 0
    texts_learned: int = 0
    files_ingested: int = 0

    def to_dict(self) -> Dict:
        return {
            "layers": self.n_layers,
            "neurons": self.total_neurons,
            "per_layer": dict(self.neurons_per_layer),
            "vocab": self.vocab_size,
            "params": {
                "network": self.network_params,
                "embedding": self.embedding_params,
                "total": self.total_params,
            },
            "brain_bytes": self.brain_bytes,
            "texts": self.texts_learned,
            "files": self.files_ingested,
        }


__all__ = [
    "FreshnessCategory",
    "GrowingNeuron",
    "NetworkState",
    "ProtectionLevel",
]