# -*- coding: utf-8 -*-
"""MDF 多模态数据格式协议层 — MDFPayload / MDCodec

定位（P442 §3.8）：外部模型通讯需统一多模态数据格式（MDF），使文本/图像/
音频/传感器特征可跨模型、跨服务标准化传输。本模块提供：
  - MDFPayload：统一多模态负载（modality + 特征引用 + 元信息 + 时间戳）
  - MDCodec：dict ↔ MDFPayload 编解码（供 gRPC 序列化前/后使用）
  - 模态归一化：统一特征引用命名，供特征层解耦

约束：纯 Python 实现，零新依赖；供 gRPC ModelService 与现有注册表复用。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger("MDF")

# 支持的模态（与 P442 多模态处理对齐）
SUPPORTED_MODALITIES = ("text", "image", "audio", "sensor", "video")

# 特征引用统一前缀（模态 → 特征命名约定，供跨模型特征解耦）
MODALITY_REF_PREFIX = {
    "text": "feat:text",
    "image": "feat:img",
    "audio": "feat:aud",
    "sensor": "feat:sns",
    "video": "feat:vid",
}


class MDFPayload:
    """多模态数据格式负载

    字段：
      modality: 模态（text/image/audio/sensor/video）
      tensor_ref: 特征引用（如 "feat:img_1024"，指向特征存储/嵌入）
      meta: 元信息（维度、采样率、尺寸、时间戳等）
      timestamp: 时间戳（秒），用于跨模态时序对齐
    """

    __slots__ = ("modality", "tensor_ref", "meta", "timestamp")

    def __init__(self, modality: str, tensor_ref: str = "",
                 meta: Optional[Dict[str, Any]] = None,
                 timestamp: float = 0.0):
        self.modality = str(modality)
        self.tensor_ref = str(tensor_ref)
        self.meta: Dict[str, Any] = dict(meta or {})
        self.timestamp = float(timestamp)

    def to_dict(self) -> Dict[str, Any]:
        """→ dict（供 gRPC 序列化 / JSON 传输）"""
        return {"modality": self.modality, "tensor_ref": self.tensor_ref,
                "meta": dict(self.meta), "timestamp": self.timestamp}

    def __repr__(self) -> str:
        return (f"MDFPayload(modality={self.modality}, "
                f"ref={self.tensor_ref}, ts={self.timestamp})")


class MDCodec:
    """MDF 编解码：dict ↔ MDFPayload + 统一特征引用"""

    @staticmethod
    def encode(modality: str, data: Any, meta: Optional[Dict[str, Any]] = None,
               ref: str = "", timestamp: float = 0.0) -> MDFPayload:
        """构造 MDF 负载（自动生成统一特征引用）"""
        mod = str(modality)
        if mod not in SUPPORTED_MODALITIES:
            raise ValueError(f"不支持模态: {mod}，可选 {SUPPORTED_MODALITIES}")
        if not ref:
            ref = f"{MODALITY_REF_PREFIX.get(mod, 'feat')}_{abs(hash(data)) % 100000}"
        return MDFPayload(mod, ref, meta, timestamp)

    @staticmethod
    def decode(d: Dict[str, Any]) -> MDFPayload:
        """dict → MDFPayload（兼容缺失字段）"""
        return MDFPayload(
            modality=d.get("modality", "text"),
            tensor_ref=d.get("tensor_ref", ""),
            meta=d.get("meta", {}),
            timestamp=float(d.get("timestamp", 0.0)),
        )

    @staticmethod
    def normalize_modality(feature_name: str) -> str:
        """特征名 → 模态（按前缀识别，供跨模型特征解耦）"""
        low = feature_name.lower()
        for mod, prefix in MODALITY_REF_PREFIX.items():
            if low.startswith(prefix):
                return mod
        return "text"   # 默认文本


__all__ = ["MDFPayload", "MDCodec", "SUPPORTED_MODALITIES"]
