# -*- coding: utf-8 -*-
"""脑区权重文件统一 meta 规范（设计 §3.1）。

字段约定见 docs/design/全脑权重管道实现设计.md §3.1：
meta_version/brain_region/component/format/source_type/algorithm_version/
arch_signature/key_fingerprint/param_count/num_layers/produced_at/producer。

本模块为纯函数：不做 IO、不 import torch，任何组件类型均可调用。
"""
from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, Optional

WEIGHT_META_VERSION = 1
_META_KEYS = ("meta", "_meta", "version", "_version")


def key_fingerprint_of(state_dict: Optional[Dict[str, Any]],
                       length: int = 12) -> str:
    """组件参数键集合的排序哈希（前 length 位）。

    C 类签名信号：衡量"历史权重键是否还接得上当前组件"的廉价指纹。
    键集为空 → 返回空串（不参与指纹匹配）。
    """
    if not state_dict:
        return ""
    keys = sorted(str(k) for k in state_dict.keys())
    digest = hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()
    return digest[:length]


def build_weight_meta(*, brain_region: str, component: str, format: str,
                      source_type: str, algorithm_version: str = "",
                      arch_signature: Optional[Dict[str, Any]] = None,
                      key_fingerprint: str = "",
                      param_count: int = 0,
                      num_layers: Optional[int] = None,
                      producer: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """按统一 schema 构造脑区权重 meta（meta_version=1）。"""
    meta: Dict[str, Any] = {
        "meta_version": WEIGHT_META_VERSION,
        "brain_region": brain_region,
        "component": component,
        "format": format,
        "source_type": source_type,
        "algorithm_version": algorithm_version or "",
        "arch_signature": dict(arch_signature or {}),
        "key_fingerprint": key_fingerprint or "",
        "param_count": int(param_count or 0),
        "produced_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if num_layers is not None:
        meta["num_layers"] = int(num_layers)
    if producer:
        meta["producer"] = dict(producer)
    return meta


def normalize_meta(payload: Any) -> Dict[str, Any]:
    """从任意权重容器中提取统一 meta；缺失 → {"meta_version": 0}。

    支持：
      - payload 本身就是 meta（含 meta_version 键）
      - dict 容器内嵌 meta/_meta/version 键
      - 其余（老文件/wnpz manifest 等）→ meta_version=0（决策表末行：键级 L8 + 告警）
    """
    if isinstance(payload, dict):
        if "meta_version" in payload:
            return dict(payload)
        for key in _META_KEYS:
            inner = payload.get(key)
            if isinstance(inner, dict) and "meta_version" in inner:
                return dict(inner)
            # manifest 风格：含 file/shape/dtype/hash → 归类为待提纯产物（meta 缺省）
    return {"meta_version": 0}


def structural_arch_signature(meta: Dict[str, Any]) -> Dict[str, Any]:
    """meta 内的 arch_signature 子集（缺失安全）。"""
    sig = meta.get("arch_signature")
    return dict(sig) if isinstance(sig, dict) else {}
