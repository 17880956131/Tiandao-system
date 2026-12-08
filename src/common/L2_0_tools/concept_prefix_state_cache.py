# -*- coding: utf-8 -*-
"""[P1038-S29] concept_decoder 前缀状态缓存工具层（方案乙）。

背景：brain_serving whole_brain 链真实生成器是 core.concept_decoder（三变体），
四头 radix 增量分支不在 serving 可达路径。本工具为解码器提供跨请求的前缀
递推状态缓存：同前缀 + 同状态条件 + 同权重版本命中后，跳过前缀 prefill 前向，
从缓存状态续接自回归；未命中/异常/开关关闭一律回退原全量逻辑。

与 radix_cache 的关系（重要）：本缓存**不挂 RadixCache 前缀树**。既有 radix 树
按 token 前缀单一维度键控，而解码器状态受 state_condition 条件化，同文本重复请求
compact 可能不同；直接挂树会在状态漂移时错误命中。本条目表以
(prefix, state 指纹, protocol 指纹, 权重指纹, 类型) 五元组为键，仅复用 radix_cache
的 TTL / LRU(FIFO) / 命中统计工程模式，不复用其树结构与 KV 货币。

方法契约：
- read_prefix_cache_config() -> dict：配置读取 + 原值默认兜底（不改 yaml）；
- ensure_prefix_cache(decoder) -> Optional[PrefixStateCache]：懒挂载到解码器实例；
- build_prefix_cache_key(...) -> tuple：构造五元组缓存键；
- PrefixStateCache.lookup/store/get_stats/clear：条目生命周期与统计。

创建时间：2026-11-19
依赖：config_router.load_yaml_config；torch/numpy 仅指纹内局部导入；不写磁盘。
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, Optional, Tuple

# 配置路由键（与 matrix_concept_decoder_mixin 既有读法一致）
_CFG_NAME = "services_training_unified_unified_training"

# 默认阈值（零回归兜底；与 unified_training.yaml 脏改隔离，禁止改数）
_DEFAULTS: Dict[str, Any] = {
    "enabled": False,
    "max_entries": 32,
    "default_ttl": 1800.0,
    "eviction": "lru",
}


import logging
_logger = logging.getLogger(__name__)
def read_prefix_cache_config() -> Dict[str, Any]:
    """读取 concept_decoder.prefix_state_cache 配置；缺失/异常回退默认值。"""
    cfg = dict(_DEFAULTS)
    try:
        from common.L2_0_tools.config.config_router import load_yaml_config
        raw = load_yaml_config(_CFG_NAME, required=False) or {}
        section = (raw.get("concept_decoder") or {}).get(
            "prefix_state_cache") or {}
        cfg["enabled"] = bool(section.get("enabled", _DEFAULTS["enabled"]))
        cfg["max_entries"] = max(
            1, int(section.get("max_entries", _DEFAULTS["max_entries"])
                    or _DEFAULTS["max_entries"]))
        cfg["default_ttl"] = float(
            section.get("default_ttl", _DEFAULTS["default_ttl"])
            or _DEFAULTS["default_ttl"])
        cfg["eviction"] = str(
            section.get("eviction", _DEFAULTS["eviction"])
            or _DEFAULTS["eviction"]).lower()
    except Exception as e:
        _logger.debug("read_prefix_cache_config 操作失败: %s", e)
    return cfg


def state_fingerprint(tensor: Any) -> str:
    """张量指纹：detach/cpu 后字节哈希；None→none；异常→unavailable。

    精确匹配口径，不做近似容差；指纹不可用时调用方判未命中回退全量。
    """
    if tensor is None:
        return "none"
    try:
        import torch

        if not hasattr(tensor, "detach"):
            return "unavailable"
        t = tensor.detach().cpu().contiguous()
        if t.dtype.is_floating_point:
            t = t.half()
        return hashlib.sha256(
            repr(t.tolist()).encode("utf-8")).hexdigest()[:16]
    except Exception:  # noqa: BLE001 — 指纹失败判未命中
        return "unavailable"


def weight_fingerprint(decoder: Any) -> str:
    """解码器权重指纹：少量参数首行字节哈希；异常→unavailable。

    残留边界：非切片参数变更可能漏检，由 TTL 兜底；未挂 load_state_dict
    主动失效钩子（见 P1038 第二十九章缺口登记）。
    """
    if decoder is None:
        return "unavailable"
    try:
        import torch

        chunks = []
        params = list(decoder.parameters()) if hasattr(
            decoder, "parameters") else []
        for p in params[:3]:
            row = p.detach().cpu().reshape(-1)[:8]
            chunks.append(repr(row.tolist()))
        if not chunks:
            return "unavailable"
        return hashlib.sha256(
            "|".join(chunks).encode("utf-8")).hexdigest()[:16]
    except Exception:  # noqa: BLE001 — 指纹失败判未命中
        return "unavailable"


def build_prefix_cache_key(
    decoder: Any,
    prefix_ids: Optional[list],
    state_condition: Any,
    intent_protocol: Any = None,
) -> Tuple[Any, ...]:
    """构造五元组缓存键：前缀 / 状态 / 协议 / 权重 / 类型。"""
    return (
        tuple(int(i) for i in (prefix_ids or [])),
        state_fingerprint(state_condition),
        state_fingerprint(intent_protocol),
        weight_fingerprint(decoder),
        type(decoder).__name__,
    )


class PrefixStateCache:
    """前缀递推状态条目表（纯 Python，非 nn.Module）。

    条目载荷为解码器递推状态：LSTM 为 (h, c)；freq_prob 为 (ctx_state,
    ctx_count)。载荷由调用方 detach 后存入；本类不构造张量、不做反向。

    生命周期：lookup 命中刷新访问时间；store 超容量按 eviction 策略驱逐；
    TTL 过期条目查询时惰性剔除。统计口径对齐 radix_cache：queries/hits/
    saved_tokens/stores/evictions。
    """

    def __init__(
        self,
        max_entries: int = 32,
        default_ttl: float = 1800.0,
        eviction: str = "lru",
    ) -> None:
        self._entries: Dict[Any, Dict[str, Any]] = {}
        self._max_entries = max(1, int(max_entries))
        self._ttl = float(default_ttl)
        self._eviction = str(eviction).lower()
        self._seq = 0
        self._stats: Dict[str, int] = {
            "queries": 0, "hits": 0, "saved_tokens": 0,
            "stores": 0, "evictions": 0,
        }

    def lookup(self, key: Tuple[Any, ...]) -> Optional[Dict[str, Any]]:
        """查询条目；过期剔除；命中刷新访问序号并累计统计。"""
        self._stats["queries"] += 1
        entry = self._entries.get(key)
        if entry is None:
            return None
        if self._expired(entry):
            self._entries.pop(key, None)
            return None
        self._seq += 1
        entry["access_seq"] = self._seq
        self._stats["hits"] += 1
        self._stats["saved_tokens"] += int(entry.get("saved", 0))
        return entry

    def store(
        self,
        key: Tuple[Any, ...],
        state: Any,
        saved: int = 0,
    ) -> None:
        """写入条目；超容量先驱逐；重复键覆盖并刷新序号。"""
        self._drop_expired()
        if len(self._entries) >= self._max_entries and key not in self._entries:
            self._evict_one()
        self._seq += 1
        now = time.time()
        self._entries[key] = {
            "state": state,
            "created_seq": self._seq,
            "access_seq": self._seq,
            "created_ts": now,
            "saved": int(saved),
        }
        self._stats["stores"] += 1

    def clear(self) -> None:
        """清空全部条目与统计。"""
        self._entries.clear()
        self._stats = {
            "queries": 0, "hits": 0, "saved_tokens": 0,
            "stores": 0, "evictions": 0,
        }

    def get_stats(self) -> Dict[str, Any]:
        """只读统计快照（含当前条目数）。"""
        stats = dict(self._stats)
        stats["entries"] = len(self._entries)
        return stats

    def _expired(self, entry: Dict[str, Any]) -> bool:
        return self._ttl > 0 and (
            time.time() - entry["created_ts"] > self._ttl)

    def _drop_expired(self) -> None:
        expired = [k for k, e in self._entries.items() if self._expired(e)]
        for k in expired:
            self._entries.pop(k, None)

    def _evict_one(self) -> None:
        if not self._entries:
            return
        if self._eviction == "fifo":
            oldest = min(self._entries,
                          key=lambda k: self._entries[k]["created_seq"])
        else:  # lru（默认）
            oldest = min(self._entries,
                          key=lambda k: self._entries[k]["access_seq"])
        self._entries.pop(oldest, None)
        self._stats["evictions"] += 1


def ensure_prefix_cache(decoder: Any) -> Optional[PrefixStateCache]:
    """懒挂载缓存到解码器实例；开关关闭/挂载失败返回 None（全量回退）。"""
    if decoder is None:
        return None
    existing = getattr(decoder, "_p1038_prefix_cache", None)
    if existing is not None:
        return existing
    cfg = read_prefix_cache_config()
    if not cfg["enabled"]:
        return None
    try:
        cache = PrefixStateCache(
            max_entries=cfg["max_entries"],
            default_ttl=cfg["default_ttl"],
            eviction=cfg["eviction"],
        )
        decoder._p1038_prefix_cache = cache
        return cache
    except Exception:  # noqa: BLE001 — 挂载失败不阻断生成
        return None


def invalidate_prefix_cache(decoder: Any) -> int:
    """权重热切换/装载后主动失效前缀缓存；返回清空前条目数。

    缓存未挂载（开关关闭/异常）或解码器为 None → 返回 0。
    任何异常自吞返回 0，不阻断热切换与服务。TTL 仍为遗漏路径兜底。
    """
    if decoder is None:
        return 0
    cache = getattr(decoder, "_p1038_prefix_cache", None)
    if cache is None:
        return 0
    try:
        n = int(cache.get_stats().get("entries", 0))
        cache.clear()
        return n
    except Exception:  # noqa: BLE001 — 失效失败不阻断
        return 0
