# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase
r"""天道确定性渲染管道 — 渲染缓存

HyperFrames IndexedDB 着色器缓存 — 内容哈希签名 + LRU淘汰

HyperFrames 模式:
  - 场景签名: HTML+CSS+Script content hash
  - IndexedDB 持久化缓存
  - MutationObserver → 缓存失效
  - LRU 淘汰 + 预算管理

Tiandao 适配:
  - snap_hash: 认知状态哈希
  - 内存 LRU 缓存
  - 显式失效 API
  - 预算限制 (max_entries, max_total_mb)
"""

import time
import hashlib
import json
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, Optional


# ═══════════════════════════════════════════════════════
# 缓存条目 (HyperFrames IndexedDB 等价物)
# ═══════════════════════════════════════════════════════
from common.L4_0_engines.desktop.services.cache import CacheEntry


# ═══════════════════════════════════════════════════════
# 渲染缓存 (HyperFrames IndexedDB Shader Cache)
# ═══════════════════════════════════════════════════════
class RenderCache(ToolBase):
    """HyperFrames IndexedDB 渲染缓存 — 内容哈希签名 + LRU淘汰

    HyperFrames 模式:
      - 场景签名: HTML+CSS+Script content hash
      - IndexedDB 持久化缓存
      - MutationObserver → 缓存失效
      - LRU 淘汰 + 预算管理

    Tiandao 适配:
      - snap_hash: 认知状态哈希
      - 内存 LRU 缓存
      - 显式失效 API
      - 预算限制 (max_entries, max_total_mb)
    """

    DEFAULT_MAX_ENTRIES = 50
    DEFAULT_MAX_MB = 256

    def __init__(self, max_entries: int = None, max_total_mb: int = None):
        self._cache: Dict[str, CacheEntry] = {}
        self._access_order: deque = deque()
        self._max_entries = max_entries or self.DEFAULT_MAX_ENTRIES
        self._max_size = (max_total_mb or self.DEFAULT_MAX_MB) * 1024 * 1024
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def _snap_hash(self, state: dict) -> str:
        """HyperFrames content signature — 认知状态哈希"""
        data = json.dumps(state, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(data.encode()).hexdigest()[:32]

    def get(self, state: dict) -> Optional[Any]:
        """缓存查找 — HyperFrames IndexedDB.get()"""
        key = self._snap_hash(state)
        with self._lock:
            entry = self._cache.get(key)
            if entry and entry.valid:
                entry.access_count += 1
                self._hits += 1
                return entry.data
            self._misses += 1
            return None

    def put(self, state: dict, data: Any, size_bytes: int = None):
        """缓存写入 — HyperFrames IndexedDB.put()"""
        key = self._snap_hash(state)
        size = size_bytes or len(str(data)) // 2  # rough estimate

        with self._lock:
            # LRU淘汰
            while len(self._cache) >= self._max_entries:
                self._evict_lru()

            # 内存预算检查
            while self._total_size() + size > self._max_size and self._cache:
                self._evict_lru()

            self._cache[key] = CacheEntry(
                key=key, data=data, created_at=time.time(),
                size_bytes=size,
            )

    def invalidate(self, state: dict):
        """缓存失效 — HyperFrames MutationObserver 等价物"""
        key = self._snap_hash(state)
        with self._lock:
            entry = self._cache.get(key)
            if entry:
                entry.valid = False

    def invalidate_all(self):
        """全部失效"""
        with self._lock:
            for entry in self._cache.values():
                entry.valid = False

    def _evict_lru(self):
        """LRU淘汰最久未访问的条目"""
        if not self._cache:
            return
        min_entry = min(self._cache.values(), key=lambda e: e.access_count)
        del self._cache[min_entry.key]

    def _total_size(self) -> int:
        return sum(e.size_bytes for e in self._cache.values())

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return self._hits / max(1, total)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "entries": len(self._cache),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self.hit_rate, 3),
            "total_size_mb": round(self._total_size() / (1024 * 1024), 2),
            "max_entries": self._max_entries,
        }

# [占位状态: deprecated] 零引用废弃登记（治理收尾 2026-08-05，用户拍板登记不删；删除清单见 治理收尾专项方案.md）
class RenderPipelineCache: pass

# [占位状态: deprecated] 零引用废弃登记（治理收尾 2026-08-05，用户拍板登记不删；删除清单见 治理收尾专项方案.md）

class CacheStats: pass
