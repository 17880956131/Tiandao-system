# -*- coding: utf-8 -*-
"""
通用裸值 LRU 缓存（无 TTL、无线程锁）

P1038 收敛④：合并四级存储调度器与预处理特征管道各自重复实现的裸值 LRU。

适用边界：
- 仅做 OrderedDict LRU 顺序淘汰 + 命中/未命中统计，不做 TTL 过期；
- 非线程安全（与两个原实现一致），多线程访问由调用方自行加锁；
- 需要 TTL、线程锁或 ToolBase 封装的缓存，见
  `common.L2_0_tools.tools_core.cache_core.LRUCache`（不与本类合并，语义不同）。

兼容别名：
- 构造参数同时接受 `capacity` 与 `max_size`；
- 容量字段同时暴露 `capacity` 与 `_max_size`；
- 内部字典暴露为 `cache`（供调度器底层按需 popitem）；
- `hit_rate` 为 property（原 pipeline 侧按属性读取；原调度器侧的方法式调用
  已确认外部无调用点，故不保留双形态）。
"""
from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any, List, Optional

logger = logging.getLogger("PlainLRUCache")


class PlainLRUCache:
    """OrderedDict 实现的裸值 LRU，带 hits/misses 命中统计。"""

    def __init__(
        self,
        capacity: Optional[int] = None,
        max_size: Optional[int] = None,
        name: str = "cache",
    ):
        if capacity is None and max_size is None:
            capacity = 128
        size = capacity if capacity is not None else max_size
        self.capacity: int = size
        self._max_size: int = size  # 向后兼容：pipeline 侧读取该别名
        self.name: str = name
        self.cache: OrderedDict[str, Any] = OrderedDict()
        self.hits: int = 0
        self.misses: int = 0

    def get(self, key: str) -> Optional[Any]:
        if key in self.cache:
            self.cache.move_to_end(key)
            self.hits += 1
            return self.cache[key]
        self.misses += 1
        return None

    def put(self, key: str, value: Any) -> None:
        if key in self.cache:
            self.cache.move_to_end(key)
        else:
            # 标准 LRU：插入前若已满则淘汰最久未用（last=False）
            if len(self.cache) >= self.capacity:
                evicted_key, _ = self.cache.popitem(last=False)
                if self.name != "cache":
                    logger.debug("[%s] LRU淘汰: %s", self.name, evicted_key)
        self.cache[key] = value

    def remove(self, key: str) -> None:
        if key in self.cache:
            del self.cache[key]

    def clear(self) -> None:
        self.cache.clear()
        self.hits = 0
        self.misses = 0

    def keys(self) -> List[str]:
        return list(self.cache.keys())

    def __len__(self) -> int:
        return len(self.cache)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0
