# -*- coding: utf-8 -*-
"""
专用缓存模块

包含：注册表工具缓存、执行缓存、推荐缓存、搜索缓存
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import threading
from typing import Dict, Any, List, Optional

from .cache_core import LRUCache


class ToolCacheCacheSpecialized(ToolBase):
    """注册表工具缓存"""

    def __init__(self, max_size: int = 100, ttl: float = 300):
        self._metadata_cache = LRUCache(max_size=max_size, default_ttl=ttl)
        self._stats_cache = LRUCache(max_size=max_size, default_ttl=60)
        self._lock = threading.Lock()

    def get_metadata(self, tool_name: str) -> Optional[Any]:
        """获取工具元数据缓存"""
        return self._metadata_cache.get(tool_name)

    def set_metadata(self, tool_name: str, metadata: Any):
        """设置工具元数据缓存"""
        self._metadata_cache.set(tool_name, metadata)

    def get_stats(self, tool_name: str) -> Optional[Any]:
        """获取工具统计缓存"""
        return self._stats_cache.get(tool_name)

    def set_stats(self, tool_name: str, stats: Any):
        """设置工具统计缓存"""
        self._stats_cache.set(tool_name, stats)

    def invalidate_metadata(self, tool_name: str):
        """使工具元数据缓存失效"""
        self._metadata_cache.delete(tool_name)

    def invalidate_stats(self, tool_name: str):
        """使工具统计缓存失效"""
        self._stats_cache.delete(tool_name)

    def clear(self):
        """清空所有缓存"""
        self._metadata_cache.clear()
        self._stats_cache.clear()


class ExecutionCache(ToolBase):
    """执行缓存"""

    def __init__(self, max_size: int = 1000, ttl: float = 60):
        self._cache = LRUCache(max_size=max_size, default_ttl=ttl)
        self._hit_count = 0
        self._miss_count = 0
        self._lock = threading.Lock()

    def _generate_key(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """生成缓存键"""
        import json
        args_str = json.dumps(arguments, sort_keys=True)
        return f"{tool_name}:{args_str}"

    def get(self, tool_name: str, arguments: Dict[str, Any]) -> Optional[Any]:
        """获取执行结果缓存"""
        key = self._generate_key(tool_name, arguments)
        result = self._cache.get(key)

        with self._lock:
            if result is not None:
                self._hit_count += 1
            else:
                self._miss_count += 1

        return result

    def set(self, tool_name: str, arguments: Dict[str, Any], result: Any):
        """设置执行结果缓存"""
        key = self._generate_key(tool_name, arguments)
        self._cache.set(key, result)

    def invalidate(self, tool_name: str = ""):
        """使工具的执行缓存失效"""
        self._cache.clear()

    def get_hit_rate(self) -> float:
        """获取缓存命中率"""
        total = self._hit_count + self._miss_count
        return self._hit_count / total if total > 0 else 0.0

    def get_stats(self) -> Dict[str, Any]:
        """获取缓存统计"""
        with self._lock:
            total = self._hit_count + self._miss_count
            return {
                'hits': self._hit_count,
                'misses': self._miss_count,
                'total': total,
                'hit_rate': self._hit_count / total if total > 0 else 0.0,
                'cache_size': self._cache.size()
            }


class RecommendationCache(ToolBase):
    """推荐缓存"""

    def __init__(self, max_size: int = 100, ttl: float = 300):
        self._cache = LRUCache(max_size=max_size, default_ttl=ttl)
        self._lock = threading.Lock()

    def _generate_key(self, context: Dict[str, Any]) -> str:
        """生成缓存键"""
        import json
        return json.dumps(context, sort_keys=True)

    def get(self, context: Dict[str, Any]) -> Optional[List[Any]]:
        """获取推荐缓存"""
        key = self._generate_key(context)
        return self._cache.get(key)

    def set(self, context: Dict[str, Any], recommendations: List[Any]):
        """设置推荐缓存"""
        key = self._generate_key(context)
        self._cache.set(key, recommendations)

    def invalidate(self):
        """使推荐缓存失效"""
        self._cache.clear()


class SearchCache(ToolBase):
    """搜索缓存"""

    def __init__(self, max_size: int = 100, ttl: float = 300):
        self._cache = LRUCache(max_size=max_size, default_ttl=ttl)
        self._lock = threading.Lock()

    def get(self, query: str) -> Optional[List[Any]]:
        """获取搜索结果缓存"""
        return self._cache.get(query.lower())

    def set(self, query: str, results: List[Any]):
        """设置搜索结果缓存"""
        self._cache.set(query.lower(), results)

    def invalidate(self):
        """使搜索缓存失效"""
        self._cache.clear()
