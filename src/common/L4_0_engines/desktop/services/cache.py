# -*- coding: utf-8 -*-
"""
Tiandao 缓存与连接池模块

参考架构：docs/services/case_studies/MINIMIND_INTEGRATION.md
"""

from common.L3_0_base import BaseModule
import hashlib
import time
import threading
from typing import Any, Dict, Optional, Callable, Generic, TypeVar
from dataclasses import dataclass
import logging

T = TypeVar('T')


@dataclass
class CacheEntry(Generic[T]):
    """缓存条目"""
    key: str
    value: T
    created_at: float
    accessed_at: float
    hits: int = 0
    ttl: Optional[float] = None
    timestamp: 'Any' = None
    access_count: 'Any' = None
    data: 'Any' = None
    size_bytes: 'Any' = None
    valid: 'Any' = None

    def is_expired(self) -> bool:
        """检查是否过期"""
        if self.ttl is None:
            return False
        return time.time() - self.created_at > self.ttl

    def touch(self):
        """更新访问时间"""
        self.accessed_at = time.time()
        self.hits += 1


class ResultCache(BaseModule):
    """
    请求结果缓存

    特性：
    - LRU 淘汰策略
    - TTL 过期机制
    - 统计信息
    - 线程安全
    """

    def __init__(
        self,
        max_size: int = 1000,
        default_ttl: float = 3600.0
    ):
        self.max_size = max_size
        self.default_ttl = default_ttl
        self._cache: Dict[str, CacheEntry] = {}
        self._lock = threading.RLock()
        self._stats = {
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "expirations": 0
        }
        self.logger = logging.getLogger("ResultCache")

    def _make_key(self, data: Dict[str, Any]) -> str:
        """生成缓存键"""
        import json
        serialized = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode()).hexdigest()[:32]

    def get(self, data: Dict[str, Any]) -> Optional[Any]:
        """
        获取缓存

        Args:
            data: 请求数据

        Returns:
            缓存值，不存在返回 None
        """
        key = self._make_key(data)
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                self._stats["misses"] += 1
                return None
            if entry.is_expired():
                del self._cache[key]
                self._stats["expirations"] += 1
                self._stats["misses"] += 1
                return None
            entry.touch()
            self._stats["hits"] += 1
            return entry.value

    def set(
        self,
        data: Dict[str, Any],
        value: Any,
        ttl: Optional[float] = None
    ) -> None:
        """
        设置缓存

        Args:
            data: 请求数据
            value: 缓存值
            ttl: 过期时间（秒）
        """
        key = self._make_key(data)
        now = time.time()
        with self._lock:
            if len(self._cache) >= self.max_size:
                self._evict_lru()
            self._cache[key] = CacheEntry(
                key=key,
                value=value,
                created_at=now,
                accessed_at=now,
                ttl=ttl or self.default_ttl
            )

    def _evict_lru(self):
        """淘汰最久未使用的条目"""
        if not self._cache:
            return
        lru_key = min(
            self._cache.keys(),
            key=lambda k: self._cache[k].accessed_at
        )
        del self._cache[lru_key]
        self._stats["evictions"] += 1

    def invalidate(self, data: Dict[str, Any]) -> bool:
        """使缓存失效"""
        key = self._make_key(data)
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                return True
            return False

    def clear(self):
        """清空缓存"""
        with self._lock:
            self._cache.clear()

    def cleanup_expired(self):
        """清理过期条目"""
        with self._lock:
            expired_keys = [
                k for k, e in self._cache.items() if e.is_expired()
            ]
            for key in expired_keys:
                del self._cache[key]
            self._stats["expirations"] += len(expired_keys)

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        with self._lock:
            total = self._stats["hits"] + self._stats["misses"]
            hit_rate = (
                self._stats["hits"] / total if total > 0 else 0.0
            )
            return {
                **self._stats,
                "size": len(self._cache),
                "max_size": self.max_size,
                "hit_rate": hit_rate
            }


class ConnectionPool(BaseModule):
    """
    连接池管理

    特性：
    - 连接复用
    - 最大连接数限制
    - 连接健康检查
    - 自动重连
    """

    def __init__(
        self,
        factory: Callable[[], T],
        max_size: int = 10,
        min_size: int = 1,
        checkout_timeout: float = 30.0,
        health_check: Optional[Callable[[T], bool]] = None
    ):
        self.factory = factory
        self.max_size = max_size
        self.min_size = min_size
        self.checkout_timeout = checkout_timeout
        self.health_check = health_check or (lambda x: True)

        self._pool: list[T] = []
        self._in_use: set[T] = set()
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)

        self.logger = logging.getLogger("ConnectionPool")
        self._initialize_pool()

    def _initialize_pool(self):
        """初始化连接池"""
        for _ in range(self.min_size):
            try:
                conn = self.factory()
                self._pool.append(conn)
            except Exception as e:
                self.logger.error(f"初始化连接失败: {e}")

    def acquire(self) -> T:
        """
        获取连接

        Returns:
            可用连接
        """
        with self._cond:
            while True:
                if self._pool:
                    conn = self._pool.pop()
                    if self.health_check(conn):
                        self._in_use.add(conn)
                        return conn
                    else:
                        try:
                            conn = self.factory()
                            self._in_use.add(conn)
                            return conn
                        except Exception as e:
                            self.logger.error(f"重连失败: {e}")
                            continue
                if len(self._in_use) < self.max_size:
                    try:
                        conn = self.factory()
                        self._in_use.add(conn)
                        return conn
                    except Exception as e:
                        self.logger.error(f"创建新连接失败: {e}")
                self._cond.wait(timeout=self.checkout_timeout)

    def release(self, conn: T) -> None:
        """
        释放连接

        Args:
            conn: 要释放的连接
        """
        with self._cond:
            if conn in self._in_use:
                self._in_use.remove(conn)
                if self.health_check(conn):
                    self._pool.append(conn)
                else:
                    try:
                        new_conn = self.factory()
                        self._pool.append(new_conn)
                    except Exception as e:
                        self.logger.error(f"替换无效连接失败: {e}")
                self._cond.notify()

    def close(self):
        """关闭连接池"""
        with self._lock:
            for conn in self._pool + list(self._in_use):
                try:
                    if hasattr(conn, 'close'):
                        conn.close()
                except Exception as e:
                    self.logger.error(f"关闭连接失败: {e}")
            self._pool.clear()
            self._in_use.clear()

    def get_stats(self) -> Dict[str, Any]:
        """获取连接池统计"""
        with self._lock:
            return {
                "total": len(self._pool) + len(self._in_use),
                "available": len(self._pool),
                "in_use": len(self._in_use),
                "max_size": self.max_size,
                "utilization": (
                    len(self._in_use) / self.max_size
                    if self.max_size > 0 else 0.0
                )
            }


class AsyncResourceManager(BaseModule):
    """
    异步资源管理器

    支持：
    - 资源预约
    - 优先级调度
    - 资源回收
    """

    def __init__(self):
        self._resources: Dict[str, Any] = {}
        self._locks: Dict[str, threading.Lock] = {}
        self._conditions: Dict[str, threading.Condition] = {}
        self._lock = threading.RLock()
        self.logger = logging.getLogger("AsyncResourceManager")

    def register(
        self,
        resource_id: str,
        resource: Any,
        max_concurrent: int = 1
    ):
        """注册资源"""
        with self._lock:
            self._resources[resource_id] = {
                "resource": resource,
                "max_concurrent": max_concurrent,
                "in_use": 0,
                "waiting": 0
            }
            self._locks[resource_id] = threading.Lock()
            self._conditions[resource_id] = threading.Condition(
                self._locks[resource_id]
            )

    def acquire(self, resource_id: str, timeout: float = 30.0) -> bool:
        """
        获取资源

        Args:
            resource_id: 资源ID
            timeout: 超时时间

        Returns:
            是否获取成功
        """
        if resource_id not in self._resources:
            return False
        info = self._resources[resource_id]
        cond = self._conditions[resource_id]
        with cond:
            while info["in_use"] >= info["max_concurrent"]:
                info["waiting"] += 1
                if not cond.wait(timeout=timeout):
                    info["waiting"] -= 1
                    return False
                info["waiting"] -= 1
            info["in_use"] += 1
            return True

    def release(self, resource_id: str):
        """释放资源"""
        if resource_id not in self._resources:
            return
        info = self._resources[resource_id]
        cond = self._conditions[resource_id]
        with cond:
            info["in_use"] = max(0, info["in_use"] - 1)
            cond.notify_all()

    def get_status(self, resource_id: str) -> Dict[str, Any]:
        """获取资源状态"""
        if resource_id not in self._resources:
            return {}
        info = self._resources[resource_id]
        return {
            "in_use": info["in_use"],
            "max_concurrent": info["max_concurrent"],
            "waiting": info["waiting"],
            "available": info["max_concurrent"] - info["in_use"]
        }
