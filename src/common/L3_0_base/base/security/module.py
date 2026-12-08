# -*- coding: utf-8 -*-
"""
安全模块基类 — 所有安全模块的统一骨架

提取天牢、天盾、天矛、天兵等安全模块的共同模式：
- 线程安全锁（RLock）
- 操作日志与自动截断
- 计数器管理
- 实体字典管理
- 标准化报告接口

用法:
    class TianlaoPrison(BaseSecurityModule):
        def __init__(self):
            super().__init__("tianlao_prison")
            self._init_log("operations", max_size=200, trim_to=100)
            self._init_counter("violations")
            self._init_entities("offenders")
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional

from common.L3_0_base.base.module.module import BaseModule


class BaseSecurityModule(BaseModule):
    """安全模块基类

    提供所有安全模块共有的基础设施：
    - 线程安全保护
    - 操作日志管理
    - 计数器追踪
    - 实体字典管理
    - 标准化报告接口
    """

    def __init__(self, name: str = None, config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        self._lock = threading.RLock()
        self._logs: Dict[str, List[Dict[str, Any]]] = {}
        self._log_config: Dict[str, Dict[str, int]] = {}
        self._counters: Dict[str, int] = {}
        self._entities: Dict[str, Dict[str, Any]] = {}

    def _init_log(self, log_name: str, max_size: int = 100,
                   trim_to: int = 50) -> None:
        """初始化一个命名日志

        Args:
            log_name: 日志名称
            max_size: 最大条目数，超过则截断
            trim_to: 截断后保留的条目数
        """
        self._logs[log_name] = []
        self._log_config[log_name] = {
            "max_size": max_size,
            "trim_to": trim_to,
        }

    def _append_log(self, log_name: str, entry: Dict[str, Any]) -> None:
        """追加一条日志，自动截断

        Args:
            log_name: 日志名称
            entry: 日志条目
        """
        if log_name not in self._logs:
            self._init_log(log_name)
        entry.setdefault("time", time.time())
        self._logs[log_name].append(entry)
        cfg = self._log_config.get(log_name, {})
        max_size = cfg.get("max_size", 100)
        trim_to = cfg.get("trim_to", 50)
        if len(self._logs[log_name]) > max_size:
            self._logs[log_name] = self._logs[log_name][-trim_to:]

    def _get_log(self, log_name: str, limit: int = None
                  ) -> List[Dict[str, Any]]:
        """获取日志条目

        Args:
            log_name: 日志名称
            limit: 获取最近N条，None则全部

        Returns:
            日志条目列表
        """
        log = self._logs.get(log_name, [])
        if limit:
            return log[-limit:]
        return list(log)

    def _init_counter(self, counter_name: str, initial: int = 0) -> None:
        """初始化一个计数器

        Args:
            counter_name: 计数器名称
            initial: 初始值
        """
        self._counters[counter_name] = initial

    def _inc_counter(self, counter_name: str, delta: int = 1) -> int:
        """计数器递增

        Args:
            counter_name: 计数器名称
            delta: 增量

        Returns:
            递增后的值
        """
        if counter_name not in self._counters:
            self._counters[counter_name] = 0
        self._counters[counter_name] += delta
        return self._counters[counter_name]

    def _get_counter(self, counter_name: str) -> int:
        """获取计数器值

        Args:
            counter_name: 计数器名称

        Returns:
            计数器当前值
        """
        return self._counters.get(counter_name, 0)

    def _init_entities(self, entity_type: str) -> None:
        """初始化一类实体存储

        Args:
            entity_type: 实体类型名称
        """
        self._entities[entity_type] = {}

    def _get_entity(self, entity_type: str, entity_id: str
                     ) -> Optional[Any]:
        """获取实体

        Args:
            entity_type: 实体类型
            entity_id: 实体ID

        Returns:
            实体对象或None
        """
        store = self._entities.get(entity_type, {})
        return store.get(entity_id)

    def _set_entity(self, entity_type: str, entity_id: str,
                     entity: Any) -> None:
        """设置实体

        Args:
            entity_type: 实体类型
            entity_id: 实体ID
            entity: 实体对象
        """
        if entity_type not in self._entities:
            self._entities[entity_type] = {}
        self._entities[entity_type][entity_id] = entity

    def _remove_entity(self, entity_type: str, entity_id: str) -> bool:
        """移除实体

        Args:
            entity_type: 实体类型
            entity_id: 实体ID

        Returns:
            是否成功移除
        """
        store = self._entities.get(entity_type, {})
        if entity_id in store:
            del store[entity_id]
            return True
        return False

    def _list_entities(self, entity_type: str) -> List[Any]:
        """列出某类所有实体

        Args:
            entity_type: 实体类型

        Returns:
            实体对象列表
        """
        store = self._entities.get(entity_type, {})
        return list(store.values())

    def _count_entities(self, entity_type: str) -> int:
        """统计某类实体数量

        Args:
            entity_type: 实体类型

        Returns:
            实体数量
        """
        store = self._entities.get(entity_type, {})
        return len(store)

    def get_security_report(self) -> Dict[str, Any]:
        """生成标准化安全报告

        子类应重写 _build_report() 补充各自的字段。

        Returns:
            报告字典
        """
        base = {
            "module": self.name,
            "initialized": self._initialized,
            "healthy": self.is_healthy(),
            "counters": dict(self._counters),
            "entity_counts": {
                k: len(v) for k, v in self._entities.items()
            },
            "log_counts": {
                k: len(v) for k, v in self._logs.items()
            },
        }
        extra = self._build_report()
        base.update(extra)
        return base

    def _build_report(self) -> Dict[str, Any]:
        """子类重写此方法添加报告字段

        Returns:
            额外的报告字段
        """
        return {}

    def _safe_execute(self, operation: str, fn: Callable,
                       *args, **kwargs) -> Optional[Any]:
        """线程安全地执行操作并记录日志

        Args:
            operation: 操作名称（用于日志）
            fn: 要执行的函数
            *args, **kwargs: 函数参数

        Returns:
            函数返回值，失败返回None
        """
        with self._lock:
            try:
                result = fn(*args, **kwargs)
                self._append_log("operations", {
                    "operation": operation,
                    "success": True,
                })
                return result
            except Exception as e:
                self.logger.error("操作失败 %s: %s", operation, e)
                self._inc_counter("errors")
                self._append_log("operations", {
                    "operation": operation,
                    "success": False,
                    "error": str(e),
                })
                return None
