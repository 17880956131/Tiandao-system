# -*- coding: utf-8 -*-
"""
基础模块类 - 所有模块的根基类

提供统一的生命周期管理、懒加载、历史记录、状态追踪等基础功能。
所有模块都应该继承 BaseModule，确保接口一致性。

注：
- 纯数据结构（ModuleStats）已下沉到L1层：common.L1_0_definitions.module_stats
- 纯Mixin工具（LazyInitMixin、HistoryMixin）已下沉到L2层：common.L2_0_tools.tools_core.module_mixins
- 本文件只保留具体基类（BaseModule）
"""

import time
import logging
from typing import Dict, Any, List, Optional, Callable

from common.L2_0_tools.tools_core.tool_base import ToolBase

# 从L1层导入纯数据结构
from common.L1_0_definitions.module_stats import ModuleStats

# 从L2层导入纯Mixin工具
from common.L2_0_tools.tools_core.module_mixins import (
    LazyInitMixin,
    HistoryMixin,
)


class BaseModule(ToolBase):
    """所有模块的根基类

    提供统一的:
    - 生命周期管理（initialize/shutdown/reset）
    - 统计信息收集
    - 日志记录
    - 配置管理
    - 健康检查

    所有具体模块都应该继承此类。
    """

    def __init__(self, name: str = None, config: Dict[str, Any] = None):
        super().__init__(name, config)
        self._initialized = False
        self._is_shutdown = False
        self._stats = ModuleStats()
        self._hooks: Dict[str, List[Callable]] = {}

    def initialize(self) -> bool:
        """初始化模块 - 子类应重写 _initialize"""
        if self._initialized:
            return True
        try:
            self._initialize()
            self._initialized = True
            self.logger.info("模块初始化完成: %s", self.name)
            return True
        except Exception as e:
            self.logger.error("模块初始化失败: %s - %s", self.name, e)
            return False

    def _initialize(self):
        """子类重写此方法实现具体的初始化逻辑"""
        pass

    def shutdown(self) -> bool:
        """关闭模块 - 子类应重写 _shutdown"""
        if self._is_shutdown:
            return True
        try:
            self._shutdown()
            self._is_shutdown = True
            self.logger.info("模块已关闭: %s", self.name)
            return True
        except Exception as e:
            self.logger.error("模块关闭失败: %s - %s", self.name, e)
            return False

    def _shutdown(self):
        """子类重写此方法实现具体的关闭逻辑"""
        pass

    def reset(self) -> bool:
        """重置模块状态"""
        try:
            self._reset()
            self._stats = ModuleStats()
            self.logger.debug("模块已重置: %s", self.name)
            return True
        except Exception as e:
            self.logger.error("模块重置失败: %s - %s", self.name, e)
            return False

    def _reset(self):
        """子类重写此方法实现具体的重置逻辑"""
        pass

    def is_initialized(self) -> bool:
        return self._initialized

    def is_healthy(self) -> bool:
        """健康检查 - 子类可重写 _is_healthy"""
        if not self._initialized or self._is_shutdown:
            return False
        try:
            return self._is_healthy()
        except Exception:
            return False

    def _is_healthy(self) -> bool:
        return True

    def get_stats(self) -> ModuleStats:
        return self._stats

    def get_metrics(self) -> Dict[str, Any]:
        """获取模块指标 — get_stats/get_statistics/summary 的统一接口

        子类应重写此方法返回业务指标，默认返回基础统计信息。
        """
        stats = self._stats
        return {
            "name": self.name,
            "initialized": self._initialized,
            "shutdown": self._is_shutdown,
            "healthy": self.is_healthy(),
            "call_count": stats.call_count,
            "error_count": stats.error_count,
            "avg_time_ms": stats.avg_time_ms,
            "total_time_ms": stats.total_time_ms,
            "created_at": stats.created_at,
            "last_called_at": stats.last_called_at,
        }

    def get_statistics(self) -> Dict[str, Any]:
        """get_metrics 的别名 — 兼容旧接口"""
        return self.get_metrics()

    def summary(self) -> Dict[str, Any]:
        """get_metrics 的别名 — 兼容旧接口"""
        return self.get_metrics()

    def get_status(self) -> Dict[str, Any]:
        """获取模块状态"""
        return {
            "name": self.name,
            "initialized": self._initialized,
            "shutdown": self._is_shutdown,
            "healthy": self.is_healthy(),
        }

    def start(self) -> bool:
        """启动模块 — initialize 的别名，统一生命周期接口"""
        return self.initialize()

    def stop(self) -> bool:
        """停止模块 — shutdown 的别名，统一生命周期接口"""
        return self.shutdown()

    def close(self) -> bool:
        """关闭模块 — shutdown 的别名，统一生命周期接口"""
        return self.shutdown()

    def save(self, path: str) -> bool:
        """保存模块状态 — 默认空实现，子类重写

        Returns:
            bool: 是否保存成功
        """
        try:
            self._save(path)
            return True
        except Exception as e:
            self.logger.error("模块保存失败 %s: %s", self.name, e)
            return False

    def _save(self, path: str):
        """子类重写此方法实现具体的保存逻辑"""
        pass

    def load(self, path: str) -> bool:
        """加载模块状态 — 默认空实现，子类重写

        Returns:
            bool: 是否加载成功
        """
        try:
            self._load(path)
            return True
        except Exception as e:
            self.logger.error("模块加载失败 %s: %s", self.name, e)
            return False

    def _load(self, path: str):
        """子类重写此方法实现具体的加载逻辑"""
        pass

    def clear(self) -> bool:
        """清除模块状态 — reset 的别名，兼容旧接口"""
        return self.reset()

    def cleanup(self) -> bool:
        """清理模块资源 — shutdown 的别名，兼容旧接口"""
        return self.shutdown()

    def register_hook(self, hook_name: str, callback: Callable):
        """注册钩子函数"""
        if hook_name not in self._hooks:
            self._hooks[hook_name] = []
        self._hooks[hook_name].append(callback)

    def _run_hooks(self, hook_name: str, *args, **kwargs):
        """运行钩子"""
        if hook_name not in self._hooks:
            return
        for callback in self._hooks[hook_name]:
            try:
                callback(*args, **kwargs)
            except Exception as e:
                self.logger.warning("钩子执行失败 %s: %s", hook_name, e)

    def _track_call(self, func: Callable, *args, **kwargs):
        """跟踪方法调用的统计信息"""
        start = time.perf_counter()
        self._stats.call_count += 1
        self._stats.last_called_at = time.time()
        try:
            result = func(*args, **kwargs)
            return result
        except Exception:
            self._stats.error_count += 1
            raise
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            self._stats.total_time_ms += elapsed
