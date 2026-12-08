# -*- coding: utf-8 -*-
"""
模块Mixin工具（L2层：工具层）

从L3_0_base.base.module.module下沉而来：
- LazyInitMixin：懒加载Mixin
- HistoryMixin：历史记录Mixin
"""
from __future__ import annotations

import time
from typing import Dict, Any, List


class LazyInitMixin:
    """懒加载 Mixin - 延迟初始化直到首次使用

    用法:
        class MyModule(BaseModule, LazyInitMixin):
            def _lazy_init(self):
                # 真正的初始化逻辑
                self.model = load_heavy_model()
    """

    def __init__(self):
        self._lazy_initialized = False

    def _ensure_initialized(self):
        if not self._lazy_initialized:
            self._lazy_init()
            self._lazy_initialized = True

    def _lazy_init(self):
        """子类重写此方法实现真正的初始化逻辑"""
        pass


class HistoryMixin:
    """历史记录 Mixin - 记录模块的调用历史

    用法:
        class MyModule(BaseModule, HistoryMixin):
            def __init__(self):
                super().__init__()
                self._init_history(max_size=100)
    """

    def _init_history(self, max_size: int = 100):
        self._history_max_size = max_size
        self._history: List[Dict[str, Any]] = []

    def _record_history(self, entry: Dict[str, Any]):
        entry.setdefault("timestamp", time.time())
        self._history.append(entry)
        if len(self._history) > self._history_max_size:
            self._history.pop(0)

    def get_history(self, limit: int = None) -> List[Dict[str, Any]]:
        if limit:
            return self._history[-limit:]
        return list(self._history)
