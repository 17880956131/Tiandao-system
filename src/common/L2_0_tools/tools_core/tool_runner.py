# -*- coding: utf-8 -*-
"""
工具执行层模块

包含：工具结果封装、简单工具缓存、智能格式化
独立于其他工具模块，无循环依赖
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import time
import json
import hashlib
import threading
from typing import Dict, Any, Optional, Tuple

from ._types import ToolResult


def smart_format(data: Any, max_str_len: int = 100, omit_str: str = ' ... ') -> str:
    if not isinstance(data, str):
        data = str(data)
    if len(data) < max_str_len + len(omit_str) * 2:
        return data
    return f"{data[:max_str_len // 2]}{omit_str}{data[-max_str_len // 2:]}"


class ToolCacheToolRunner(ToolBase):
    """工具执行结果缓存（简洁版，用于ToolSystem）"""

    def __init__(self, max_size: int = 100, ttl_seconds: int = 3600):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._cache: Dict[str, Tuple[Any, float]] = {}
        self._lock = threading.Lock()

    def _make_key(self, tool_name: str, args: tuple, kwargs: tuple) -> str:
        key_data = {
            'tool': tool_name,
            'args': args,
            'kwargs': kwargs
        }
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.sha256(key_str.encode()).hexdigest()

    def get(self, tool_name: str, args: tuple, kwargs: tuple) -> Optional[Any]:
        key = self._make_key(tool_name, args, kwargs)
        with self._lock:
            if key in self._cache:
                value, timestamp = self._cache[key]
                if time.time() - timestamp < self.ttl_seconds:
                    return value
                else:
                    del self._cache[key]
        return None

    def set(self, tool_name: str, args: tuple, kwargs: tuple, value: Any) -> None:
        key = self._make_key(tool_name, args, kwargs)
        with self._lock:
            if len(self._cache) >= self.max_size:
                oldest_key = min(self._cache.keys(),
                                 key=lambda k: self._cache[k][1])
                del self._cache[oldest_key]
            self._cache[key] = (value, time.time())

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
