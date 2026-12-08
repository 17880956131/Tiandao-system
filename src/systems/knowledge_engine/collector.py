# -*- coding: utf-8 -*-
"""天书系统 — 知识采集器

接收来自天网(感知)、实时学习(文本)、用户反馈(三元组)的结构化数据，
触发实体识别和关系抽取管道。
"""

import logging
import threading
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("tianshu.collector")


from common.L3_0_base import BaseModule
class KnowledgeCollector(BaseModule):
    """知识采集器 — 多源数据接入天书系统的统一入口

    数据源:
      - 天网 (感知): 图像识别结果 → 实体+属性
      - 实时学习: 清洗后文本 → 实体识别+关系抽取
      - 用户反馈: 原始三元组 → 直接注入
    """

    _tiandao_meta = {
        "name": "knowledge_collector",
        "brain_region": "entorhinal_cortex_input",
        "brain_function": "内嗅皮层输入层 — 多源知识采集接入",
        "role": "auxiliary",
        "modality": "text",
        "trainable": False,
        "call_method": "collect",
        "description": "多源数据接入天书系统的统一入口",
    }

    def __init__(self, max_queue: int = 200):
        self._queue: deque = deque(maxlen=max_queue)
        self._lock = threading.RLock()
        self._collected: int = 0
        self._by_source: Dict[str, int] = {}
        self._last_item: Optional[Dict[str, Any]] = None
        self._callbacks: List[Callable] = []

    def on_collect(self, callback: Callable[[Dict[str, Any]], None]) -> None:
        self._callbacks.append(callback)

    def collect(self, source: str, item_type: str, data: Any,
                 confidence: float = 1.0,
                 metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        record = {
            "source": source, "type": item_type, "data": data,
            "confidence": confidence, "metadata": metadata or {},
        }
        with self._lock:
            self._queue.append(record)
            self._collected += 1
            self._by_source[source] = self._by_source.get(source, 0) + 1
            self._last_item = record

        for cb in self._callbacks:
            try:
                cb(record)
            except Exception as e:
                import logging
                logging.getLogger("tianshu.collector").debug("回调执行失败: %s", e)

        return record

    def flush_all(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._queue)
            self._queue.clear()
        return items

    def peek(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._last_item

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "collected": self._collected,
                "queued": len(self._queue),
                "by_source": dict(self._by_source),
                "last_type": self._last_item.get("type") if self._last_item else None,
            }
