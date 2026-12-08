# -*- coding: utf-8 -*-
"""插件事件总线 (EventBus) — 事件驱动的动态扩展机制

设计目的:
  主模型通过广播"事件"（如 world_predict、perception_done）来触发插件，
  插件通过注册自己为特定事件的"处理者"来响应。
  这与 Discord 的 Gateway Intents、Unity 的 EventSystem 一样。

核心:
  EventBus      — 全局事件总线
  PluginEvent   — 标准化事件对象
  event_handler — 装饰器, 插件方法注册为事件处理者

三种使用模式:
  1. 装饰器注册: @event_handler("world_predict")
  2. 编程注册: EventBus.subscribe("world_predict", my_handler)
  3. 配置注册: plugins.yaml → event_handlers 字段

与 AlgorithmPlugin 的关系:
  AlgorithmPlugin 是"阶段挂钩"（固定在 perceive/verify/learn/post_action）
  EventBus 是"事件挂钩"（可以响应任意自定义事件）
  两者互补 — 插件可以同时使用两种方式。
"""

from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import logging
import time
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Union

from ._types import PluginEvent

logger = logging.getLogger("EventBus")


class EventBus(ToolBase):
    _instance: Optional[EventBus] = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._handlers: Dict[str, List[Callable]] = defaultdict(list)
                    cls._instance._global_handlers: List[Callable] = []
                    cls._instance._event_history: List[PluginEvent] = []
                    cls._instance._max_history = 100
                    cls._instance._enabled = True
        return cls._instance

    # ── 订阅/取消 ────────────────────────────────────────────

    @classmethod
    def subscribe(cls, event_type: str, handler: Callable,
                   priority: int = 50) -> None:
        bus = cls()
        bus._handlers[event_type].append((priority, handler))
        bus._handlers[event_type].sort(key=lambda x: x[0])

    @classmethod
    def subscribe_all(cls, handler: Callable) -> None:
        bus = cls()
        bus._global_handlers.append(handler)

    @classmethod
    def unsubscribe(cls, event_type: str, handler: Callable) -> bool:
        bus = cls()
        handlers = bus._handlers.get(event_type, [])
        for i, (_, h) in enumerate(handlers):
            if h is handler:
                handlers.pop(i)
                return True
        return False

    # ── 发布 ─────────────────────────────────────────────────

    @classmethod
    def publish(cls, event_type: str, data: Any = None,
                 source: str = "", context: dict = None) -> PluginEvent:
        bus = cls()
        if not bus._enabled:
            return PluginEvent(event_type=event_type, propagate=False)

        event = PluginEvent(
            event_type=event_type, source=source,
            data=data, context=context or {})

        bus._event_history.append(event)
        if len(bus._event_history) > bus._max_history:
            bus._event_history = bus._event_history[-bus._max_history:]

        for handler in bus._global_handlers:
            try:
                handler(event)
            except Exception as e:
                logger.warning("全局事件处理异常 %s: %s", event_type, str(e)[:80])

        for _, handler in bus._handlers.get(event_type, []):
            if not event.propagate:
                break
            try:
                handler(event)
            except Exception as e:
                logger.warning("事件处理异常 %s: %s", event_type, str(e)[:80])

        return event

    @classmethod
    def publish_and_wait(cls, event_type: str, data: Any = None,
                          source: str = "", context: dict = None,
                          timeout: float = 10.0) -> PluginEvent:
        return cls.publish(event_type, data, source, context)

    # ── 查询 ─────────────────────────────────────────────────

    @classmethod
    def get_history(cls, event_type: str = None,
                     limit: int = 20) -> List[PluginEvent]:
        bus = cls()
        events = bus._event_history
        if event_type:
            events = [e for e in events if e.event_type == event_type]
        return events[-limit:]

    @classmethod
    def get_subscriber_count(cls, event_type: str = None) -> int:
        bus = cls()
        total = len(bus._global_handlers)
        if event_type:
            total += len(bus._handlers.get(event_type, []))
        else:
            for handlers in bus._handlers.values():
                total += len(handlers)
        return total

    @classmethod
    def list_event_types(cls) -> List[str]:
        return sorted(EventBus()._handlers.keys())

    @classmethod
    def enable(cls):
        EventBus()._enabled = True

    @classmethod
    def disable(cls):
        EventBus()._enabled = False

    @classmethod
    def reset(cls):
        bus = cls()
        bus._handlers.clear()
        bus._global_handlers.clear()
        bus._event_history.clear()
        bus._enabled = True


# ═══════════════════════════════════════════════════════════════
# 装饰器
# ═══════════════════════════════════════════════════════════════

def event_handler(event_type: str, priority: int = 50):
    def decorator(func):
        EventBus.subscribe(event_type, func, priority)
        return func
    return decorator


# ═══════════════════════════════════════════════════════════════
# 预定义事件类型
# ═══════════════════════════════════════════════════════════════

class Events(ToolBase):
    PERCEPTION_DONE = "perception.done"
    PERCEPTION_PRE = "perception.pre"
    WORLD_PREDICT = "world_model.predict"
    WORLD_UPDATE = "world_model.update"
    WORLD_TRAIN = "world_model.train"
    VERIFY_INPUT_DONE = "verify.input.done"
    VERIFY_OUTPUT_DONE = "verify.output.done"
    COGNITIVE_UPDATE = "cognitive.update"
    LEARN_DONE = "learn.done"
    ACTION_BEFORE = "action.before"
    ACTION_AFTER = "action.after"
    KG_ENTITY_ADDED = "kg.entity_added"
    KG_RELATION_ADDED = "kg.relation_added"
    WEIGHT_EXPORT = "weight.export"
    SYSTEM_START = "system.start"
    SYSTEM_STOP = "system.stop"
    ERROR_OCCURRED = "error.occurred"


__all__ = [
    "EventBus",
    "PluginEvent",
    "event_handler",
    "Events",
]
