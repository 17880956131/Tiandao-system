# -*- coding: utf-8 -*-
from __future__ import annotations
import uuid, time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from enum import Enum


from common.L4_0_engines.pipelines.tasks._types import TaskStatus


@dataclass
class OMATask:
    """OMA Task — 依赖感知任务"""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    title: str = ""
    description: str = ""
    assignee: str = ""
    status: TaskStatus = TaskStatus.PENDING
    depends_on: List[str] = field(default_factory=list)
    result: Optional[Any] = None
    max_retries: int = 1
    retry_count: int = 0
    retry_delay_ms: int = 1000
    retry_backoff: float = 2.0
    memory_scope: str = "dependencies"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    token_usage: Dict[str, int] = field(default_factory=dict)


class SchedulingStrategy(str, Enum):
    ROUND_ROBIN = "round_robin"
    LEAST_BUSY = "least_busy"
    CAPABILITY_MATCH = "capability_match"
    DEPENDENCY_FIRST = "dependency_first"


@dataclass
class LifecycleContext:
    """OMA beforeRun/afterRun 上下文"""
    agent_name: str = ""
    task_id: str = ""
    prompt: str = ""
    result: Any = None
    token_usage: Dict[str, int] = field(default_factory=dict)
    duration_ms: float = 0.0
    abort: bool = False
