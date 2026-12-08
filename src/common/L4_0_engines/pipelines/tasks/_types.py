# -*- coding: utf-8 -*-
"""任务 Broker 核心类型定义 — 枚举与数据类"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Any, List


class BrokerTaskType(Enum):
    GA_EVALUATE = "ga_evaluate"
    KG_ANALYZE = "kg_analyze"
    PDE_SOLVE = "pde_solve"
    MODEL_INFERENCE = "model_inference"
    WEIGHT_EXPORT = "weight_export"
    INTEGRITY_CHECK = "integrity_check"
    CUSTOM = "custom"


class TaskStatus(Enum):
    PENDING = "pending"
    QUEUED = "queued"
    SUBMITTED = "submitted"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    RETRYING = "retrying"
    CANCELLED = "cancelled"
    BLOCKED = 'BLOCKED'
    IN_PROGRESS = 'IN_PROGRESS'
    SKIPPED = 'SKIPPED'
    CREATED = 'CREATED'


# [2026-07-31 阶段6] 架构-品牌分离: TaskPriority 已下沉到 L1 层
from common.L1_0_definitions.types.task_types import TaskPriority


class QueueBackend(Enum):
    FILE = "file"
    REDIS = "redis"
    RABBITMQ = "rabbitmq"


@dataclass
class BrokerTask:
    task_id: str
    type: BrokerTaskType
    payload: Dict[str, Any]
    priority: TaskPriority = TaskPriority.NORMAL
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[Dict[str, Any]] = None
    error: str = ""
    retries: int = 0
    max_retries: int = 3
    created_at: float = 0.0
    started_at: float = 0.0
    completed_at: float = 0.0
    slurm_job_id: str = ""
    tags: List[str] = field(default_factory=list)
    callback_id: str = ""

    def __post_init__(self):
        if self.created_at == 0.0:
            self.created_at = time.time()

    @property
    def age_s(self) -> float:
        return time.time() - self.created_at

    @property
    def duration_s(self) -> float:
        if self.completed_at > 0:
            return self.completed_at - self.started_at
        if self.started_at > 0:
            return time.time() - self.started_at
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id, "type": self.type.value,
            "payload": self.payload, "priority": self.priority.value,
            "status": self.status.value, "result": self.result,
            "error": self.error, "retries": self.retries,
            "max_retries": self.max_retries, "created_at": self.created_at,
            "started_at": self.started_at, "completed_at": self.completed_at,
            "slurm_job_id": self.slurm_job_id, "tags": self.tags,
            "callback_id": self.callback_id,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BrokerTask":
        return cls(
            task_id=d["task_id"], type=BrokerTaskType(d["type"]),
            payload=d.get("payload", {}),
            priority=TaskPriority(d.get("priority", 1)),
            status=TaskStatus(d.get("status", "pending")),
            result=d.get("result"), error=d.get("error", ""),
            retries=d.get("retries", 0), max_retries=d.get("max_retries", 3),
            created_at=d.get("created_at", 0), started_at=d.get("started_at", 0),
            completed_at=d.get("completed_at", 0),
            slurm_job_id=d.get("slurm_job_id", ""),
            tags=d.get("tags", []), callback_id=d.get("callback_id", ""),
        )
