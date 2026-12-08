# -*- coding: utf-8 -*-
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.types.task_types import TaskPriority


class ExecutionStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class ResourceAllocation:
    task_id: str
    cpu_cores: int
    memory_mb: int
    gpu_devices: List[int]
    priority: TaskPriority = TaskPriority.NORMAL
    metadata: Optional[Dict] = None


from common.L1_0_definitions.types.programming_types import ExecutionResult
