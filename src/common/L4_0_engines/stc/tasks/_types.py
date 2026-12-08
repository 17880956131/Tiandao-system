from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


from common.L4_0_engines.pipelines.tasks._types import TaskStatus


@dataclass
class Task:
    task_id: str
    task_type: Any
    data: Dict[str, Any]
    priority: Any = None
    status: TaskStatus = TaskStatus.CREATED
    created_at: float = 0.0
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    result: Optional[Any] = None
    error: Optional[str] = None
    progress: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            'task_id': self.task_id,
            'task_type': self.task_type.value,
            'priority': self.priority.value,
            'status': self.status.value,
            'created_at': self.created_at,
            'started_at': self.started_at,
            'completed_at': self.completed_at,
            'progress': self.progress,
            'result': self.result,
            'error': self.error,
            'data': self.data
        }
