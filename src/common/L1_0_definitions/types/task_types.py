"""
任务类型定义

P2-7: TaskPriority 下沉到 L1，消除 L1→systems 金字塔违例。
"""
import time
from enum import Enum
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, Optional


class StcTaskType(Enum):
    """任务类型枚举"""
    # 系统任务
    INITIALIZE = "initialize"
    SHUTDOWN = "shutdown"
    SYSTEM_MAINTENANCE = "system_maintenance"
    
    # 模板执行任务
    TEMPLATE_EXECUTION = "template_execution"
    TEMPLATE_VALIDATION = "template_validation"
    TEMPLATE_DEPLOYMENT = "template_deployment"
    
    # 自动化任务
    UPDATE_CHECK = "update_check"
    UPDATE_DOWNLOAD = "update_download"
    UPDATE_INSTALL = "update_install"
    VERSION_ROLLBACK = "version_rollback"
    
    # 监控任务
    SYSTEM_SCAN = "system_scan"
    DEPENDENCY_CHECK = "dependency_check"
    PERFORMANCE_MONITORING = "performance_monitoring"
    
    # 数据处理任务
    DATA_COLLECTION = "data_collection"
    DATA_PROCESSING = "data_processing"
    MODEL_TRAINING = "model_training"
    MODEL_EVALUATION = "model_evaluation"
    
    # 工具执行任务
    TOOL_EXECUTION = "tool_execution"
    TOOLS_PARALLEL_EXECUTION = "tools_parallel_execution"
    TOOL_REGISTRATION = "tool_registration"
    
    # 规划任务
    ACTION_PLANNING = "action_planning"
    COMMAND_PARSING = "command_parsing"
    EXECUTION_MONITORING = "execution_monitoring"


_PRIORITY_TO_LEVEL: Dict[str, int] = {
    "low": 0,
    "normal": 1,
    "medium": 1,
    "high": 2,
    "critical": 3,
    "urgent": 3,
}

_LEVEL_TO_NAME: Dict[int, str] = {
    0: "low",
    1: "normal",
    2: "high",
    3: "critical",
}

_PRIORITY_WEIGHTS: Dict[str, int] = {
    "high": 3,
    "medium": 2,
    "low": 1,
    "normal": 2,
    "critical": 4,
    "urgent": 4,
}


@dataclass(init=False)
class TaskPriority:
    """任务优先级（L1 定义层版本，systems.tianbing 从此导入）"""
    task_id: str = field(default="", compare=False)
    priority: str = field(default="normal", compare=False)
    estimated_duration: float = field(default=1.0, compare=False)
    deadline: Optional[float] = field(default=None, compare=False)
    weight: float = field(default=0.0, compare=False)
    enqueue_time: float = field(default_factory=time.time, compare=False)
    payload: Dict[str, Any] = field(default_factory=dict, compare=False)

    CRITICAL: ClassVar["TaskPriority"]
    HIGH: ClassVar["TaskPriority"]
    LOW: ClassVar["TaskPriority"]
    NORMAL: ClassVar["TaskPriority"]
    URGENT: ClassVar["TaskPriority"]

    def __init__(
        self,
        value: Optional[Any] = None,
        *,
        task_id: Optional[str] = None,
        priority: Optional[str] = None,
        estimated_duration: Optional[float] = None,
        deadline: Optional[float] = None,
        payload: Optional[Dict[str, Any]] = None,
    ):
        if priority is None:
            if value is None:
                priority = "normal"
                level = 1
            elif isinstance(value, int):
                level = value
                priority = _LEVEL_TO_NAME.get(value, "normal")
            elif isinstance(value, str):
                priority = value.lower()
                level = _PRIORITY_TO_LEVEL.get(priority, 1)
            else:
                priority = "normal"
                level = 1
        else:
            priority = priority.lower()
            level = _PRIORITY_TO_LEVEL.get(priority, 1)

        self.task_id = task_id or f"priority-{priority}"
        self.priority = priority
        self.estimated_duration = float(estimated_duration) if estimated_duration is not None else 1.0
        self.deadline = deadline
        self.payload = payload if payload is not None else {}
        self.enqueue_time = time.time()
        self.value = level
        if self.estimated_duration <= 0:
            self.estimated_duration = 0.001
        self.weight = _PRIORITY_WEIGHTS.get(self.priority, 1) / self.estimated_duration

    def __lt__(self, other: "TaskPriority") -> bool:
        if self.weight != other.weight:
            return self.weight > other.weight
        return self.enqueue_time < other.enqueue_time

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TaskPriority):
            return NotImplemented
        return self.task_id == other.task_id

    def __hash__(self) -> int:
        return hash(self.task_id)


TaskPriority.LOW = TaskPriority(0)
TaskPriority.NORMAL = TaskPriority(1)
TaskPriority.HIGH = TaskPriority(2)
TaskPriority.CRITICAL = TaskPriority(3)
TaskPriority.URGENT = TaskPriority(3)


__all__ = ["StcTaskType", "TaskPriority"]
