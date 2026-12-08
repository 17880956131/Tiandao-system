# -*- coding: utf-8 -*-
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class TrayAction(Enum):
    STATUS = "status"
    RESTART = "restart"
    CONSOLE = "console"
    QUIT = "quit"


@dataclass
class ShellCommand:
    """桌面 Shell 命令注册条目（os_shell 唯一消费者）

    [P398 存量修复] 字段原为 trigger/action/shell_cmd（与 os_shell.py 用法
    name/keywords/handler 不匹配，导致 ShellCommandParser 无法实例化）；
    已对齐实际用法。
    """
    name: str
    keywords: List[str] = field(default_factory=list)
    handler: Optional[Any] = None
    description: str = ""
    requires_confirm: bool = False


@dataclass
class FileEvent:
    path: str
    event_type: str
    is_directory: bool = False
    timestamp: float = 0.0


@dataclass
class TrayActionRecord:
    action: TrayAction
    timestamp: float = 0.0


class ValidationType(str, Enum):
    REQUIRED = "required"
    TYPE = "type"
    RANGE = "range"
    PATTERN = "pattern"
    LENGTH = "length"
    ENUM = "enum"
    CUSTOM = "custom"


@dataclass
class ValidationRule:
    name: str
    rule_type: ValidationType
    params: Dict[str, Any]
    message: str
    priority: int = 0


@dataclass
class ValidationResult:
    valid: bool
    errors: List[str]
    field: Optional[str] = None
    baseline_values: 'Any' = None
    metadata: 'Any' = None
    metric_name: 'Any' = None
    task_type: 'Any' = None
    value: 'Any' = None
    diffs: 'Any' = None
    passed: 'Any' = None
    timestamp: 'Any' = None
    reason: 'Any' = None
    retry_hint: 'Any' = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": self.errors,
            "field": self.field
        }
