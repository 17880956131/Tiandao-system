from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class HookDecision(Enum):
    ALLOW = "allow"
    BLOCK = "block"
    WARN = "warn"
    MODIFY = "modify"


@dataclass
class HookMatch:
    event: str
    tool_name: str
    callbacks: List[Callable]


@dataclass
class HookResult:
    decision: HookDecision
    reason: str
    modified_args: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class ProjectConstraint:
    constraint_id: str
    category: str
    description: str
    severity: str = "error"
    enabled: bool = True
    check_fn: Optional[Callable] = None
    fix_fn: Optional[Callable] = None
    auto_apply: bool = False


@dataclass
class RuleFile:
    path: str
    level: str
    content: str
    constraints: List[str] = field(default_factory=list)


@dataclass
class DecisionTrace:
    trace_id: str
    event: str
    decision: HookDecision
    duration_ms: float = 0.0
    cost: float = 0.0


class ModuleType(Enum):
    CORE = "core"
    PACKAGE = "package"
    SUBMODULE = "submodule"
    UTILITY = "utility"
    INTEGRATION = "integration"


from common.L5_1_system.initializer.discovery.module_discovery import ModuleInfo
