# -*- coding: utf-8 -*-
"""代码执行沙箱类型定义 — 从 L4 下沉到 L1"""

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict


class IsolationLevel(Enum):
    PYTHON = "python"
    PROCESS = "process"
    NAMESPACE = "namespace"
    VM = "vm"


class SandboxVerdict(Enum):
    ALLOWED = "allowed"
    BLOCKED_SYSCALL = "blocked_syscall"
    BLOCKED_RESOURCE = "blocked_resource"
    BLOCKED_SIDE_EFFECT = "blocked_side_effect"
    TIMEOUT = "timeout"
    CRASHED = "crashed"


@dataclass
class SyscallRule:
    name: str
    category: str
    allowed: bool
    risk_level: float
    description: str = ""


@dataclass
class SideEffect:
    effect_type: str
    target: str
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    reversible: bool = False
    rolled_back: bool = False


@dataclass
class SandboxQuota:
    max_memory_mb: int = 128
    max_cpu_seconds: float = 10.0
    max_output_bytes: int = 1024 * 1024
    max_iterations: int = 10000
    max_list_size: int = 100000
    max_string_length: int = 1000000
    allow_file_write: bool = False
    allow_network: bool = False


@dataclass
class SandboxResult:
    success: bool
    result: Any = None
    error: str = ""
    traceback: str = ""
    duration_ms: float = 0.0
    verdict: str = ""
    memory_mb: float = 0.0
    ast_nodes: int = 0
