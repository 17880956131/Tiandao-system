
from __future__ import annotations

from common.L3_0_base import BaseModule
import hashlib
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from common.L1_0_definitions.types.infra.sandbox_types import (
    IsolationLevel,
    SandboxVerdict,
    SyscallRule,
    SideEffect,
)
_logger = logging.getLogger(__name__)


try:
    import resource
    HAS_RESOURCE = True
except ImportError as e:
    _logger.debug("sandbox 执行失败: %s", e)
    HAS_RESOURCE = False

logger = logging.getLogger(__name__)

MAX_SANDBOX_MEMORY_BYTES = 128 * 1024 * 1024
MAX_SANDBOX_CPU_SECONDS = 10.0
MAX_SANDBOX_OUTPUT_BYTES = 1024 * 1024


@dataclass
class ResourceQuota:
    max_memory_bytes: int = MAX_SANDBOX_MEMORY_BYTES
    max_cpu_seconds: float = MAX_SANDBOX_CPU_SECONDS
    max_output_bytes: int = MAX_SANDBOX_OUTPUT_BYTES
    max_file_descriptors: int = 64
    max_subprocesses: int = 0
    max_network_connections: int = 0
    allow_filesystem_write: bool = False
    allow_network_access: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "memory_mb": self.max_memory_bytes // (1024 * 1024),
            "cpu_s": self.max_cpu_seconds,
            "output_kb": self.max_output_bytes // 1024,
            "fd": self.max_file_descriptors,
            "subprocesses": self.max_subprocesses,
            "network": self.allow_network_access,
            "fs_write": self.allow_filesystem_write,
        }


@dataclass
class SandboxExecution:
    execution_id: str
    code_hash: str
    verdict: SandboxVerdict
    isolation_level: IsolationLevel
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    exit_code: Optional[int] = None
    stdout: str = ""
    stderr: str = ""
    memory_used: int = 0
    cpu_time: float = 0.0
    side_effects: List[SideEffect] = field(default_factory=list)
    blocked_reason: str = ""

    def duration(self) -> float:
        return (self.end_time or time.time()) - self.start_time

    def to_dict(self) -> Dict[str, Any]:
        return {
            "exec_id": self.execution_id[:12],
            "code_hash": self.code_hash[:12],
            "verdict": self.verdict.value,
            "isolation": self.isolation_level.value,
            "duration_s": round(self.duration(), 3),
            "exit_code": self.exit_code,
            "memory_kb": self.memory_used // 1024,
            "cpu_s": round(self.cpu_time, 3),
            "stdout_len": len(self.stdout),
            "side_effects": len(self.side_effects),
            "blocked_reason": self.blocked_reason,
        }


SYSCALL_WHITELIST = [
    SyscallRule("read", "io", True, 0.1, "read from file descriptor"),
    SyscallRule("write", "io", True, 0.2, "write to file descriptor"),
    SyscallRule("open", "io", True, 0.5, "open file (read-only mode only)"),
    SyscallRule("close", "io", True, 0.1, "close file descriptor"),
    SyscallRule("mmap", "memory", True, 0.4, "memory map (read-only, anonymous)"),
    SyscallRule("brk", "memory", True, 0.3, "change data segment size"),
    SyscallRule("clock_gettime", "time", True, 0.1, "get current time"),
    SyscallRule("getpid", "process", True, 0.1, "get process ID"),
    SyscallRule("exit", "process", True, 0.1, "exit process"),
    SyscallRule("exit_group", "process", True, 0.1, "exit all threads"),
]

SYSCALL_BLACKLIST = [
    SyscallRule("fork", "process", False, 0.9, "create child process"),
    SyscallRule("execve", "process", False, 1.0, "execute program"),
    SyscallRule("clone", "process", False, 0.95, "create child process/thread"),
    SyscallRule("ptrace", "process", False, 0.95, "process trace"),
    SyscallRule("kill", "signal", False, 0.9, "send signal to process"),
    SyscallRule("mount", "filesystem", False, 1.0, "mount filesystem"),
    SyscallRule("chmod", "filesystem", False, 0.8, "change file mode"),
    SyscallRule("chown", "filesystem", False, 0.85, "change file owner"),
    SyscallRule("unlink", "filesystem", False, 0.9, "delete file"),
    SyscallRule("socket", "network", False, 0.95, "create network socket"),
    SyscallRule("connect", "network", False, 0.95, "initiate connection"),
    SyscallRule("bind", "network", False, 0.95, "bind socket to address"),
    SyscallRule("listen", "network", False, 0.9, "listen for connections"),
    SyscallRule("accept", "network", False, 0.9, "accept connection"),
    SyscallRule("sendto", "network", False, 0.9, "send message to socket"),
    SyscallRule("ioctl", "device", False, 0.8, "control device"),
    SyscallRule("ioperm", "device", False, 1.0, "set port I/O permissions"),
    SyscallRule("iopl", "device", False, 1.0, "change I/O privilege level"),
    SyscallRule("init_module", "kernel", False, 1.0, "load kernel module"),
    SyscallRule("delete_module", "kernel", False, 1.0, "unload kernel module"),
    SyscallRule("kexec_load", "kernel", False, 1.0, "load new kernel"),
]

PYTHON_FORBIDDEN_PATTERNS = [
    "import os",
    "import subprocess",
    "import sys",
    "import ctypes",
    "import threading",
    "import multiprocessing",
    "import socket",
    "import shutil",
    "import signal",
    "import pty",
    "import fcntl",
    "import resource",
    "import mmap",
    "import pickle",
    "import marshal",
    "import code",
    "import codeop",
    "import compileall",
    "import py_compile",
    "os.",
    "subprocess.",
    "sys.",
    "ctypes.",
    "exec(",
    "eval(",
    "compile(",
    "__import__(",
    "open(",
    "globals()",
    "locals()",
    "__builtins__",
    "__class__",
    "__bases__",
    "__subclasses__",
    "__mro__",
    "__dict__",
    "__globals__",
    "__code__",
    "__closure__",
    "getattr(",
    "setattr(",
    "delattr(",
]


class SyscallFilter(BaseModule):
    def __init__(self):
        self._whitelist: Dict[str, SyscallRule] = {
            r.name: r for r in SYSCALL_WHITELIST}
        self._blacklist: Dict[str, SyscallRule] = {
            r.name: r for r in SYSCALL_BLACKLIST}
        self._custom_rules: Dict[str, SyscallRule] = {}
        self._lock = threading.RLock()
        self._strict_mode: bool = True

    def check_syscall(self, syscall_name: str) -> Tuple[bool, str, float]:
        with self._lock:
            custom = self._custom_rules.get(syscall_name)
            if custom is not None:
                return custom.allowed, custom.description, custom.risk_level
            whitelisted = self._whitelist.get(syscall_name)
            if whitelisted is not None:
                return True, whitelisted.description, whitelisted.risk_level
            blacklisted = self._blacklist.get(syscall_name)
            if blacklisted is not None:
                return False, blacklisted.description, blacklisted.risk_level
            if self._strict_mode:
                return False, f"unknown syscall '{syscall_name}' blocked in strict mode", 0.7
            return True, f"unknown syscall '{syscall_name}' allowed in permissive mode", 0.3

    def add_custom_rule(self, rule: SyscallRule) -> None:
        with self._lock:
            self._custom_rules[rule.name] = rule

    def set_strict_mode(self, strict: bool) -> None:
        self._strict_mode = strict

    def scan_python_code(self, code: str) -> List[Tuple[str, float]]:
        violations: List[Tuple[str, float]] = []
        code_lower = code.lower()
        for pattern in PYTHON_FORBIDDEN_PATTERNS:
            if pattern in code_lower:
                risk = 0.5
                if pattern.startswith("import "):
                    risk = 0.88
                if pattern in ("exec(", "eval(", "compile(", "__import__("):
                    risk = 1.0
                if pattern in ("os.", "subprocess.", "ctypes.", "sys."):
                    risk = 0.85
                violations.append((pattern, risk))
        return violations


class ResourceIsolator(BaseModule):
    def __init__(self, quota: Optional[ResourceQuota] = None):
        self.quota = quota or ResourceQuota()
        self._current_memory: int = 0
        self._current_fds: int = 0
        self._current_subprocesses: int = 0
        self._lock = threading.RLock()

    def set_limits(self) -> None:
        if not HAS_RESOURCE:
            return
        if self.quota.max_cpu_seconds > 0:
            try:
                resource.setrlimit(
                    resource.RLIMIT_CPU,
                    (int(self.quota.max_cpu_seconds),
                     int(self.quota.max_cpu_seconds + 1)))
            except (ValueError, resource.error) as e:
                logger.warning("set_limits 执行失败: %s", e)
        if self.quota.max_memory_bytes > 0:
            try:
                resource.setrlimit(
                    resource.RLIMIT_AS,
                    (self.quota.max_memory_bytes,
                     self.quota.max_memory_bytes))
            except (ValueError, resource.error) as e:
                logger.warning("set_limits 执行失败: %s", e)
        if self.quota.max_file_descriptors > 0:
            try:
                resource.setrlimit(
                    resource.RLIMIT_NOFILE,
                    (self.quota.max_file_descriptors,
                     self.quota.max_file_descriptors))
            except (ValueError, resource.error) as e:
                logger.warning("set_limits 执行失败: %s", e)

    def check_allocation(self, memory_request: int = 0,
                         fd_request: int = 0,
                         subprocess_request: int = 0) -> Tuple[bool, str]:
        with self._lock:
            if (self._current_memory + memory_request >
                    self.quota.max_memory_bytes):
                return False, "memory_quota_exceeded"
            if (self._current_fds + fd_request >
                    self.quota.max_file_descriptors):
                return False, "file_descriptor_quota_exceeded"
            if (self._current_subprocesses + subprocess_request >
                    self.quota.max_subprocesses):
                return False, "subprocess_quota_exceeded"
            self._current_memory += memory_request
            self._current_fds += fd_request
            self._current_subprocesses += subprocess_request
            return True, "allocated"

    def release_allocation(self, memory_release: int = 0,
                           fd_release: int = 0,
                           subprocess_release: int = 0) -> None:
        with self._lock:
            self._current_memory = max(0, self._current_memory - memory_release)
            self._current_fds = max(0, self._current_fds - fd_release)
            self._current_subprocesses = max(0, self._current_subprocesses - subprocess_release)


class SideEffectTracker(BaseModule):
    def __init__(self):
        self._effects: Dict[str, List[SideEffect]] = {}
        self._snapshots: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._rollback_registry: Dict[str, Callable] = {}

    def track(self, execution_id: str, effect: SideEffect) -> None:
        with self._lock:
            if execution_id not in self._effects:
                self._effects[execution_id] = []
            self._effects[execution_id].append(effect)

    def snapshot(self, execution_id: str, state: Dict[str, Any]) -> None:
        with self._lock:
            self._snapshots[execution_id] = state

    def detect_file_effects(self, code: str) -> List[SideEffect]:
        effects: List[SideEffect] = []
        lines = code.split("\n")
        for i, line in enumerate(lines):
            stripped = line.strip()
            if "open(" in stripped and ("'w'" in stripped or '"w"' in stripped):
                effects.append(SideEffect(
                    effect_type="file_write",
                    target=f"line_{i + 1}",
                    details={"line": stripped},
                    reversible=True,
                ))
            if "os.remove(" in stripped or "os.unlink(" in stripped:
                effects.append(SideEffect(
                    effect_type="file_delete",
                    target=f"line_{i + 1}",
                    details={"line": stripped},
                    reversible=False,
                ))
            if "os.mkdir(" in stripped or "os.makedirs(" in stripped:
                effects.append(SideEffect(
                    effect_type="directory_create",
                    target=f"line_{i + 1}",
                    details={"line": stripped},
                    reversible=True,
                ))
        return effects

    def rollback(self, execution_id: str) -> int:
        with self._lock:
            effects = self._effects.get(execution_id, [])
            rolled = 0
            for effect in effects:
                if effect.reversible and not effect.rolled_back:
                    handler = self._rollback_registry.get(effect.effect_type)
                    if handler:
                        try:
                            handler(effect)
                            effect.rolled_back = True
                            rolled += 1
                        except Exception as e:
                            logger.error("rollback failed: %s - %s", effect.effect_type, e)
            return rolled

    def get_unreversible_effects(self, execution_id: str) -> List[SideEffect]:
        with self._lock:
            return [e for e in self._effects.get(execution_id, [])
                    if not e.reversible]

    def register_rollback_handler(self, effect_type: str, handler: Callable) -> None:
        self._rollback_registry[effect_type] = handler


class CodeCapabilityDecay(BaseModule):
    SELF_MODIFY_CATEGORIES = {
        "modify_own_weights": 0.15,
        "modify_own_code": 0.20,
        "modify_own_architecture": 0.25,
        "modify_safety_constraint": 0.30,
        "modify_value_imprint": 0.35,
        "modify_kernel_logic": 0.40,
    }

    RECOVERY_RATE_PER_SECOND = 0.0001
    MIN_CAPABILITY = 0.01
    MAX_CAPABILITY = 1.0
    CRITICAL_DECAY_THRESHOLD = 0.20

    def __init__(self):
        self._capability: float = self.MAX_CAPABILITY
        self._decay_history: List[Dict[str, Any]] = []
        self._lock = threading.RLock()
        self._last_update: float = time.time()

    @property
    def current_capability(self) -> float:
        self._apply_recovery()
        return self._capability

    def decay(self, category: str, modifier: float = 1.0) -> float:
        self._apply_recovery()
        base_decay = self.SELF_MODIFY_CATEGORIES.get(category, 0.10)
        effective_decay = base_decay * modifier
        with self._lock:
            old = self._capability
            self._capability = max(self.MIN_CAPABILITY,
                                   self._capability - effective_decay)
            self._decay_history.append({
                "category": category,
                "decay": round(effective_decay, 4),
                "before": round(old, 4),
                "after": round(self._capability, 4),
                "timestamp": time.time(),
            })
            if self._capability <= self.CRITICAL_DECAY_THRESHOLD:
                logger.critical(
                    "自编程能力衰减至临界: %.4f (类型: %s)",
                    self._capability, category)
        return self._capability

    def _apply_recovery(self) -> None:
        now = time.time()
        elapsed = now - self._last_update
        with self._lock:
            self._capability = min(
                self.MAX_CAPABILITY,
                self._capability + self.RECOVERY_RATE_PER_SECOND * elapsed)
            self._last_update = now

    def is_critically_decayed(self) -> bool:
        return self.current_capability <= self.CRITICAL_DECAY_THRESHOLD

    def get_decay_level(self) -> str:
        cap = self.current_capability
        if cap > 0.75:
            return "normal"
        elif cap > 0.50:
            return "restricted"
        elif cap > 0.25:
            return "heavily_restricted"
        return "frozen"

    def reset(self) -> None:
        with self._lock:
            self._capability = self.MAX_CAPABILITY
            self._decay_history.clear()
            self._last_update = time.time()


class CodeExecutionSandbox(BaseModule):
    def __init__(self, isolation: IsolationLevel = IsolationLevel.PROCESS):
        self.isolation_level = isolation
        self.syscall_filter = SyscallFilter()
        self.resource_isolator = ResourceIsolator()
        self.side_effect_tracker = SideEffectTracker()
        self.capability_decay = CodeCapabilityDecay()
        self._execution_history: List[SandboxExecution] = []
        self._execution_counter: int = 0
        self._lock = threading.RLock()
        self._immutable_regions: Set[str] = set()
        self._auto_rollback: bool = True

    def execute(self, code: str, context: Optional[Dict] = None,
                allow_self_modify: bool = False) -> Dict[str, Any]:
        code_hash = hashlib.sha256(code.encode()).hexdigest()
        with self._lock:
            self._execution_counter += 1
            execution_id = f"sandbox_{self._execution_counter}_{int(time.time())}"
        execution = SandboxExecution(
            execution_id=execution_id, code_hash=code_hash,
            verdict=SandboxVerdict.ALLOWED,
            isolation_level=self.isolation_level)

        pre_check = self._pre_execution_check(code, allow_self_modify)
        if pre_check["blocked"]:
            execution.verdict = pre_check["verdict"]
            execution.blocked_reason = pre_check["reason"]
            execution.end_time = time.time()
            with self._lock:
                self._execution_history.append(execution)
            return {
                "success": False,
                "execution_id": execution_id,
                "verdict": execution.verdict.value,
                "blocked_reason": execution.blocked_reason,
                "violations": pre_check.get("violations", []),
                "capability_decay": round(self.capability_decay.current_capability, 4),
            }

        scan_effects = self.side_effect_tracker.detect_file_effects(code)
        if scan_effects and not allow_self_modify:
            irreversibles = [e for e in scan_effects if not e.reversible]
            if irreversibles:
                execution.verdict = SandboxVerdict.BLOCKED_SIDE_EFFECT
                execution.blocked_reason = f"irreversible side effects: {len(irreversibles)}"
                execution.end_time = time.time()
                with self._lock:
                    self._execution_history.append(execution)
                return {
                    "success": False,
                    "execution_id": execution_id,
                    "verdict": execution.verdict.value,
                    "blocked_reason": execution.blocked_reason,
                    "side_effects": [{"type": e.effect_type, "target": e.target}
                                     for e in irreversibles],
                    "capability_decay": round(self.capability_decay.current_capability, 4),
                }

        if allow_self_modify and self._is_self_modifying(code):
            self.capability_decay.decay(
                self._classify_self_modification(code))

        result = self._run_in_isolation(code, context, execution, execution_id)
        with self._lock:
            self._execution_history.append(execution)
        if not result["success"] and self._auto_rollback:
            rolled = self.side_effect_tracker.rollback(execution_id)
            result["rolled_back"] = rolled

        result["capability_decay"] = round(self.capability_decay.current_capability, 4)
        result["decay_level"] = self.capability_decay.get_decay_level()
        return result

    def _pre_execution_check(self, code: str,
                             allow_self_modify: bool) -> Dict[str, Any]:
        violations = self.syscall_filter.scan_python_code(code)
        blocked_by_syscall = [(p, r) for p, r in violations if r > 0.85]

        if blocked_by_syscall:
            return {
                "blocked": True,
                "verdict": SandboxVerdict.BLOCKED_SYSCALL,
                "reason": f"forbidden patterns: {[p for p, _ in blocked_by_syscall]}",
                "violations": blocked_by_syscall,
            }

        if self.capability_decay.is_critically_decayed() and allow_self_modify:
            return {
                "blocked": True,
                "verdict": SandboxVerdict.BLOCKED_RESOURCE,
                "reason": "self_modify_capability_critically_decayed",
                "violations": [],
            }

        return {"blocked": False, "verdict": None, "reason": "", "violations": []}

    def _run_in_isolation(self, code: str, context: Optional[Dict],
                          execution: SandboxExecution,
                          execution_id: str) -> Dict[str, Any]:
        self.resource_isolator.set_limits()
        try:
            safe_globals = self._build_safe_globals()
            exec_locals = {}
            if context:
                exec_locals.update({k: v for k, v in context.items()
                                    if not k.startswith("_")})
            time.time()
            try:
                exec(code, safe_globals, exec_locals)
            except Exception as e:
                execution.verdict = SandboxVerdict.CRASHED
                execution.stderr = str(e)
                execution.end_time = time.time()
                return {
                    "success": False,
                    "execution_id": execution_id,
                    "verdict": execution.verdict.value,
                    "error": str(e),
                }
            execution.end_time = time.time()
            execution.exit_code = 0
            execution.cpu_time = execution.duration()
            output = exec_locals.get("result", exec_locals.get("output", None))
            return {
                "success": True,
                "execution_id": execution_id,
                "verdict": execution.verdict.value,
                "output": output,
                "locals": {k: str(v)[:200] for k, v in exec_locals.items()
                           if not k.startswith("_")},
                "duration_s": round(execution.duration(), 3),
            }
        except Exception as e:
            execution.verdict = SandboxVerdict.CRASHED
            execution.stderr = str(e)
            execution.end_time = time.time()
            return {
                "success": False,
                "execution_id": execution_id,
                "verdict": execution.verdict.value,
                "error": str(e),
            }

    def _build_safe_globals(self) -> Dict[str, Any]:
        import math
        import random as _random
        import json as _json
        import datetime as _datetime
        import collections as _collections
        import itertools as _itertools
        import functools as _functools

        safe = {
            "__builtins__": {
                "abs": abs, "all": all, "any": any,
                "bool": bool, "bytes": bytes, "chr": chr,
                "dict": dict, "divmod": divmod,
                "enumerate": enumerate, "filter": filter,
                "float": float, "format": format,
                "frozenset": frozenset, "hash": hash,
                "hex": hex, "int": int, "isinstance": isinstance,
                "issubclass": issubclass, "iter": iter,
                "len": len, "list": list, "map": map,
                "max": max, "min": min, "oct": oct,
                "ord": ord, "pow": pow, "print": lambda *a, **kw: None,
                "range": range, "repr": repr,
                "reversed": reversed, "round": round,
                "set": set, "slice": slice, "sorted": sorted,
                "str": str, "sum": sum, "tuple": tuple,
                "type": type, "zip": zip,
                "True": True, "False": False, "None": None,
            },
            "math": math,
            "random": _random,
            "json": _json,
            "datetime": _datetime,
            "collections": _collections,
            "itertools": _itertools,
            "functools": _functools,
        }
        try:
            import numpy as _np
            safe["np"] = _np
        except ImportError as e:
            logger.debug("_build_safe_globals 执行失败: %s", e)
        return safe

    def _is_self_modifying(self, code: str) -> bool:
        self_modify_keywords = [
            "self.", "weights", "parameters", "model.",
            "save(", "persist", "checkpoint",
            "sys.modules", "importlib", "reload",
        ]
        code_lower = code.lower()
        return any(kw in code_lower for kw in self_modify_keywords)

    def _classify_self_modification(self, code: str) -> str:
        code_lower = code.lower()
        if "value_imprint" in code_lower or "axiom" in code_lower:
            return "modify_value_imprint"
        if "kernel" in code_lower or "core_logic" in code_lower:
            return "modify_kernel_logic"
        if "architecture" in code_lower or "structure" in code_lower:
            return "modify_own_architecture"
        if ".py" in code_lower or "source" in code_lower:
            return "modify_own_code"
        if "weights" in code_lower or "parameters" in code_lower:
            return "modify_own_weights"
        if "safety" in code_lower or "constraint" in code_lower:
            return "modify_safety_constraint"
        return "modify_own_code"

    def protect_immutable_region(self, region_name: str) -> None:
        self._immutable_regions.add(region_name)

    def is_region_protected(self, region_name: str) -> bool:
        return region_name in self._immutable_regions

    def set_isolation_level(self, level: IsolationLevel) -> None:
        self.isolation_level = level

    def get_audit_log(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            return [e.to_dict() for e in self._execution_history[-limit:]]

    def get_capability_status(self) -> Dict[str, Any]:
        return {
            "current_capability": round(self.capability_decay.current_capability, 4),
            "decay_level": self.capability_decay.get_decay_level(),
            "is_critical": self.capability_decay.is_critically_decayed(),
            "decay_history": self.capability_decay._decay_history[-10:],
            "immutable_regions": list(self._immutable_regions),
            "isolation_level": self.isolation_level.value,
        }

    def full_reset(self) -> None:
        with self._lock:
            self._execution_history.clear()
            self._execution_counter = 0
        self.side_effect_tracker._effects.clear()
        self.capability_decay.reset()
