# -*- coding: utf-8 -*-
"""天道模块运行时架构 — OpenCLI 类型定义

OpenCLI (Chrome DevTools CLI 框架) 核心可迁移设计模式:

1. Typed Errors + Unix Exit Codes (errors.ts — 9类结构化错误)
2. Dual-Mode Adapter (YAML配置 + TS函数 双模式)
3. Manifest Precompilation (cli-manifest.json 预编译)
4. Hooks 生命周期系统 (onStartup/onBeforeExecute/onAfterExecute)
5. Multi-Format Output (table/json/yaml/md/csv 6种格式)
6. Plugin Architecture

用法:
    from common.L5_0_core.opencli_runtime_types import (
        ExitCode, TypedError, ModuleDef, ModuleMode,
        HookEvent, OutputFormat, CommandExecutionError,
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Callable, Dict, List, Optional, Tuple


# ═══════════════════════════════════════════════════════
# 1. Typed Error System (OpenCLI errors.ts — Unix sysexits.h)
# ═══════════════════════════════════════════════════════


class ExitCode(IntEnum):
    """OpenCLI Unix sysexits.h — 标准退出码"""
    OK = 0
    USAGE_ERROR = 2          # 参数错误
    EMPTY_RESULT = 66        # EX_NOINPUT — 空结果
    SERVICE_UNAVAIL = 69     # EX_UNAVAILABLE — 服务不可用
    TEMPFAIL = 75            # EX_TEMPFAIL — 临时故障
    NOPERM = 77              # EX_NOPERM — 权限拒绝
    CONFIG_ERROR = 78        # EX_CONFIG — 配置错误
    INTERRUPTED = 130        # SIGINT


class ErrorSeverity(str, Enum):
    INFO = "info"
    WARN = "warn"
    ERROR = "error"
    FATAL = "fatal"


SEVERITY_EMOJI = {
    ErrorSeverity.INFO: "ℹ️",
    ErrorSeverity.WARN: "⚠️",
    ErrorSeverity.ERROR: "❌",
    ErrorSeverity.FATAL: "💥",
}


@dataclass
class TypedError(Exception):
    """OpenCLI 类型化错误 — code + exit_code + hint

    OpenCLI 设计:
      - code: 机器可读错误代码 (BROWSER_CONNECT, AUTH_REQUIRED 等)
      - exit_code: Unix sysexits.h 规范退出码
      - hint: 人类可读的修复建议
      - severity: emoji 编码严重级别
    """
    message: str
    code: str = "GENERIC"
    exit_code: int = ExitCode.USAGE_ERROR
    severity: ErrorSeverity = ErrorSeverity.ERROR
    hint: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "message": self.message,
            "exit_code": self.exit_code,
            "severity": self.severity.value,
            "hint": self.hint,
            "details": self.details,
        }

    def to_cli(self) -> str:
        """OpenCLI 错误渲染 — emoji + 消息 + hint"""
        emoji = SEVERITY_EMOJI.get(self.severity, "❌")
        parts = [f"{emoji} [{self.code}] {self.message}"]
        if self.hint:
            parts.append(f"   💡 {self.hint}")
        return "\n".join(parts)

    def __str__(self):
        return self.to_cli()


class ModuleConnectError(TypedError):
    def __init__(self, module: str, reason: str = ""):
        super().__init__(
            message=f"Cannot connect to module: {module}",
            code="MODULE_CONNECT",
            exit_code=ExitCode.SERVICE_UNAVAIL,
            severity=ErrorSeverity.FATAL,
            hint=f"Check if '{module}' is loaded and running. {reason}",
            details={"module": module, "reason": reason},
        )


class ModuleAuthError(TypedError):
    def __init__(self, module: str, permission: str = ""):
        super().__init__(
            message=f"Auth required for {module}",
            code="MODULE_AUTH",
            exit_code=ExitCode.NOPERM,
            severity=ErrorSeverity.ERROR,
            hint=f"Grant '{permission or 'execute'}' permission to {module} "
                 f"in module_integration.yaml",
            details={"module": module, "permission": permission},
        )


class ConfigSchemaError(TypedError):
    def __init__(self, path: str, field: str = "", expected: str = ""):
        super().__init__(
            message=f"Invalid config: {path}" + (f" (field: {field})" if field else ""),
            code="CONFIG_SCHEMA",
            exit_code=ExitCode.CONFIG_ERROR,
            severity=ErrorSeverity.FATAL,
            hint=f"Expected {expected or 'valid value'}. "
                 f"Check configs/systems/integration/module_integration.yaml",
            details={"path": path, "field": field, "expected": expected},
        )


class EmptyOutputError(TypedError):
    def __init__(self, module: str, context: str = ""):
        super().__init__(
            message=f"{module} returned empty result",
            code="EMPTY_OUTPUT",
            exit_code=ExitCode.EMPTY_RESULT,
            severity=ErrorSeverity.WARN,
            hint=f"The module executed but produced no output. {context}",
            details={"module": module},
        )


class TimeoutError(TypedError):
    def __init__(self, module: str, timeout_s: float = 30.0):
        super().__init__(
            message=f"{module} timed out after {timeout_s:.0f}s",
            code="TIMEOUT",
            exit_code=ExitCode.TEMPFAIL,
            severity=ErrorSeverity.ERROR,
            hint="Increase timeout in config or simplify the task.",
            details={"module": module, "timeout_s": timeout_s},
        )


class AdapterLoadError(TypedError):
    def __init__(self, module: str, reason: str = ""):
        super().__init__(
            message=f"Failed to load adapter: {module}",
            code="ADAPTER_LOAD",
            exit_code=ExitCode.SERVICE_UNAVAIL,
            severity=ErrorSeverity.ERROR,
            hint=f"Check the module definition. {reason}",
            details={"module": module},
        )


# ═══════════════════════════════════════════════════════
# 2. Dual-Mode Module Adapter (OpenCLI YAML + TS 双模式)
# ═══════════════════════════════════════════════════════


class ModuleMode(str, Enum):
    YAML = "yaml"        # 声明式管道
    PYTHON = "python"    # 编程式函数


@dataclass
class ModuleDef:
    """OpenCLI CliCommand 等价 — 模块定义

    支持两种模式:
      - YAML: 声明式管道定义 (无需写Python代码)
      - PYTHON: 编程式 func 函数 (完整能力)
    """
    name: str                    # 模块名
    description: str = ""
    mode: ModuleMode = ModuleMode.PYTHON
    # YAML 模式
    yaml_path: str = ""          # YAML 管道文件路径
    pipeline: List[dict] = field(default_factory=list)
    # Python 模式
    func: Optional[Callable] = None
    module_path: str = ""        # Python 模块路径 (延迟加载)
    # 通用
    args: List[dict] = field(default_factory=list)
    category: str = "general"
    timeout_s: float = 30.0
    retry_count: int = 0
    tags: List[str] = field(default_factory=list)
    # 元数据
    version: str = "0.1.0"
    author: str = ""
    source: str = "builtin"      # builtin | plugin | user


# ═══════════════════════════════════════════════════════
# 4. Hooks 生命周期总线 (OpenCLI hooks.ts)
# ═══════════════════════════════════════════════════════


class HookEvent(str, Enum):
    ON_STARTUP = "on_startup"          # 模块全部注册完成后
    ON_BEFORE_EXECUTE = "on_before_execute"  # 每个模块执行前
    ON_AFTER_EXECUTE = "on_after_execute"    # 每个模块执行后
    ON_ERROR = "on_error"              # 模块出错时
    ON_SHUTDOWN = "on_shutdown"        # 系统关闭


# ═══════════════════════════════════════════════════════
# 5. Multi-Format Output (OpenCLI output.ts — 6种格式)
# ═══════════════════════════════════════════════════════


class OutputFormat(str, Enum):
    TABLE = "table"
    JSON = "json"
    YAML = "yaml"
    MARKDOWN = "markdown"
    CSV = "csv"
    PLAIN = "plain"


# ═══════════════════════════════════════════════════════
# 错误类型别名 (兼容性)
# ═══════════════════════════════════════════════════════

CommandExecutionError = AdapterLoadError  # 向后兼容别名
