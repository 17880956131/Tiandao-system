# -*- coding: utf-8 -*-
"""OpenCLI Typed Error System — 重导出桥接

真实定义已统一到 common.L1_0_definitions.types.opencli.runtime.types
"""
from common.L1_0_definitions.types.opencli.runtime.types import (
    ExitCode,
    ErrorSeverity,
    SEVERITY_EMOJI,
    TypedError,
    ModuleConnectError,
    ModuleAuthError,
    ConfigSchemaError,
    EmptyOutputError,
    TimeoutError,
    AdapterLoadError,
    CommandExecutionError,
)

__all__ = [
    'ExitCode', 'ErrorSeverity', 'SEVERITY_EMOJI',
    'TypedError', 'ModuleConnectError', 'ModuleAuthError',
    'ConfigSchemaError', 'EmptyOutputError', 'TimeoutError',
    'AdapterLoadError', 'CommandExecutionError',
]
