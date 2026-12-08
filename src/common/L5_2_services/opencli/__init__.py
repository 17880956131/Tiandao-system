# -*- coding: utf-8 -*-
"""
opencli — 子模块
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

_MODULE_MAP = {
    'AdapterLoadError': '.runtime.runtime',
    'CommandExecutionError': '.runtime.runtime',
    'DualModeAdapter': '.runtime.adapter',
    'EmptyOutputError': '.runtime.runtime',
    'ErrorSeverity': '.runtime.runtime',
    'ExitCode': '.runtime.runtime',
    'HookEvent': '.runtime.hooks',
    'LifecycleHookBus': '.runtime.hooks',
    'ManifestCache': '.runtime.core',
    'ModuleAuthError': '.runtime.runtime',
    'ModuleConnectError': '.runtime.runtime',
    'ModuleDef': '.runtime.adapter',
    'ModuleMode': '.runtime.adapter',
    'OpenCLIPatternsEngine': '.runtime.runtime',
    'OutputFormat': '.runtime.runtime',
    'OutputFormatter': '.runtime.core',
    'SEVERITY_EMOJI': '.runtime.runtime',
    'TimeoutError': '.runtime.runtime',
    'TypedError': '.runtime.runtime',
    'apply_all_opencli_integrations': '.integration',
    'get_opencli_engine': '.runtime.runtime',
    'register_opencli_tools': '.integration',
    'upgrade_intent_router_for_opencli': '.integration',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
