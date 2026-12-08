# -*- coding: utf-8 -*-
"""
系统单例注册表 — 兼容性壳

已下沉到 foundation/system_registry.py
此处保留 re-export 以保持向后兼容。
"""
from __future__ import annotations

from common.L3_0_base.base.module.system_registry import (
    get_system,
    set_system,
    get_stream_server,
    set_stream_server,
    get_orchestrator,
    set_orchestrator,
    get_integration_orchestrator,
    set_integration_orchestrator,
)

__all__ = [
    "get_system", "set_system",
    "get_stream_server", "set_stream_server",
    "get_orchestrator", "set_orchestrator",
    "get_integration_orchestrator", "set_integration_orchestrator",
]
