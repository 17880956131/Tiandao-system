"""系统注册表 - 全局单例注册中心（薄壳重导出）

正本已迁移到 common.L5_1_system.registry。
本文件保留兼容入口。

迁移记录:
  - 2026-07-13: 迁移正本到 common.L5_1_system.registry
"""
from common.L5_1_system.registry import (
    get_system,
    set_system,
    get_orchestrator,
    set_orchestrator,
    get_stream_server,
    set_stream_server,
    get_integration_orchestrator,
    set_integration_orchestrator,
)

__all__ = [
    "get_system",
    "set_system",
    "get_orchestrator",
    "set_orchestrator",
    "get_stream_server",
    "set_stream_server",
    "get_integration_orchestrator",
    "set_integration_orchestrator",
]
