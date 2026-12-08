"""系统注册表 - 全局单例注册中心

唯一真源：common.L3_0_base.base.module.system_registry（[P477] 统一双 registry 分裂）。

背景：启动/装配只 set 到本模块（L5_1_system.registry），而感知循环 _resolve_system()
读 L3_0_base.system_registry——两源各存各的系统单例，导致依赖 L3_0_base.get_system 的
组件（感知→认知注入）拿不到系统、注入断链。

修复：本模块所有 get_*/set_* 全部转发到底层 L3_0_base.system_registry（唯一真源）。
启动 set 到本模块即自动写到底层；任何读 L3_0_base.get_system 的组件都拿到同一系统单例。
"""
from __future__ import annotations

# [P477] 统一双 registry：本模块仅为兼容层，转发到底层唯一真源。
from common.L3_0_base.base.module.system_registry import (  # noqa: F401
    get_system,
    set_system,
    get_orchestrator,
    set_orchestrator,
    get_stream_server,
    set_stream_server,
    get_integration_orchestrator,
    set_integration_orchestrator,
)
