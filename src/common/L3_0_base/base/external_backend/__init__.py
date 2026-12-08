# -*- coding: utf-8 -*-
"""外部后端统一适配接口子包（#71）。

- :class:`ExternalBackend`：统一抽象基类（生命周期复用 BaseModule）。
- :class:`ExternalBackendConfig`：组合配置 schema。
- :class:`DelegatingExternalBackend`：通用委托适配壳（包装既有后端，不重写算法）。
- :func:`build_external_backend`：配置驱动工厂。
- :func:`register_target` / :func:`registered_kinds`：槽位注册表。
"""
from __future__ import annotations

# 登记参考后端槽位（仅写元信息，不导入目标类）。
from common.L3_0_base.base.external_backend import targets  # noqa: F401

from common.L3_0_base.base.external_backend.protocol import (  # noqa: F401
    ExternalBackend,
    ExternalBackendConfig,
    ExternalBackendUnavailableError,
)
from common.L3_0_base.base.external_backend.adapter import (  # noqa: F401
    DelegatingExternalBackend,
)
from common.L3_0_base.base.external_backend.registry import (  # noqa: F401
    register_target,
    registered_kinds,
    build_external_backend,
)
from common.L3_0_base.base.external_backend.router import (  # noqa: F401
    VideoBackendRouter,
    BudgetExceededError,
    LOCAL_SLOT,
    ASYNC_SLOT,
    REALTIME_SLOT,
)

__all__ = [
    "ExternalBackend",
    "ExternalBackendConfig",
    "ExternalBackendUnavailableError",
    "DelegatingExternalBackend",
    "register_target",
    "registered_kinds",
    "build_external_backend",
    "VideoBackendRouter",
    "BudgetExceededError",
    "LOCAL_SLOT",
    "ASYNC_SLOT",
    "REALTIME_SLOT",
]
