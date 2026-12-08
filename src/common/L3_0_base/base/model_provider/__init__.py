# -*- coding: utf-8 -*-
"""统一模型适配契约 — 包入口

P1036 缺失项 #1 核心侧导出。
业务层推荐：from common.L3_0_base.base.model_provider import get_provider
"""

from common.L3_0_base.base.model_provider.types import (
    ChatMessage,
    ChatResponse,
    ModelCapabilities,
    ProviderError,
    ProviderNetworkDisabledError,
    ProviderNotAvailableError,
    ToolCall,
    ToolSpec,
)

from common.L3_0_base.base.model_provider.base import ModelProvider

from common.L3_0_base.base.model_provider.mock_provider import (
    OfflineModelProvider,
    MockModelProvider,
)

from common.L3_0_base.base.model_provider.factory import (
    ModelProviderFactory,
    create_provider,
    get_provider,
    register_provider_type,
    reset_provider,
)

# OpenAICompatibleProvider 由并行智能体负责，惰性导出，缺失不报错
try:
    from common.L3_0_base.base.model_provider.openai_compatible_provider import (
        OpenAICompatibleProvider,
    )
except ImportError:
    OpenAICompatibleProvider = None  # type: ignore


__all__ = [
    # types
    "ChatMessage",
    "ChatResponse",
    "ModelCapabilities",
    "ToolCall",
    "ToolSpec",
    "ProviderError",
    "ProviderNotAvailableError",
    "ProviderNetworkDisabledError",
    # base
    "ModelProvider",
    # degraded / offline 兜底（规范名 + 兼容别名）
    "OfflineModelProvider",
    "MockModelProvider",
    # factory
    "ModelProviderFactory",
    "create_provider",
    "get_provider",
    "reset_provider",
    "register_provider_type",
    # optional (并行方)
    "OpenAICompatibleProvider",
]
