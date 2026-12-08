# -*- coding: utf-8 -*-
"""推理内核 (Reasoners) — 可插拔推理后端

统一入口: get_reasoner() 按 configs/model/reasoner.yaml 返回推理器实例。
"""

from common.L4_0_engines.agents.reasoners.stub_reasoner import (
    DegradedReasoner,
    StubReasoner,
)
from common.L4_0_engines.agents.reasoners.ollama_reasoner import OllamaReasoner
from common.L4_0_engines.agents.reasoners.local.model.reasoner import LocalModelReasoner
from common.L4_0_engines.agents.reasoners.reasoner_factory import (
    create_reasoner, get_reasoner, reset_reasoner,
)

__all__ = [
    "DegradedReasoner", "StubReasoner",
    "OllamaReasoner", "LocalModelReasoner",
    "create_reasoner", "get_reasoner", "reset_reasoner",
]
