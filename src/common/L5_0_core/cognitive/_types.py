# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum


class AIMode(Enum):
    OFFLINE = "offline"
    MINIMAL = "minimal"
    REDUCED = "reduced"
    FULL = "full"


class CognitivePriority(Enum):
    IDLE = 0
    LOW = 1
    NORMAL = 2
    HIGH = 3
    CRITICAL = 4


class AIProvider(Enum):
    MOCK = "mock"
    LOCAL = "local"
    TIANDAD_INTERNAL = "tiandao_internal"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


@dataclass
class ComputeBudget:
    total_tflops: float = 100.0
    allocated_tflops: float = 0.0

    @property
    def available_tflops(self) -> float:
        return self.total_tflops - self.allocated_tflops

    @property
    def utilization(self) -> float:
        return self.allocated_tflops / self.total_tflops if self.total_tflops > 0 else 0.0


@dataclass
class AIClientConfig:
    provider: AIProvider = AIProvider.MOCK
    model_name: str = "default"
    cache_decisions: bool = True
    max_tokens: int = 2048
    temperature: float = 0.7
