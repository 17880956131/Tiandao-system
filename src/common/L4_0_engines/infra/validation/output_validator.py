# -*- coding: utf-8 -*-
"""[FORWARD] 原位置转发层 (status: forward)

真实现已下沉到共享层:
    common.L3_0_base.validator.output_validator

本文件仅 re-export，保持既有 import 路径向后兼容，不得在此写业务逻辑。
下沉依据: P585 S0 — C 类跨域基础设施不进训练图，下沉 L3_0_base 共享层复用。
"""
from __future__ import annotations

from common.L3_0_base.validator.output_validator import *  # noqa: F401,F403
from common.L3_0_base.validator.output_validator import (  # noqa: F401
    OutputCheckResult,
    FactConsistencyChecker,
    PhysicsFeasibilityChecker,
    CognitiveStateMatcher,
    OutputValidatorL4367,
    NeuralCircuitValidator,
    NeuralCircuitCheck,
    ENTITY_TOKEN_MAP,
    KG_KNOWN_FACTS,
)

__all__ = [
    'OutputCheckResult',
    'FactConsistencyChecker',
    'PhysicsFeasibilityChecker',
    'CognitiveStateMatcher',
    'OutputValidatorL4367',
    'NeuralCircuitValidator',
    'NeuralCircuitCheck',
    'ENTITY_TOKEN_MAP',
    'KG_KNOWN_FACTS',
]
