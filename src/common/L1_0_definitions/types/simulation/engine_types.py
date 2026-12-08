# -*- coding: utf-8 -*-
r"""天道多Agent模拟引擎 — 类型定义

MiroFish 核心类型:
  - LogLevel: 日志级别枚举
  - EntityType/RelationType/Ontology: 本体定义
  - ReACTState/ReACTStep: ReACT报告状态
  - PipelineStage: 管道阶段
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from enum import Enum


class LogLevel(Enum):
    """MiroFish 日志级别"""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"


from common.L1_0_definitions.types.safety.security_entity_types import EntityType


from common.L1_0_definitions.types.kg.self.builder_types import RelationType


# 域前缀别名 — 消除与 kg/self/builder_types 和 safety/security_entity_types 的命名歧义
SimulationEntityType = EntityType
SimulationRelationType = RelationType


@dataclass
class Ontology:
    """MiroFish 本体定义"""
    domain: str
    entity_types: List[EntityType] = field(default_factory=list)
    relation_types: List[RelationType] = field(default_factory=list)
    fallback_entities: List[str] = field(default_factory=lambda: ["Entity", "Node"])

    def get_entity_names(self) -> List[str]:
        return [e.name for e in self.entity_types]

    def get_relation_names(self) -> List[str]:
        return [r.name for r in self.relation_types]


class ReACTState(Enum):
    """MiroFish ReACT状态"""
    THOUGHT = "thought"
    ACTION = "action"
    OBSERVATION = "observation"
    FINAL_ANSWER = "final_answer"


@dataclass
class ReACTStep:
    """MiroFish ReACT步骤"""
    state: ReACTState
    content: str
    tool_name: str = ""
    tool_result: Any = None
    step_idx: int = 0


@dataclass
class PipelineStage:
    """MiroFish 管道阶段定义"""
    name: str
    order: int
    weight: float = 1.0
    status: str = "pending"
    BACK_END: 'Any' = None
    FRONT_END: 'Any' = None
    MIDDLE_WARE: 'Any' = None


__all__ = [
    "LogLevel",
    "EntityType",
    "RelationType",
    "Ontology",
    "ReACTState",
    "ReACTStep",
    "PipelineStage",
]
