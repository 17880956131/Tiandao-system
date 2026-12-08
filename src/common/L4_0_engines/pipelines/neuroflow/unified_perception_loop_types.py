"""stub: unified_perception_loop_types — 感知循环类型定义"""


from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from enum import Enum


from common.L1_0_definitions.types.cognitive.perception_loop.unified.perception.loop.types import LoopPhase


from common.L1_0_definitions.types.cognitive.perception_loop.unified.perception.loop.types import LoopResult


from common.L1_0_definitions.types.cognitive.perception_loop.unified.perception.loop.types import PerceptionData


from common.L1_0_definitions.types.cognitive.perception_loop.unified.perception.loop.types import InputVerificationReport


from common.L3_0_base.cognitive.core import CognitiveState


@dataclass
class PerceptionFrame:
    frame_id: str = ""
    data: Any = None


@dataclass
class AttentionFocus:
    target: str = ""
    weight: float = 0.0


@dataclass
class MemoryQuery:
    query: str = ""
    top_k: int = 5


@dataclass
class ActionDecision:
    action: str = ""
    confidence: float = 0.0
    params: Dict[str, Any] = field(default_factory=dict)


from common.L1_0_definitions.types.cognitive.perception_loop.unified.perception.loop.types import ActionPlan


from common.L1_0_definitions.types.cognitive.perception_loop.unified.perception.loop.types import FeedbackData


from common.L4_0_engines.infra.sandbox.verifier import VerificationReport


__all__ = [
    "LoopPhase", "LoopResult", "PerceptionData", "InputVerificationReport",
    "CognitiveState", "PerceptionFrame", "AttentionFocus", "MemoryQuery",
    "ActionDecision", "ActionPlan", "FeedbackData", "VerificationReport",
]
