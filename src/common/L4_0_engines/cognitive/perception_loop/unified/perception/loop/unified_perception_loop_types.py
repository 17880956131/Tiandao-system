"""stub: unified_perception_loop_types — 统一感知循环类型"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


from common.L1_0_definitions.types.cognitive.perception_loop.unified.perception.loop.types import PerceptionData


from common.L3_0_base.cognitive.core import CognitiveState


from common.L1_0_definitions.types.cognitive.perception_loop.unified.perception.loop.types import ActionPlan


from common.L1_0_definitions.types.cognitive.perception_loop.unified.perception.loop.types import FeedbackData


from common.L4_0_engines.infra.sandbox.verifier import VerificationReport


from common.L1_0_definitions.types.cognitive.perception_loop.unified.perception.loop.types import InputVerificationReport


__all__ = [
    "PerceptionData", "CognitiveState", "ActionPlan",
    "FeedbackData", "VerificationReport", "InputVerificationReport",
]
