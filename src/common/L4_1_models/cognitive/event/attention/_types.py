from dataclasses import dataclass, field
from typing import Dict, Any, Optional


@dataclass
class EventAttentionResult:
    attended_events: list
    attention_weights: Any
    context_vector: Any
    processing_time: float
