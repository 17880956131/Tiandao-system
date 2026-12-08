
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple


@dataclass
class EncodedFrame:
    frame_id: int
    timestamp: float
    blocks: list
    global_motion: Tuple[float, float]
    metadata: Dict[str, Any]


@dataclass
class DecodedFrame:
    frame_id: int
    image: Any
    quality_score: float
