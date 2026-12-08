from dataclasses import dataclass


@dataclass
class TeacherGuidance:
    answer: str
    confidence: float
    source: str
    latency_ms: float
    model: str = ""
    cached: bool = False
