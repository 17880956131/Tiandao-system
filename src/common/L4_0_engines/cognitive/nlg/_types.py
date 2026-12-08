from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict


class Intent(Enum):
    GREETING = "greeting"
    QUESTION_HOW = "question_how"
    QUESTION_WHAT = "question_what"
    QUESTION_WHY = "question_why"
    QUESTION_WHO = "question_who"
    QUESTION_WHERE = "question_where"
    QUESTION_SELF = "question_self"
    QUESTION_ABILITY = "question_ability"
    QUESTION_STATE = "question_state"
    QUESTION_FEELING = "question_feeling"
    COMMAND = "command"
    STATEMENT = "statement"
    FAREWELL = "farewell"
    THANKS = "thanks"
    UNKNOWN = "unknown"


@dataclass
class NLGResult:
    reply: str
    intent: Intent
    confidence: float
    emotional_tone: str
    cognitive_snapshot: Dict[str, float]
    template_used: str
    latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reply": self.reply,
            "intent": self.intent.value,
            "confidence": round(self.confidence, 3),
            "tone": self.emotional_tone,
            "energy": round(self.cognitive_snapshot.get("energy", 0.5), 3),
        }
