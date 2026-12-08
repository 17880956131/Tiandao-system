# -*- coding: utf-8 -*-
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List


from common.L4_0_engines.agents.thor._types import EventType


@dataclass
class TimedEvent:
    timestamp_ms: float
    event_type: EventType
    payload: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionMacro:
    name: str
    events: List[TimedEvent] = field(default_factory=list)
    screen_width: int = 640
    screen_height: int = 480
    session_id: str = ""
    created_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        if not self.events:
            return 0.0
        return self.events[-1].timestamp_ms

    @property
    def event_count(self) -> int:
        return len(self.events)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "events": [
                {"ts": e.timestamp_ms,
                 "type": e.event_type.value,
                 "payload": e.payload}
                for e in self.events
            ],
            "screen": [self.screen_width, self.screen_height],
            "session_id": self.session_id,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> ActionMacro:
        events = []
        for ed in d.get("events", []):
            et = EventType(ed["type"]) if "type" in ed else EventType.WAIT
            events.append(TimedEvent(
                timestamp_ms=ed.get("ts", 0),
                event_type=et,
                payload=ed.get("payload", {}),
            ))
        screen = d.get("screen", [640, 480])
        return cls(
            name=d.get("name", "unnamed"),
            events=events,
            screen_width=screen[0],
            screen_height=screen[1],
            session_id=d.get("session_id", ""),
            created_at=d.get("created_at", time.time()),
            metadata=d.get("metadata", {}),
        )
