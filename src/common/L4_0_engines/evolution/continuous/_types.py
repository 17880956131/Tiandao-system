from __future__ import annotations
from dataclasses import dataclass, field
import time
from typing import Any, Dict, List


@dataclass
class SessionState:
    session_id: str
    user_id: str
    cognitive_energy: float = 0.5
    cognitive_entropy: float = 0.3
    cognitive_attention: float = 0.5
    dialog_history: List[Dict[str, str]] = field(default_factory=list)
    working_memory: List[Dict[str, Any]] = field(default_factory=list)
    beliefs_active: List[Dict[str, Any]] = field(default_factory=list)
    cycle_count: int = 0
    last_active: float = field(default_factory=time.time)
    created_at: float = field(default_factory=time.time)
    proactive_queue: List[Dict[str, Any]] = field(default_factory=list)

    def add_dialog_turn(self, user_msg: str, system_reply: str) -> None:
        self.dialog_history.append({
            "role": "user", "content": user_msg, "time": time.time(),
            "id": len(self.dialog_history),
        })
        self.dialog_history.append({
            "role": "assistant", "content": system_reply, "time": time.time(),
            "id": len(self.dialog_history),
        })
        if len(self.dialog_history) > 100:
            self.dialog_history = self.dialog_history[-80:]
        self.last_active = time.time()

    def add_thought(self, thought: str, category: str = "internal") -> bool:
        self.working_memory.append({
            "content": thought, "category": category,
            "time": time.time(), "energy_at_time": self.cognitive_energy,
        })
        if len(self.working_memory) > 50:
            self.working_memory = self.working_memory[-30:]
        return True

    def get_context_window(self, n: int = 10) -> str:
        context = ""
        for entry in self.dialog_history[-n*2:]:
            role = "用户" if entry["role"] == "user" else "我"
            context += f"{role}: {entry['content'][:200]}\n"
        return context.strip()

    def get_idle_seconds(self) -> float:
        return time.time() - self.last_active

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "energy": self.cognitive_energy,
            "entropy": self.cognitive_entropy,
            "attention": self.cognitive_attention,
            "dialog_turns": len(self.dialog_history) // 2,
            "thoughts_stored": len(self.working_memory),
            "cycle_count": self.cycle_count,
            "idle_s": round(self.get_idle_seconds(), 1),
            "proactive_queue_len": len(self.proactive_queue),
        }


@dataclass
class ProactiveThought:
    thought_id: str
    target_user_id: str
    category: str
    content: str
    urgency: float
    energy_at_generation: float
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.thought_id,
            "target_user": self.target_user_id,
            "category": self.category,
            "content": self.content,
            "urgency": round(self.urgency, 3),
            "energy": round(self.energy_at_generation, 3),
            "timestamp": self.timestamp,
        }
