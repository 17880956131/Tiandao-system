# -*- coding: utf-8 -*-
from __future__ import annotations

import time
import math
import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Any


class PeerStatus(Enum):
    ONLINE = "online"
    IDLE = "idle"
    BUSY = "busy"
    OFFLINE = "offline"
    BANNED = "banned"


class TaskVerifyResult(Enum):
    MATCH = "match"
    MISMATCH = "mismatch"
    TIMEOUT = "timeout"


@dataclass
class PeerInfo:
    peer_id: str
    status: PeerStatus = PeerStatus.ONLINE
    last_seen: float = 0.0
    capabilities: Dict[str, Any] = field(default_factory=dict)
    reputation: float = 1.0
    total_contrib: float = 0.0
    tasks_completed: int = 0
    tasks_failed: int = 0
    ip_hash: str = ""
    version: str = "0.1.0"

    def __post_init__(self):
        if self.last_seen == 0.0:
            self.last_seen = time.time()
        if not self.ip_hash:
            self.ip_hash = hashlib.sha256(self.peer_id.encode()).hexdigest()[:12]

    @property
    def success_rate(self) -> float:
        total = self.tasks_completed + self.tasks_failed
        return self.tasks_completed / max(total, 1)

    @property
    def effective_capacity(self) -> float:
        cpu = self.capabilities.get("cpu_cores", 1)
        ram = self.capabilities.get("ram_gb", 1)
        srate = self.tasks_completed / max(self.tasks_completed + self.tasks_failed, 1)
        srate = max(srate, 0.5)
        return math.sqrt(cpu) * math.log(ram + 1) * self.reputation * srate


@dataclass
class SubTask:
    sub_id: str
    parent_task_id: str
    payload: Dict[str, Any]
    assigned_peer: Optional[str] = None
    status: str = "pending"
    result: Optional[Dict[str, Any]] = None
    reward: float = 0.0
    dispatched_at: float = 0.0
    completed_at: float = 0.0
    verification: Optional[TaskVerifyResult] = None


@dataclass
class WasmModule:
    name: str
    wasm_bytes: bytes
    entry_function: str
    memory_pages: int = 256
    gas_limit: int = 1_000_000
    signature: str = ""
