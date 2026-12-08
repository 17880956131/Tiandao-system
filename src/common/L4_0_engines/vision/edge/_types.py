# -*- coding: utf-8 -*-
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class EdgeNode:
    node_id: str
    node_type: str
    capabilities: dict = field(default_factory=dict)
    connected_at: float = field(default_factory=time.time)
    last_heartbeat: float = field(default_factory=time.time)
    telemetry: dict = field(default_factory=dict)
    visual_buffer: deque = field(default_factory=lambda: deque(maxlen=30))
    commands_sent: int = 0
    compute_tasks: int = 0
