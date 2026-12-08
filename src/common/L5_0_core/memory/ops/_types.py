# -*- coding: utf-8 -*-
from dataclasses import dataclass, field
from typing import List


@dataclass
class MemoryPreloadReport:
    memory_count: int = 0
    memory_avg_energy: float = 0.0
    kg_nodes: int = 0
    kg_edges: int = 0
    state_restored: bool = False
    state_tick: int = 0
    state_agents: int = 0
    knowledge_db_rows: int = 0
    duration_s: float = 0.0
    errors: List[str] = field(default_factory=list)
