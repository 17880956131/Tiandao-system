# -*- coding: utf-8 -*-
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


class InitMode(Enum):
    ASYNC_PARALLEL = "async_parallel"
    SYNC_PARALLEL = "sync_parallel"
    SEQUENTIAL = "sequential"


@dataclass
class InitStep:
    method: str
    attr: str
    stage: str
    deps: Set[str] = field(default_factory=set)
    mode: InitMode = InitMode.ASYNC_PARALLEL
    priority: int = 50
    timeout: float = 30.0
    retry: int = 3
    init_fn: Optional[Callable] = None

    def __lt__(self, other):
        return self.priority > other.priority


@dataclass
class InitBatch:
    batch_id: int
    steps: List[InitStep]
    mode: InitMode
    barrier: Optional[threading.Barrier] = None
    completed: int = 0
    errors: List[Tuple[str, str]] = field(default_factory=list)

    def __len__(self):
        return len(self.steps)


@dataclass
class InitReportTypes:
    total_steps: int = 0
    total_batches: int = 0
    parallel_steps: int = 0
    sequential_steps: int = 0
    total_time_ms: float = 0.0
    batch_times_ms: List[float] = field(default_factory=list)
    errors: List[Tuple[str, str]] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"总步骤={self.total_steps}, "
            f"总批次={self.total_batches}, "
            f"并行={self.parallel_steps}, "
            f"顺序={self.sequential_steps}, "
            f"耗时={self.total_time_ms:.0f}ms, "
            f"错误={len(self.errors)}"
        )
