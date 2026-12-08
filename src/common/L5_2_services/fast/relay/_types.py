# -*- coding: utf-8 -*-
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class RelayStage(Enum):
    PERCEPTION = "perception"
    FEATURE = "feature"
    SEMANTIC = "semantic"
    DECISION = "decision"


class ExitReason(Enum):
    ALL_STAGES_COMPLETE = "all_stages_complete"
    EARLY_HIGH_CONFIDENCE = "early_high_confidence"
    TIMEOUT = "timeout"
    ERROR = "error"


from common.L3_0_base.base.stage.stage import StageOutput


@dataclass
class RelayContext:
    frame: Any = None
    eeg_signal: Any = None
    timeout_ms: float = 3000.0
    _results: Dict[str, StageOutput] = field(default_factory=dict)
    _start_time: float = 0.0

    def __post_init__(self):
        self._start_time = time.perf_counter()

    def set_result(self, stage: str, output: StageOutput):
        self._results[stage] = output

    def get_result(self, stage: str) -> Optional[StageOutput]:
        return self._results.get(stage)

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._start_time) * 1000

    @property
    def all_stages(self) -> List[StageOutput]:
        return list(self._results.values())


@dataclass
class RelayEngineConfig:
    timeout_ms: float = 3000.0
    early_exit_confidence: float = 0.9
    min_confidence_threshold: float = 0.3
    enable_eeg_parallel: bool = True


@dataclass
class RelayResult:
    final_stage: str
    final_confidence: float
    final_data: Dict[str, Any] = field(default_factory=dict)
    total_elapsed_ms: float = 0.0
    exit_reason: ExitReason = ExitReason.ALL_STAGES_COMPLETE
    stage_details: List[StageOutput] = field(default_factory=list)
