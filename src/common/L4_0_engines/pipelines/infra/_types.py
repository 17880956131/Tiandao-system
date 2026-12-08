from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


from common.L4_0_engines.pipelines.infra.validator import PipelineStepResult


@dataclass
class PipelineCycleReport:
    cycle: int
    pipeline_results: Dict[str, List[PipelineStepResult]] = field(default_factory=dict)
    residual_applied: List[str] = field(default_factory=list)
    total_elapsed_ms: float = 0.0
    cycle_status: str = "ok"


ContextInjector = Callable[[int, Dict[str, Any]], Dict[str, Any]]
