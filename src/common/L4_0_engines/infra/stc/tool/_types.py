from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class ToolDomain(Enum):
    INDUSTRIAL_DESIGN = "industrial_design"
    IOT_EMBEDDED = "iot_embedded"
    ELECTRONICS_EDA = "electronics_eda"
    SEMICONDUCTOR_SOC = "semiconductor_soc"
    VIRTUAL_WORLD = "virtual_world"
    INTERNAL = "internal"


@dataclass
class ToolCapability:
    tool_id: str
    name: str
    domain: ToolDomain
    description: str
    keywords: List[str]
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]
    execute_fn: Optional[Callable] = None
    reliability_score: float = 0.8
    avg_latency_ms: float = 0.0
    success_count: int = 0
    failure_count: int = 0
    total_productions: int = 0
    EXECUTE: 'Any' = None
    MONITOR: 'Any' = None
    QUERY: 'Any' = None
    STREAM: 'Any' = None

    @property
    def success_rate(self) -> float:
        return self.success_count / max(self.success_count + self.failure_count, 1)

    def record_result(self, success: bool, latency_ms: float) -> None:
        if success:
            self.success_count += 1
        else:
            self.failure_count += 1
        self.total_productions += 1
        self.avg_latency_ms = 0.8 * self.avg_latency_ms + 0.2 * latency_ms
        self.reliability_score = 0.7 * self.reliability_score + 0.3 * float(success)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.tool_id,
            "name": self.name,
            "domain": self.domain.value,
            "keywords": self.keywords,
            "reliability": round(self.reliability_score, 4),
            "success_rate": round(self.success_rate, 4),
            "productions": self.total_productions,
            "avg_latency_ms": round(self.avg_latency_ms, 2),
        }
