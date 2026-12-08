# -*- coding: utf-8 -*-
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class BenchmarkResult:
    name: str
    score: float
    unit: str = "acc"
    samples: int = 0
    duration_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self):
        return f"{self.name}: {self.score:.4f} {self.unit} ({self.samples} samples, {self.duration_ms:.0f}ms)"


@dataclass
class BenchmarkSuiteResult:
    results: List[BenchmarkResult] = field(default_factory=list)
    total_duration_ms: float = 0.0
    passed: int = 0
    failed: int = 0

    def summary(self) -> str:
        lines = [f"{'='*60}",
                 f"  Tiandao Benchmark Suite — {len(self.results)} tests",
                 f"  Passed: {self.passed}  Failed: {self.failed}  "
                 f"Duration: {self.total_duration_ms:.0f}ms",
                 f"{'='*60}"]
        for r in self.results:
            status = "PASS" if r.score > 0 else "FAIL"
            lines.append(f"  [{status}] {r.name:40s}  {r.score:.4f} {r.unit}")
        return "\n".join(lines)
