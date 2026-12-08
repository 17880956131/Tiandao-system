# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class CodeCheckResult:
    passed: bool
    score: float
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CodeVerifyReport:
    verdict: str
    overall_score: float
    kg: CodeCheckResult = field(default_factory=CodeCheckResult)
    tf: CodeCheckResult = field(default_factory=CodeCheckResult)
    nn: CodeCheckResult = field(default_factory=CodeCheckResult)
    sandbox: CodeCheckResult = field(default_factory=CodeCheckResult)
    suggestions: List[str] = field(default_factory=list)
    elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "overall_score": round(self.overall_score, 3),
            "kg": {"passed": self.kg.passed, "score": round(self.kg.score, 3),
                    "errors": self.kg.errors, "warnings": self.kg.warnings,
                    "details": self.kg.details},
            "tf": {"passed": self.tf.passed, "score": round(self.tf.score, 3),
                    "errors": self.tf.errors, "warnings": self.tf.warnings,
                    "details": self.tf.details},
            "nn": {"passed": self.nn.passed, "score": round(self.nn.score, 3),
                    "errors": self.nn.errors, "warnings": self.nn.warnings},
            "sandbox": {"passed": self.sandbox.passed, "score": round(self.sandbox.score, 3),
                         "errors": self.sandbox.errors, "details": self.sandbox.details},
            "suggestions": self.suggestions,
            "elapsed_ms": round(self.elapsed_ms, 1),
        }
