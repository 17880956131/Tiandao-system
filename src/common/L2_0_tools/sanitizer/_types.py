import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class ValidationStatus(Enum):
    PASSED = "passed"
    FAILED_SHAPE = "failed_shape"
    FAILED_MISSING_KEY = "failed_missing_key"
    FAILED_NAN = "failed_nan"
    FAILED_DIMENSION = "failed_dimension"


@dataclass
class ValidationReport:
    status: ValidationStatus
    module: str
    checks: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    weight_keys: List[str] = field(default_factory=list)
    model_source: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "module": self.module,
            "passed": self.status == ValidationStatus.PASSED,
            "checks": self.checks,
            "errors": self.errors,
            "warnings": self.warnings,
            "timestamp": self.timestamp,
            "weight_keys": self.weight_keys[:50],
            "model_source": self.model_source,
        }


@dataclass
class ExtractManifest:
    source: str
    model_name: str
    extraction_time: float = field(default_factory=time.time)
    raw_weights_dir: str = ""
    raw_params_dir: str = ""
    raw_vocab_dir: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "model_name": self.model_name,
            "extraction_time": self.extraction_time,
            "raw_weights_dir": self.raw_weights_dir,
            "raw_params_dir": self.raw_params_dir,
            "raw_vocab_dir": self.raw_vocab_dir,
            "metadata": self.metadata,
        }


@dataclass
class ProcessManifest:
    extract_id: str
    steps: List[str] = field(default_factory=list)
    sanitizer_version: str = "1.0"
    adapter_target: str = ""
    validation_report: Optional[ValidationReport] = None
    promoted: bool = False
    promotion_time: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "extract_id": self.extract_id,
            "steps": self.steps,
            "sanitizer_version": self.sanitizer_version,
            "adapter_target": self.adapter_target,
            "promoted": self.promoted,
            "promotion_time": self.promotion_time,
            "timestamp": self.timestamp,
            "validation": self.validation_report.to_dict() if self.validation_report else None,
        }
