# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from common.L2_0_tools.precision_level import PrecisionLevel


@dataclass
class MemoryEstimate:
    precision: PrecisionLevel
    param_count: int
    param_mb: float
    gradient_mb: float
    optimizer_mb: float
    total_mb: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "precision": self.precision.value,
            "params": f"{self.param_count:,}",
            "params_mb": round(self.param_mb, 1),
            "gradient_mb": round(self.gradient_mb, 1),
            "optimizer_mb": round(self.optimizer_mb, 1),
            "total_mb": round(self.total_mb, 1),
        }

    def fits_in(self, ram_mb: float) -> bool:
        return self.total_mb <= ram_mb
