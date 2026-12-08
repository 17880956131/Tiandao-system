# -*- coding: utf-8 -*-
from dataclasses import dataclass
from typing import List


@dataclass
class InjectionScanResult:
    clean: bool
    severity: float
    matched_patterns: List[str]
    transformed_text: str
    recommendation: str
