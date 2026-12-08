# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Any

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class MatchResult:
    param_name: str
    weight_file: str
    shape_expected: Tuple[int, ...]
    shape_actual: Tuple[int, ...]
    loaded: bool = False
    error: str = ""


@dataclass
class ScanReport:
    total_files: int = 0
    total_params: int = 0
    matched: List[MatchResult] = field(default_factory=list)
    unmatched_files: List[str] = field(default_factory=list)
    unmatched_params: List[str] = field(default_factory=list)
    shape_mismatch: List[MatchResult] = field(default_factory=list)
    already_registered: 'Any' = None
    details: 'Any' = None
    errors: 'Any' = None
    newly_registered: 'Any' = None
    report_path: 'Any' = None
    skipped: 'Any' = None
    elapsed_ms: 'Any' = None
    found_classes: 'Any' = None
    total_scanned: 'Any' = None

    @property
    def loaded_count(self) -> int:
        return len([m for m in self.matched if m.loaded])

    def summary(self) -> str:
        lines = [
            f"文件: {self.total_files}  参数: {self.total_params}",
            f"已加载: {self.loaded_count}  形状不匹配: {len(self.shape_mismatch)}",
        ]
        if self.unmatched_files:
            lines.append(f"未匹配文件: {self.unmatched_files[:5]}")
        if self.unmatched_params:
            lines.append(f"未填充参数: {self.unmatched_params[:5]}")
        return " | ".join(lines)
