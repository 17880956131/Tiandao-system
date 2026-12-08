# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Any  # p1-cleanup auto
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class RefineryReport:
    loaded: int = 0
    decode_failed: int = 0
    cleaned: int = 0
    scored: int = 0
    distilled: int = 0
    merged_into: int = 0
    pruned: int = 0
    kept: int = 0
    size_before_mb: float = 0.0
    size_after_mb: float = 0.0
    duration_ms: float = 0.0
    score_distribution: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    components_found: 'Any' = None
    corrupted_found: 'Any' = None
    duplicates_found: 'Any' = None
    reclaimable_mb: 'Any' = None
    refine_time: 'Any' = None
    refined_components: 'Any' = None
    scan_time: 'Any' = None
    skipped_components: 'Any' = None
    total_files_scanned: 'Any' = None
    total_size_mb: 'Any' = None

    def summary(self) -> str:
        parts = [f"加载={self.loaded}"]
        if self.decode_failed:
            parts.append(f"解码失败={self.decode_failed}")
        if self.cleaned:
            parts.append(f"清洗={self.cleaned}")
        if self.distilled:
            parts.append(f"蒸馏合并={self.distilled}→{self.merged_into}")
        if self.pruned:
            parts.append(f"剪枝={self.pruned}")
        parts.append(f"保留={self.kept}")
        parts.append(f"{self.size_before_mb:.1f}MB→{self.size_after_mb:.1f}MB")
        parts.append(f"{self.duration_ms:.0f}ms")
        return " | ".join(parts)


@dataclass
class MemoryRecord:
    filepath: Path
    filename: str
    raw: str
    size: int
    timestamp: float = 0.0
    memory_id: str = ""
    sequence_id: int = 0
    energy: float = 0.5
    entropy: float = 0.5
    amplitude: float = 0.5
    frequency: float = 0.0
    spectrum_flat: List[float] = field(default_factory=list)
    attention_flat: List[float] = field(default_factory=list)
    pattern: List[float] = field(default_factory=list)
    tone: str = ""
    insight: str = ""
    quality_score: float = 0.0
    is_distilled: bool = False
    distilled_from: List[str] = field(default_factory=list)
    distilled_descriptions: List[str] = field(default_factory=list)
    decoded: bool = False
    clean_applied: bool = False
