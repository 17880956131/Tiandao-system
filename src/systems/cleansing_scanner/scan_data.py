"""TianJie 数据类 — WeightFile / SplitFile / TianJieReport"""

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class WeightFile:
    original_path: str
    python_path: str
    category: str
    version: str
    name: str
    format: str
    size_bytes: int
    status: str = "pending"
    output_path: str = ""
    shape: List[int] = field(default_factory=list)
    dtype: str = ""
    error: str = ""


@dataclass
class SplitFile:
    original_path: str
    name: str
    size_bytes: int
    status: str = "pending"
    parts: List[str] = field(default_factory=list)
    error: str = ""


@dataclass
class TianJieReport:
    timestamp: str
    scanned_weights: int
    cleaned_weights: int
    scanned_datasets: int
    split_datasets: int
    total_input_mb: float
    total_output_mb: float
    errors: List[str] = field(default_factory=list)
    weight_details: List[Dict[str, Any]] = field(default_factory=list)
    dataset_details: List[Dict[str, Any]] = field(default_factory=list)
    report_path: str = ""


__all__ = ["WeightFile", "SplitFile", "TianJieReport"]
