# -*- coding: utf-8 -*-
"""日志提纯与自检系统 — 类型定义"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class LogFileInfo:
    """日志文件信息"""
    path: str
    size_bytes: int
    mtime: float
    category: str
    level_counts: Dict[str, int] = field(default_factory=dict)
    error_patterns: List[str] = field(default_factory=list)
    summary: str = ""
    compressed: bool = False


@dataclass
class LogHealthReport:
    """日志健康报告"""
    timestamp: float
    total_logs: int
    total_size_mb: float
    error_count: int
    warn_count: int
    critical_issues: List[str] = field(default_factory=list)
    trends: Dict[str, Any] = field(default_factory=dict)
    recommendations: List[str] = field(default_factory=list)
    health_score: float = 1.0

    def summary(self) -> str:
        return (
            f"日志数={self.total_logs}, "
            f"大小={self.total_size_mb:.1f}MB, "
            f"错误={self.error_count}, "
            f"警告={self.warn_count}, "
            f"健康分={self.health_score:.2f}"
        )


@dataclass
class TrainingSample:
    """从日志生成的训练样本"""
    input_text: str
    label_type: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None
