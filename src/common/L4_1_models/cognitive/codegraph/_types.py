# -*- coding: utf-8 -*-
"""天道 CodeGraph 类型定义"""

from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field


@dataclass
class ParsedQuery:
    """结构化查询"""
    raw: str
    kind_filter: Optional[str] = None
    name_filter: Optional[str] = None
    terms: List[str] = field(default_factory=list)
    max_results: int = 30

    def __repr__(self) -> str:
        parts = [f"terms={self.terms}"]
        if self.kind_filter: parts.append(f"kind:{self.kind_filter}")
        if self.name_filter: parts.append(f"name:{self.name_filter}")
        return f"Query({' '.join(parts)})"


@dataclass
class CodeGraphSearchResult:
    """搜索结果"""
    node_id: str
    name: str
    kind: str
    score: float
    confidence: str = "low"
    match_details: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"SR({self.name} {self.kind} score={self.score:.2f} {self.confidence})"
