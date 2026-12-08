# -*- coding: utf-8 -*-
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class GraphNode:
    id: str
    kind: str
    name: str
    attributes: Dict[str, Any] = field(default_factory=dict)
    parent: Optional[str] = None
    children: List[str] = field(default_factory=list)
    indegree: int = 0
    outdegree: int = 0
    depth: int = 0
    embedding: Optional[np.ndarray] = None

    def __repr__(self) -> str:
        return f"GraphNode(id={self.id}, kind={self.kind}, name={self.name})"


@dataclass
class GraphEdge:
    source: str
    target: str
    kind: str
    weight: float = 1.0
    provenance: str = "heuristic"
    metadata: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.5

    @property
    def key(self) -> Tuple[str, str, str]:
        return (self.source, self.target, self.kind)

    def __repr__(self) -> str:
        return f"Edge({self.source} -[{self.kind}]-> {self.target}, w={self.weight:.2f})"
