from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List


class TeacherRole(Enum):
    PRIMARY = auto()
    SECONDARY = auto()
    DIVERSITY = auto()
    SPECIALIST = auto()


class EnsembleMethod(Enum):
    WEIGHTED_AVERAGE = auto()
    CONSENSUS = auto()
    BOOTSTRAP = auto()
    STACKING = auto()


@dataclass
class TeacherModel:
    name: str
    adapter: Any = None
    weight: float = 1.0
    role: TeacherRole = TeacherRole.PRIMARY
    ready: bool = False
    api_type: str = "chat"
    latency_ms: float = 0.0
    total_calls: int = 0
    failed_calls: int = 0

    @property
    def success_rate(self) -> float:
        if self.total_calls == 0:
            return 0.0
        return (self.total_calls - self.failed_calls) / self.total_calls

    def __post_init__(self):
        if isinstance(self.role, str):
            self.role = TeacherRole[self.role.upper()] if self.role.upper() in TeacherRole.__members__ else TeacherRole.PRIMARY


@dataclass
class MultiTeacherConfig:
    teachers: List[Dict[str, Any]] = field(default_factory=list)
    ensemble_method: str = "weighted_average"
    consensus_threshold: float = 0.6
    fallback_enabled: bool = True
    cache_enabled: bool = True
    max_cache_size: int = 500
    max_teachers: int = 0
    auto_discover: bool = True
    ollama_url: str = "http://localhost:11434"
    min_size_gb: float = 0.5
    max_total_size_gb: float = 0.0
    preferred_roles: List[str] = field(default_factory=lambda: ["primary", "secondary", "diversity"])
