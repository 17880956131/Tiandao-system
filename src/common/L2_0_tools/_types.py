# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Callable, Dict, List, Optional


from common.L1_0_definitions.types.knowledge_graph.tamper_types import TamperSeverity


class TamperAction(Enum):
    ALLOW = "allow"
    ALERT = "alert"
    BLOCK = "block"
    AUTO_RESTORE = "auto_restore"


class StorageTier(Enum):
    LOCAL_FAST = "local_fast"
    LOCAL_BACKUP = "local_backup"
    CLOUD = "cloud"


class ModelStatus(Enum):
    EXTRACTED = "extracted"
    CLEANED = "cleaned"
    ADAPTED = "adapted"
    INTEGRATED = "integrated"
    EXPIRED = "expired"


class SnapshotFormat(Enum):
    DIR = "dir"
    ZIP = "zip"


@dataclass
class PluginEvent:
    event_type: str
    source: str = ""
    data: Any = None
    timestamp: float = field(default_factory=time.time)
    context: Dict[str, Any] = field(default_factory=dict)
    propagate: bool = True

    def stop_propagation(self):
        self.propagate = False


@dataclass
class LifecycleEntry:
    model_id: str
    name: str
    source: str
    extracted_at: float
    status: ModelStatus
    model_path: str
    config_path: Optional[str] = None
    model_type: Optional[str] = None
    framework: Optional[str] = None
    task: Optional[str] = None
    model_size_mb: Optional[float] = None
    cleaned_at: Optional[float] = None
    adapted_at: Optional[float] = None
    integrated_at: Optional[float] = None
    expired_at: Optional[float] = None
    last_accessed_at: Optional[float] = None
    extracted_summary: Optional[Dict[str, Any]] = None
    auxiliary_files: List[str] = field(default_factory=list)
    model_card: Optional[Dict[str, Any]] = None
    weight_names: List[str] = field(default_factory=list)
    attribution: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def days_since_integrated(self) -> Optional[float]:
        if self.integrated_at is None:
            return None
        return (time.time() - self.integrated_at) / 86400.0

    def days_since_last_access(self) -> Optional[float]:
        if self.last_accessed_at is None:
            return None
        return (time.time() - self.last_accessed_at) / 86400.0

    def can_clean(self, safe_days: int = 30) -> bool:
        days = self.days_since_integrated()
        if days is None:
            return False
        return days >= safe_days

    @property
    def auxiliary_file_count(self) -> int:
        return len(self.auxiliary_files)

    @property
    def has_model_card(self) -> bool:
        return self.model_card is not None and len(self.model_card) > 0

    @property
    def is_compliant(self) -> bool:
        return self.attribution is not None and len(self.attribution) > 0

    @property
    def attribution_line(self) -> str:
        if self.attribution:
            return self.attribution
        return f"model '{self.name}' from {self.source}"


@dataclass
class Provenance:
    branch: str = ""
    commit: str = ""
    dirty: bool = False
    diff_summary: str = ""
    workspace_root: str = ""
    project_name: str = ""
    exported_at: str = ""
    snapshot_id: str = ""
    AST: 'Any' = None
    HEURISTIC: 'Any' = None
    LLM: 'Any' = None
    SCIP: 'Any' = None


@dataclass
class SnapshotReport:
    format: SnapshotFormat = SnapshotFormat.DIR
    output_path: str = ""
    total_size_mb: float = 0.0
    num_configs: int = 0
    num_weights: int = 0
    num_logs: int = 0
    elapsed_s: float = 0.0
    provenance: Optional[Provenance] = None
    errors: List[str] = field(default_factory=list)


@dataclass
class IntegrityReport:
    checked_at: float
    manifest_path: str
    overall_severity: TamperSeverity
    tampered: bool
    action_taken: TamperAction
    source: Dict[str, Any]
    configs: Dict[str, Any]
    weight_index: Dict[str, Any]
    details: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "checked_at": self.checked_at,
            "manifest_path": self.manifest_path,
            "overall_severity": self.overall_severity.value,
            "tampered": self.tampered,
            "action_taken": self.action_taken.value,
            "source": self.source,
            "configs": self.configs,
            "weight_index": self.weight_index,
            "details": self.details,
        }


@dataclass
class SaveRequest:
    data: Any
    path: str
    tier: StorageTier
    metadata: Dict = field(default_factory=dict)
    priority: int = 0
    timestamp: float = field(default_factory=time.time)
    compressed: bool = True
    callback: Optional[Callable] = None


@dataclass
class WeightVersion:
    version_id: str
    path: str
    tier: StorageTier
    timestamp: float
    metadata: Dict
    file_size: int
    is_cloud_synced: bool = False
