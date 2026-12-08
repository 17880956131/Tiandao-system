from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class VersionManifest:
    manifest_id: str = ""
    created_at: str = ""
    git_commit: str = ""
    git_branch: str = ""
    weights_version: str = ""
    weights_snapshot_id: str = ""
    data_version: str = ""
    kg_slice_ids: List[str] = field(default_factory=list)
    integrity_checksum: str = ""
    label: str = ""
    python_version: str = ""
    system_version: str = "2.0.0"
    component_checksums: Dict[str, str] = field(default_factory=dict)
    files: 'Any' = None
    metadata: 'Any' = None
    timestamp: 'Any' = None
    version: 'Any' = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "manifest_id": self.manifest_id,
            "created_at": self.created_at,
            "git_commit": self.git_commit,
            "git_branch": self.git_branch,
            "weights_version": self.weights_version,
            "weights_snapshot_id": self.weights_snapshot_id,
            "data_version": self.data_version,
            "kg_slice_ids": self.kg_slice_ids,
            "integrity_checksum": self.integrity_checksum,
            "label": self.label,
            "python_version": self.python_version,
            "system_version": self.system_version,
            "component_checksums": self.component_checksums,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> VersionManifest:
        return cls(**{k: d.get(k, "") for k in [
            "manifest_id", "created_at", "git_commit", "git_branch",
            "weights_version", "weights_snapshot_id", "data_version",
            "kg_slice_ids", "integrity_checksum", "label",
            "python_version", "system_version", "component_checksums",
        ]})

    def summary(self) -> str:
        return (
            f"[{self.label or 'unnamed'}] "
            f"git={self.git_commit[:8]} "
            f"weights={self.weights_version} "
            f"data={self.data_version} "
            f"@{self.created_at}"
        )
