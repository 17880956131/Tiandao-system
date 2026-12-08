import json
import os
from pathlib import Path

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from common.L1_0_definitions.constants.path_constants import OUTPUT_DIR as LOGS_OUTPUT_DIR


class DependencySeverity(Enum):
    CRITICAL = "critical"
    CORE = "core"
    OPTIONAL = "optional"


@dataclass
class DependencySpec:
    name: str
    constraint: str
    severity: DependencySeverity
    import_name: str = ""
    installed: Optional[str] = None
    ok: bool = False


@dataclass
class EnvironmentFingerprint:
    python_version: str = ""
    os_name: str = ""
    cpu_count: int = 1
    deps: Dict[str, str] = field(default_factory=dict)
    pip_freeze: List[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps({
            "python_version": self.python_version,
            "os_name": self.os_name,
            "cpu_count": self.cpu_count,
            "deps": self.deps,
        }, indent=2, ensure_ascii=False)

    def save(self, path: str = None):
        if path is None:
            path = str(LOGS_OUTPUT_DIR / "env_fingerprint.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Path(path).write_text(self.to_json(), encoding="utf-8")
