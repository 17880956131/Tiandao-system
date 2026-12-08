# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class ModuleStatus(str, Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    ACTIVE = "active"
    DISABLED = "disabled"
    ERROR = "error"


class Profile(str, Enum):
    MINIMAL = "minimal"
    STANDARD = "standard"
    FULL = "full"
    EMBODIED = "embodied"
    HEADLESS = "headless"


@dataclass
class ModuleEntry:
    id: str
    module_id: str
    python_path: str
    description: str = ""
    layer: str = "core"
    dependencies: List[str] = field(default_factory=list)
    inject_after: Dict[str, str] = field(default_factory=dict)
    exports: List[str] = field(default_factory=list)
    enabled: bool = True
    profiles: List[str] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)

    # runtime
    status: ModuleStatus = ModuleStatus.UNLOADED
    instance: Any = None
    load_error: Optional[str] = None
    load_time_ms: float = 0.0
    auto_discovered: bool = False


from common.L2_0_tools.loader._types import LoadReport
