from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class ManagedDevice:
    device_id: str
    device_type: str
    driver: str
    status: str = "pending"
    capability_level: str = "full"
    capabilities: List[str] = field(default_factory=list)
    params: Dict[str, Any] = field(default_factory=dict)
    instance: Any = None
    error: str = ""
    last_check: float = 0.0


@dataclass
class PipelineBinding:
    pipeline_id: str
    required_types: List[str]
    preferred_devices: List[str]
    fallback_devices: List[str]
    assigned_devices: Dict[str, ManagedDevice] = field(default_factory=dict)
