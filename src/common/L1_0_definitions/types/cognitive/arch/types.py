"""认知架构类型定义 — L1 定义层版本"""
from __future__ import annotations
from typing import Any

from typing import Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum


class CognitiveProcessingPhase(Enum):
    IDLE = "idle"
    INITIALIZING = "initializing"
    READY = "ready"
    PROCESSING = "processing"
    LEARNING = "learning"
    ERROR = "error"


class ProcessingMode(Enum):
    VISUAL_ONLY = "visual_only"
    LANGUAGE_ONLY = "language_only"
    PHYSICS_ONLY = "physics_only"
    MULTIMODAL = "multimodal"
    INTEGRATED = "integrated"
    FLOW1 = 'FLOW1'
    FLOW2 = 'FLOW2'
    HYBRID = 'HYBRID'
    SPATIO_TEMPORAL = 'SPATIO_TEMPORAL'
    ADAPTIVE = 'ADAPTIVE'
    BATCH = 'BATCH'
    REALTIME = 'REALTIME'


ArchProcessingMode = ProcessingMode  # 向后兼容别名


@dataclass
class ProcessingResult:
    success: bool
    mode: ProcessingMode
    visual_output: Optional[Dict[str, Any]] = None
    language_output: Optional[Dict[str, Any]] = None
    physics_output: Optional[Dict[str, Any]] = None
    prediction_output: Optional[Dict[str, Any]] = None
    decision_output: Optional[Dict[str, Any]] = None
    confidence: float = 0.0
    processing_time: float = 0.0
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = None
    features: 'Any' = None
    flow: 'Any' = None
    knowledge: 'Any' = None
    processing_time_ms: 'Any' = None
    state: 'Any' = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


@dataclass
class SystemStatus:
    state: CognitiveProcessingPhase
    mode: ProcessingMode
    uptime: float
    processed_count: int
    error_count: int
    last_processing_time: float
    memory_usage: float
    module_status: Dict[str, bool]
    component_count: 'Any' = None
    error_message: 'Any' = None
    start_time: 'Any' = None
    uptime_seconds: 'Any' = None
    ANALYZING: 'Any' = None
    ERROR: 'Any' = None
    IDLE: 'Any' = None
    IMPLEMENTING: 'Any' = None
    PLANNING: 'Any' = None
    TESTING: 'Any' = None


__all__ = [
    "CognitiveProcessingPhase",
    "ProcessingMode",
    "ArchProcessingMode",
    "ProcessingResult",
    "SystemStatus",
]
