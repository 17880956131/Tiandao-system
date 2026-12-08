# -*- coding: utf-8 -*-
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np


@dataclass
class InferenceResult:
    # [Phase 6.5 P3 P4 T4] 全部参数带默认值，保持旧调用方兼容
    # （bridge.infer / laptop.py 用 text/confidence/metadata 关键字调用）
    request_id: str = ""
    output: Any = None
    confidence: float = 0.0
    latency_ms: float = 0.0
    model_name: str = ""
    arch_type: str = ""
    layer_count: int = 0
    cognitive_snapshot: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    hidden_state: 'Any' = None
    text: 'Any' = None
    conclusion: 'Any' = None
    inference_type: 'Any' = None
    question: 'Any' = None
    steps: 'Any' = None
    supporting_facts: 'Any' = None
    traceable: 'Any' = None
    logits: 'Any' = None
    memory_used_mb: 'Any' = None
    tokens: 'Any' = None
    tokens_per_sec: 'Any' = None
    mode: 'Any' = None
    motion_vector: 'Any' = None
    prediction: 'Any' = None
    processing_time: 'Any' = None

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "request_id": self.request_id,
            "output_shape": str(getattr(self.output, "shape", "scalar")),
            "output_norm": round(float(np.linalg.norm(
                np.asarray(self.output).ravel())), 4),
            "confidence": round(self.confidence, 4),
            "latency_ms": round(self.latency_ms, 2),
            "model_name": self.model_name,
            "arch_type": self.arch_type,
            "layer_count": self.layer_count,
            **self.cognitive_snapshot,
        }
        result.update(self.metadata)
        return result
