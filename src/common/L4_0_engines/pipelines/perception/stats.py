# -*- coding: utf-8 -*-
"""
realtime_perception_pipeline - PerceptionStats
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

#!/usr/bin/env python
# -*- coding: utf-8 -*-


class PerceptionStats(BaseModule):
    """感知统计"""
    frames_processed: int = 0
    total_frames: int = 0
    camera_frames: int = 0
    screen_frames: int = 0
    model_injections: int = 0
    last_injection_time: float = 0.0
    camera_fps: float = 0.0
    screen_fps: float = 0.0
    avg_latency_ms: float = 0.0
    last_latency_ms: float = 0.0
    avg_latent_norm: float = 0.0
    fps: float = 0.0
    coherence_level: float = 0.0
    entropy_level: float = 0.0
    motion_intensity: float = 0.0
    concepts_detected: int = 0
    ocr_hits: int = 0
    start_time: float = 0.0


