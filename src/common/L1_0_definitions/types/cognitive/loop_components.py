from typing import Any  # p1-cleanup auto
# -*- coding: utf-8 -*-
"""双向验证闭环类型定义 — 从 L4 下沉到 L1"""

import time
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum


class LoopState(str, Enum):
    """闭环状态"""
    IDLE = "idle"
    INPUT_RECEIVED = "input_received"
    INPUT_VERIFIED = "input_verified"
    COGNITIVE_PROCESSING = "cognitive_processing"
    DECISION_GENERATED = "decision_generated"
    OUTPUT_VERIFIED = "output_verified"
    OUTPUT_CHECKED = "output_checked"
    COMPLETED = "completed"
    ERROR = "error"
    attention = 'attention'
    drift = 'drift'
    energy = 'energy'
    entropy = 'entropy'
    stability = 'stability'
    PAUSED = 'PAUSED'
    RUNNING = 'RUNNING'
    STOPPED = 'STOPPED'


class InputMode(str, Enum):
    """输入模式"""
    VISUAL = "visual"
    AUDIO = "audio"
    TEXT = "text"
    SENSOR = "sensor"
    MULTIMODAL = "multimodal"


class OutputMode(str, Enum):
    """输出模式"""
    ACTION = "action"
    SPEECH = "speech"
    TEXT = "text"
    CONTROL = "control"
    MULTIMODAL = "multimodal"


@dataclass
class MultimodalInput:
    """多模态输入数据"""
    visual_data: Optional[Dict[str, Any]] = None
    audio_data: Optional[Dict[str, Any]] = None
    text_data: Optional[str] = None
    sensor_data: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=lambda: time.time())
    raw_audio: 'Any' = None
    raw_frame: 'Any' = None
    text: 'Any' = None


from common.L1_0_definitions.types.multimodal.transformer_types import MultimodalOutput


@dataclass
class LoopMetrics:
    """闭环指标"""
    input_verification_time: float = 0.0
    cognitive_processing_time: float = 0.0
    decision_generation_time: float = 0.0
    output_verification_time: float = 0.0
    output_check_time: float = 0.0
    total_time: float = 0.0
    input_consistency_score: float = 0.0
    output_consistency_score: float = 0.0
    hallucination_detected: bool = False
    convergence_rate: 'Any' = None
    elapsed_sec: 'Any' = None
    epoch: 'Any' = None
    feedback_score: 'Any' = None
    inference_throughput: 'Any' = None
    train_accuracy: 'Any' = None
    train_loss: 'Any' = None
    weights_updated: 'Any' = None


# 域前缀别名 — 消除与 decision/loop_types / multimodal/transformer_types 的命名歧义
CognitiveLoopState = LoopState
LoopMultimodalInput = MultimodalInput
LoopMultimodalOutput = MultimodalOutput
