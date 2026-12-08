# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Any  # p1-cleanup auto

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Any

import numpy as np


class SensorType(Enum):
    CAMERA_RGB = "camera/rgb"
    CAMERA_DEPTH = "camera/depth"
    AUDIO_RAW = "audio/raw"
    AUDIO_MFCC = "audio/mfcc"
    SPEAKER_FEEDBACK = "speaker/feedback"
    IMU_ACCEL = "imu/accel"
    IMU_GYRO = "imu/gyro"
    SCREEN_CAPTURE = "screen/capture"
    TOUCH_PRESSURE = "touch/pressure"
    TOUCH_COORD = "touch/coord"
    OCR_RESULT = "ocr/result"
    TEXT_INPUT = "text/input"
    CUSTOM = "custom"
    ACCELEROMETER = 'ACCELEROMETER'
    AMBIENT_LIGHT = 'AMBIENT_LIGHT'
    BATTERY_GAUGE = 'BATTERY_GAUGE'
    CAMERA = 'CAMERA'
    GYROSCOPE = 'GYROSCOPE'
    MICROPHONE = 'MICROPHONE'
    PROXIMITY = 'PROXIMITY'
    THERMOMETER = 'THERMOMETER'
    TOUCHSCREEN = 'TOUCHSCREEN'


class TokenPriority(Enum):
    CRITICAL = 3
    HIGH = 2
    NORMAL = 1
    LOW = 0


@dataclass
class SensorFrame:
    sensor_type: SensorType
    data: Any
    timestamp: float = 0.0
    source: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    preprocessing_done: bool = False
    sequence_id: int = 0
    _sequence_counter: int = field(default=0, repr=False)
    audio_level: 'Any' = None
    audio_sampled: 'Any' = None
    battery_pct: 'Any' = None
    camera_available: 'Any' = None
    camera_frame: 'Any' = None
    cpu_pct: 'Any' = None
    disk_free_gb: 'Any' = None
    encoded: 'Any' = None
    fan_speed_rpm: 'Any' = None
    haptic_active: 'Any' = None
    keyboard_last_key: 'Any' = None
    memory_pct: 'Any' = None
    mouse_click: 'Any' = None
    mouse_x: 'Any' = None
    mouse_y: 'Any' = None

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()


@dataclass
class HardwareToken:
    token_id: str
    hardware_id: str
    module_id: str
    priority: TokenPriority
    granted_at: float = 0.0
    expires_at: float = 0.0
    preemptible: bool = True

    def __post_init__(self):
        if self.granted_at == 0.0:
            self.granted_at = time.time()

    @property
    def expired(self) -> bool:
        return self.expires_at > 0 and time.time() > self.expires_at

    @property
    def age_s(self) -> float:
        return time.time() - self.granted_at


@dataclass
class PictographicEncodingResult:
    text: str
    embedding: np.ndarray
    glyph_features: Dict[str, Any]
    radical_features: Dict[str, Any]
    phonetic_features: Dict[str, Any]
    confidence: float
