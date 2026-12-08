# -*- coding: utf-8 -*-

from enum import Enum


class PerceptionMode(Enum):
    CAMERA_ONLY = "camera_only"
    SCREEN_ONLY = "screen_only"
    MULTI_SENSOR = "multi_sensor"
    FULL_PIPELINE = "full_pipeline"
