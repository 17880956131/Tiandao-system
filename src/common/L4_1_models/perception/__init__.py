# -*- coding: utf-8 -*-
"""
感知模型模块
"""

from .audio.perceptor import AudioPerceptor, AudioFormat
from .imu.perceptor import IMUPerceptor
from .touch.perceptor import TouchPerceptor


def get_perception_manager():
    from .audio.perceptor import AudioPerceptor as _AP
    from .imu.perceptor import IMUPerceptor as _IP
    from .touch.perceptor import TouchPerceptor as _TP
    return {
        "audio": _AP(),
        "imu": _IP(),
        "touch": _TP(),
    }


__all__ = [
    "AudioPerceptor", "AudioFormat",
    "IMUPerceptor", "TouchPerceptor",
    "get_perception_manager",
]
