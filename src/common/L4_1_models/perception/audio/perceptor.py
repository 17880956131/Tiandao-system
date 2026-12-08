# -*- coding: utf-8 -*-
"""音频感知器模块 - Audio Perceptor"""

from common.L1_0_definitions.types.perception.audio_types import AudioFormat
from common.L3_0_base import BaseModule


class AudioPerceptor(BaseModule):
    """音频感知器"""

    def __init__(self):
        self.sample_rate = 16000
        self.n_bands = 8
        self.last_spectrum = None

    def perceive(self, data):
        return data
