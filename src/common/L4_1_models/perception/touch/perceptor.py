# -*- coding: utf-8 -*-
"""触觉感知器模块 - Touch Perceptor"""

from typing import Dict, Any


from common.L3_0_base import BaseModule
class TouchPerceptor(BaseModule):
    """触觉感知器"""

    def __init__(self):
        self.threshold = 0.5
        self.sensitivity = 1.0
        self.last_value = 0.0

    def perceive(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return data
