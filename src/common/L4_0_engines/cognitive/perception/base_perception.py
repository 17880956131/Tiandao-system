# -*- coding: utf-8 -*-
"""感知层抽象基类 — 视觉/听觉/传感器感知器的统一入口"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from common.L3_0_base import BaseModule


class L4CognitivePerceptionBase(BaseModule, ABC):
    """感知器统一抽象基类
    
    所有 engines/cognitive/perception/ 下的感知器应继承此类。
    """
    
    MODALITY: str = "unknown"
    
    @abstractmethod
    def perceive(self, stimulus: Any) -> Any:
        ...
    
    def calibrate(self) -> bool:
        return True
    
    def get_modality(self) -> str:
        return self.MODALITY
