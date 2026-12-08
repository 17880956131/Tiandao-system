# -*- coding: utf-8 -*-
"""意识层抽象基类 — 意识状态管理与连续性跟踪"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
from common.L3_0_base import BaseModule


class BaseConsciousness(BaseModule, ABC):
    """意识流统一抽象基类
    
    所有 engines/cognitive/consciousness/ 下的意识模块应继承此类。
    """
    
    @abstractmethod
    def tick(self, perception: Any) -> Any:
        ...
    
    def get_state_vector(self) -> List[float]:
        return []
    
    def reset(self):
        """重置意识状态 — 清空内部状态缓存与历史记录"""
        if hasattr(self, '_state_history'):
            self._state_history = []
        if hasattr(self, '_current_state'):
            self._current_state = None
        if hasattr(self, '_attention_trace'):
            self._attention_trace = []
        if hasattr(self, 'logger'):
            self.logger.debug("意识状态已重置")
