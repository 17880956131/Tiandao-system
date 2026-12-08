# -*- coding: utf-8 -*-
"""认知注意力抽象基类 — 频率/稀疏/社交注意力的统一入口"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from common.L3_0_base import BaseModule


import logging
_logger = logging.getLogger(__name__)
class BaseCognitiveAttention(BaseModule, ABC):
    """认知注意力统一抽象基类
    
    所有 engines/cognitive/cognitive_attention/ 下的注意力模块应继承此类。
    """
    
    @abstractmethod
    def attend(self, query: Any, context: Any, mask: Any = None) -> Any:
        ...
    
    def get_attention_weights(self) -> Optional[Any]:
        return None
    
    def reset_weights(self):
        """重置注意力权重 — 遍历可训练子模块并重新初始化参数"""
        reset_count = 0
        try:
            import torch.nn as nn
            if hasattr(self, 'modules'):
                for module in self.modules():
                    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.MultiheadAttention)):
                        module.reset_parameters()
                        reset_count += 1
            elif hasattr(self, 'parameters'):
                for p in self.parameters():
                    if hasattr(p, 'reset_parameters'):
                        p.reset_parameters()
                        reset_count += 1
        except Exception as e:
            _logger.debug("reset_weights 操作失败: %s", e)
        if hasattr(self, 'logger'):
            self.logger.debug("已重置 %d 个注意力子模块参数", reset_count)
