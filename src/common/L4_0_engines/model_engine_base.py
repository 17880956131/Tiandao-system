# -*- coding: utf-8 -*-
"""通用模型引擎基类 — P499.10

从 whole_brain/ 耦合代码中提炼出的引擎接口。
全脑模型、本地GGUF、API后端都实现这个接口。
"""
from __future__ import annotations
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

logger = logging.getLogger("model_engine")


class ModelEngineBase(ABC):
    """通用模型引擎基类"""

    @abstractmethod
    def load(self, config: Dict[str, Any]) -> bool:
        """加载权重，返回是否成功"""

    @abstractmethod
    def unload(self) -> None:
        """卸载权重，释放显存"""

    @abstractmethod
    def think(self, text: str, context: Optional[Dict] = None) -> str:
        """推理：输入文本，返回回复"""

    def get_state(self) -> Dict[str, Any]:
        """引擎状态"""
        return {
            "loaded": False,
            "backend": self.__class__.__name__,
        }

    def health_check(self) -> bool:
        return True
