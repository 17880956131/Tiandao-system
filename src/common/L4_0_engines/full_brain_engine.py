# -*- coding: utf-8 -*-
"""全脑模型引擎适配器 — P499.10

把天道全脑模型（BrainSoul / CognitiveLoop）包装成统一引擎接口。
全脑模型负责：感知→认知→决策→输出，不依赖外部 LLM 权重。
"""
from __future__ import annotations
import logging
from typing import Any, Dict, Optional

from common.L4_0_engines.model_engine_base import ModelEngineBase

logger = logging.getLogger("full_brain_engine")


class FullBrainEngine(ModelEngineBase):
    """天道全脑模型引擎"""

    def __init__(self):
        self._brainsoul = None
        self._loaded = False

    def load(self, config: Dict[str, Any]) -> bool:
        try:
            from whole_brain.interfaces.brain_soul import BrainSoul
            self._brainsoul = BrainSoul()
            self._loaded = True
            logger.info("全脑模型引擎加载成功 (BrainSoul)")
            return True
        except Exception as e:
            logger.warning("全脑模型引擎加载失败: %s", e)
            return False

    def unload(self) -> None:
        self._brainsoul = None
        self._loaded = False

    def think(self, text: str, context: Optional[Dict] = None) -> str:
        if not self._loaded or self._brainsoul is None:
            return ""
        try:
            result = self._brainsoul.think(text)
            # BrainSoul.think() 返回 dict，提取 text_output
            if isinstance(result, dict):
                return result.get("text_output", result.get("response", ""))
            return str(result)
        except Exception as e:
            logger.warning("全脑模型推理失败: %s", e)
            return ""

    def get_state(self) -> Dict[str, Any]:
        return {
            "loaded": self._loaded,
            "backend": "full_brain",
            "brainsoul": type(self._brainsoul).__name__ if self._brainsoul else None,
        }
