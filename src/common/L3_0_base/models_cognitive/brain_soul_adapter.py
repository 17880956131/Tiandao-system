# -*- coding: utf-8 -*-
"""
BrainSoulAdapter — 全脑模型适配器（包装BrainSoul实现CognitiveModelInterface）

P142: 系统层只依赖CognitiveModelInterface，不直接依赖BrainSoul。
此适配器将BrainSoul的awaken/think/learn接口转换为标准认知模型接口。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from common.L3_0_base.models_cognitive.cognitive_model_interface import (
    CognitiveModelInterface,
)

_logger = logging.getLogger(__name__)


class BrainSoulAdapter(CognitiveModelInterface):
    """全脑模型适配器 — 包装WB-CCM（BrainSoul）

    职责：
    - 将BrainSoul的awaken/think/learn接口转换为标准CognitiveModelInterface
    - 标准化输入输出格式（感知帧字典 → BrainSoul格式 → 标准动作字典）
    - 提供能力声明，供系统层调度决策
    """

    def __init__(self):
        self._brain_soul = None
        self._ready = False
        self._config = {}

    # ── 生命周期 ──

    def initialize(self, config: Optional[Dict[str, Any]] = None) -> bool:
        """初始化全脑模型（唤醒BrainSoul）"""
        try:
            from whole_brain.interfaces.brain_soul import BrainSoul
            self._config = config or {}
            # BrainSoul使用__new__实现单例，直接调用构造函数获取实例
            self._brain_soul = BrainSoul()
            mode = self._config.get("mode", "rest_default")
            ok = self._brain_soul.awaken(mode=mode, config=self._config)
            self._ready = bool(ok)
            _logger.info("BrainSoulAdapter 初始化完成: ready=%s, mode=%s",
                         self._ready, mode)
            return self._ready
        except Exception as e:
            _logger.error("BrainSoulAdapter 初始化失败: %s", e, exc_info=True)
            self._ready = False
            return False

    def is_ready(self) -> bool:
        return self._ready and self._brain_soul is not None and getattr(
            self._brain_soul, "_awake", False)

    # ── 核心推理 ──

    def think(self, perception: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """一次全脑认知推理

        输入标准化：感知帧字典直接传递给BrainSoul.think()
        输出标准化：从BrainSoul结果中提取text/speech/confidence等字段
        """
        if not self.is_ready():
            return {"error": "model not ready", "text": ""}

        try:
            percept = perception or {}
            result = self._brain_soul.think(percept) or {}

            # 标准化输出
            text = result.get("text") or result.get("response") or result.get(
                "output") or ""
            speech = result.get("speech") or text
            confidence = result.get("confidence") or result.get("eci") or 0.5

            return {
                "text": str(text),
                "speech": str(speech) if speech else "",
                "action": result.get("action", {}),
                "confidence": float(confidence),
                "attention": result.get("attention", {}),
                "state": {
                    "self_model": result.get("self_model", {}),
                    "consciousness": result.get("consciousness", {}),
                    "emotion": result.get("emotion", {}),
                },
                "raw": result,  # 保留原始结果供调试
            }
        except Exception as e:
            _logger.error("BrainSoulAdapter.think 失败: %s", e, exc_info=True)
            return {"error": str(e), "text": ""}

    # ── 学习/训练 ──

    def learn(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """一次学习更新（BrainSoul切换到训练态）"""
        if not self.is_ready():
            return {"error": "model not ready", "updated": False}

        try:
            result = self._brain_soul.learn(data)
            if result is None:
                return {"updated": False, "error": "learn returned None"}
            return {
                "loss": float(result.get("loss", 0.0)),
                "updated": True,
                "details": result,
            }
        except Exception as e:
            _logger.error("BrainSoulAdapter.learn 失败: %s", e, exc_info=True)
            return {"error": str(e), "updated": False}

    # ── 状态管理 ──

    def get_state(self) -> Dict[str, Any]:
        """获取全脑模型当前状态快照"""
        if not self._brain_soul:
            return {}
        try:
            return {
                "awake": getattr(self._brain_soul, "_awake", False),
                "self_model": getattr(self._brain_soul, "_self_model", {}),
                "mode": (self._brain_soul._assembler.current_mode()
                         if getattr(self._brain_soul, "_assembler", None) else "unknown"),
            }
        except Exception:
            return {"awake": False}

    def set_state(self, state: Dict[str, Any]) -> bool:
        """恢复模型状态（当前仅恢复self_model）"""
        if not self._brain_soul:
            return False
        try:
            if "self_model" in state:
                self._brain_soul._self_model.update(state["self_model"])
            return True
        except Exception as e:
            _logger.error("BrainSoulAdapter.set_state 失败: %s", e)
            return False

    def shutdown(self) -> None:
        """关闭模型（释放资源）"""
        self._ready = False
        # BrainSoul是单例，不强制销毁，仅标记未就绪
        _logger.info("BrainSoulAdapter 已关闭")

    # ── 元信息 ──

    def get_capabilities(self) -> Dict[str, Any]:
        """全脑模型能力声明"""
        return {
            "model_type": "whole_brain",
            "model_name": "WB-CCM (全脑认知意识模型)",
            "supports_vision": True,
            "supports_audio": True,
            "supports_touch": True,
            "supports_online_learning": True,
            "max_context_length": 16384,
            "estimated_latency_ms": 1500.0,
            "brain_regions": 22,
            "has_consciousness": True,
            "has_world_model": True,
        }
