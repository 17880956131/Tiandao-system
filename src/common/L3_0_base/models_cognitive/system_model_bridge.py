# -*- coding: utf-8 -*-
"""
SystemModelBridge — 系统层模型桥接（P142）

破解"系统层匹配LLM、全脑模型未完成无法对接"的鸡生蛋困境。
系统层通过此桥接获取认知模型实例，不直接依赖BrainSoul或LLM。

用法：
    # 系统层初始化时
    from common.L3_0_base.models_cognitive.system_model_bridge import SystemModelBridge
    bridge = SystemModelBridge.get_instance()
    bridge.initialize(preferred_model="brain")  # 或 "llm"

    # 系统层每tick调用
    result = bridge.think(perception)

    # 运行时热切换
    bridge.switch_model("llm")
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from common.L3_0_base.models_cognitive.cognitive_model_interface import (
    CognitiveModelInterface,
    CognitiveModelRegistry,
)
from common.L3_0_base.base.singleton.singleton import BaseSingleton

_logger = logging.getLogger(__name__)


class SystemModelBridge(BaseSingleton):
    """系统层模型桥接 — 模型无关的系统层入口

    职责：
    - 初始化时注册所有可用的认知模型适配器
    - 系统层通过此桥接调用模型，不直接依赖具体实现
    - 支持运行时热切换（全脑模型 ↔ LLM）
    - 提供降级策略：首选模型不可用时自动切换到备选
    """

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        self._config = config or {}
        self._current_model: Optional[CognitiveModelInterface] = None
        self._current_name: Optional[str] = None
        self._initialized = False
        self._fallback_chain = self._config.get("fallback_chain", ["brain", "llm"])

    def initialize(self, preferred_model: str = "brain",
                   config: Optional[Dict[str, Any]] = None) -> bool:
        """初始化桥接，注册适配器并加载首选模型

        Args:
            preferred_model: 首选模型名称 ("brain" / "llm")
            config: 覆盖配置

        Returns:
            True=至少有一个模型可用, False=全部不可用
        """
        if config:
            self._config.update(config)

        # 注册所有适配器（懒加载，不立即初始化）
        self._register_adapters()

        # 按降级链尝试加载模型
        for model_name in [preferred_model] + [
            m for m in self._fallback_chain if m != preferred_model
        ]:
            if self._try_load_model(model_name):
                self._current_name = model_name
                self._initialized = True
                _logger.info("SystemModelBridge 初始化完成: 当前模型=%s", model_name)
                return True

        _logger.error("SystemModelBridge 初始化失败: 所有模型均不可用")
        self._initialized = False
        return False

    def _register_adapters(self) -> None:
        """注册所有可用的认知模型适配器（懒加载）"""
        # 注册全脑模型适配器
        if "brain" not in CognitiveModelRegistry._models:
            try:
                from common.L3_0_base.models_cognitive.brain_soul_adapter import (
                    BrainSoulAdapter,
                )
                CognitiveModelRegistry.register("brain", BrainSoulAdapter())
                _logger.debug("已注册 BrainSoulAdapter")
            except Exception as e:
                _logger.warning("BrainSoulAdapter 注册失败: %s", e)

        # 注册LLM适配器
        if "llm" not in CognitiveModelRegistry._models:
            try:
                from common.L3_0_base.models_cognitive.llm_adapter import LLMAdapter
                CognitiveModelRegistry.register("llm", LLMAdapter())
                _logger.debug("已注册 LLMAdapter")
            except Exception as e:
                _logger.warning("LLMAdapter 注册失败: %s", e)

    def _try_load_model(self, model_name: str) -> bool:
        """尝试加载指定模型"""
        model = CognitiveModelRegistry.get(model_name)
        if model is None:
            return False
        try:
            ok = model.initialize(self._config.get(model_name, {}))
            if ok and model.is_ready():
                self._current_model = model
                return True
        except Exception as e:
            _logger.warning("模型 %s 初始化失败: %s", model_name, e)
        return False

    def think(self, perception: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """一次认知推理（系统层每tick调用）

        如果当前模型失败，自动尝试降级到备选模型。
        """
        if not self._initialized or self._current_model is None:
            return {"error": "bridge not initialized", "text": ""}

        try:
            result = self._current_model.think(perception)
            if result and not result.get("error"):
                return result
            # 当前模型返回错误，尝试降级
            _logger.warning("模型 %s 返回错误，尝试降级", self._current_name)
            return self._fallback_think(perception)
        except Exception as e:
            _logger.error("模型 %s 推理异常: %s", self._current_name, e)
            return self._fallback_think(perception)

    def _fallback_think(self, perception: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """降级到备选模型"""
        for model_name in self._fallback_chain:
            if model_name == self._current_name:
                continue
            model = CognitiveModelRegistry.get(model_name)
            if model and model.is_ready():
                try:
                    result = model.think(perception)
                    if result and not result.get("error"):
                        _logger.info("降级到模型 %s 成功", model_name)
                        return result
                except Exception as e:
                    _logger.warning("降级模型 %s 也失败: %s", model_name, e)
        return {"error": "all models failed", "text": ""}

    def learn(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """一次学习更新"""
        if not self._initialized or self._current_model is None:
            return {"error": "bridge not initialized", "updated": False}
        try:
            return self._current_model.learn(data)
        except Exception as e:
            _logger.error("模型 %s 学习异常: %s", self._current_name, e)
            return {"error": str(e), "updated": False}

    def switch_model(self, model_name: str) -> bool:
        """运行时热切换模型

        Args:
            model_name: 目标模型名称 ("brain" / "llm")

        Returns:
            True=切换成功, False=切换失败
        """
        model = CognitiveModelRegistry.get(model_name)
        if model is None:
            _logger.error("模型 %s 未注册", model_name)
            return False
        if not model.is_ready():
            if not self._try_load_model(model_name):
                _logger.error("模型 %s 无法就绪", model_name)
                return False
        self._current_model = model
        self._current_name = model_name
        _logger.info("模型热切换: → %s", model_name)
        return True

    def get_current_model_name(self) -> Optional[str]:
        return self._current_name

    def get_current_model(self) -> Optional[CognitiveModelInterface]:
        return self._current_model

    def get_available_models(self) -> Dict[str, Dict[str, Any]]:
        """获取所有已注册模型及其能力"""
        return CognitiveModelRegistry.list_models()

    def is_ready(self) -> bool:
        return self._initialized and self._current_model is not None and \
            self._current_model.is_ready()

    def shutdown(self) -> None:
        """关闭桥接，释放所有模型"""
        for name, model in CognitiveModelRegistry._models.items():
            try:
                model.shutdown()
            except Exception as e:
                _logger.debug("shutdown 操作失败: %s", e)
        self._current_model = None
        self._current_name = None
        self._initialized = False
        _logger.info("SystemModelBridge 已关闭")
