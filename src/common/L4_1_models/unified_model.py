# -*- coding: utf-8 -*-
"""
统一整体模型接口
提供一个整体的模型架构,让前端只看到一个模型
包含所有核心组件:
- 世界模型、认知核心、记忆系统、知识图谱、视觉系统
- 脑洞引擎 (BrainstormEngine)
- 胼胝体系统 (CognitiveMatrixBridge) - 连接各模块
"""
from common.L3_0_base import BaseModule

import logging
from typing import Dict, Any
from .base import (
    IModel, ModelManager, register_models, get_registered_model_types
)



class UnifiedWholeBrainModel(IModel, BaseModule):
    """统一的Tiandao整体模型"""

    def __init__(self):
        BaseModule.__init__(self, name="unified_tiandao_model", config=None)
        IModel.__init__(self)
        self._model_manager = ModelManager()
        self._sub_models = {}
        self._corpus_callosum = None

    def initialize(self, config: Dict[str, Any] = None) -> bool:
        """初始化统一模型"""
        try:
            self.logger.info("初始化统一Tiandao模型")
            register_models()
            self.logger.info("模型组件注册完成")

            core_models = [
                {"type": "world_model", "name": "world_model", "config": config},
                {"type": "knowledge_graph", "name": "knowledge_graph", "config": config}
            ]

            loaded_count = 0
            for model_info in core_models:
                try:
                    model = self._model_manager.create_model(
                        model_info["type"],
                        model_info.get("config", {})
                    )
                    if model:
                        self._sub_models[model_info["name"]] = model
                        self.logger.info("核心模型加载成功: %s", model_info['name'])
                        loaded_count += 1
                    else:
                        self.logger.warning("核心模型加载失败(降级): %s", model_info['name'])
                except Exception as e:
                    self.logger.warning("加载模型失败: %s - %s", model_info['name'], e)

            self._init_corpus_callosum()
            self._init_brainstorm_engine()

            if loaded_count > 0:
                self._is_initialized = True
                self.logger.info("统一Tiandao模型初始化完成 (%d/%d 子模型加载成功)",
                               loaded_count, len(core_models))
                return True
            else:
                self.logger.error("所有核心模型加载失败")
                return False

        except Exception as e:
            self.logger.error("统一Tiandao模型初始化失败: %s", e)
            return False

    def _init_corpus_callosum(self):
        """初始化胼胝体系统"""
        try:
            from common.L4_0_engines.cognitive.imagination.engine import CognitiveMatrixBridge
            self._corpus_callosum = CognitiveMatrixBridge()
            self.logger.info("胼胝体系统就绪")
        except Exception as e:
            self.logger.warning("胼胝体系统初始化失败: %s", e)
            self._corpus_callosum = None

    def _init_brainstorm_engine(self):
        """初始化脑洞引擎"""
        try:
            from common.L4_0_engines.cognitive.imagination.engine import get_brainstorm_engine
            brainstorm_engine = get_brainstorm_engine()
            self._sub_models["brainstorm_engine"] = brainstorm_engine
            self.logger.info("脑洞引擎就绪")
        except Exception as e:
            self.logger.warning("脑洞引擎初始化失败: %s", e)

    def get_corpus_callosum(self):
        """获取胼胝体系统"""
        return self._corpus_callosum

    def process(self, input_data: Any) -> Any:
        """处理输入数据"""
        if not self._is_initialized:
            self.logger.error("模型未初始化")
            return None

        try:
            self.logger.info("开始处理输入数据")
            world_model = self._sub_models.get("world_model")
            self._sub_models.get("knowledge_graph")
            brainstorm_engine = self._sub_models.get("brainstorm_engine")

            cognitive_result = {"state": input_data, "action": None}
            world_result = None
            brainstorm_result = None

            if world_model:
                try:
                    world_result = world_model.predict(input_data, None)
                except Exception as e:
                    self.logger.warning("世界模型预测失败: %s", e)

            if brainstorm_engine and isinstance(input_data, dict):
                try:
                    curiosity = input_data.get("curiosity")
                    if curiosity:
                        brainstorm_result = brainstorm_engine.run(curiosity_signal=curiosity)
                        self.logger.info("脑洞生成完成: %s 个想法",
                                       brainstorm_result.get("total", 0))
                except Exception as e:
                    self.logger.warning("脑洞生成失败: %s", e)

            if self._corpus_callosum:
                try:
                    self._corpus_callosum.broadcast_to_modules()
                except Exception as e:
                    self.logger.warning("广播分发失败: %s", e)

            result = {
                "status": "success",
                "cognitive_result": cognitive_result,
                "world_prediction": world_result,
                "brainstorm_result": brainstorm_result,
                "loaded_modules": list(self._sub_models.keys()),
                "corpus_callosum_active": self._corpus_callosum is not None
            }

            self.logger.info("数据处理完成")
            return result

        except Exception as e:
            self.logger.error("数据处理失败: %s", e)
            return {"status": "error", "error": str(e)}

    def brainstorm(self, curiosity_signal: dict = None, num: int = 5) -> dict:
        """使用脑洞引擎生成创意想法"""
        if not self._is_initialized:
            self.logger.error("模型未初始化")
            return None

        brainstorm_engine = self._sub_models.get("brainstorm_engine")
        if not brainstorm_engine:
            self.logger.error("脑洞引擎未加载")
            return None

        try:
            result = brainstorm_engine.run(curiosity_signal=curiosity_signal, num=num)
            return result
        except Exception as e:
            self.logger.error("脑洞生成失败: %s", e)
            return None

    def get_status(self) -> Dict[str, Any]:
        """获取模型状态"""
        status = {
            "model_type": "unified_tiandao_model",
            "initialized": self._is_initialized,
            "sub_models": {},
            "total_models": len(self._sub_models),
            "registered_models": len(get_registered_model_types()),
            "loaded_modules": list(self._sub_models.keys()),
            "corpus_callosum": {
                "active": self._corpus_callosum is not None,
                "cognitive_mode": self._corpus_callosum.get_cognitive_mode() if self._corpus_callosum else None
            }
        }

        for name, model in self._sub_models.items():
            try:
                if hasattr(model, 'get_status'):
                    status["sub_models"][name] = model.get_status()
                else:
                    status["sub_models"][name] = {"status": "active"}
            except Exception as e:
                status["sub_models"][name] = {"status": "error", "error": str(e)}

        return status

    def shutdown(self) -> bool:
        """关闭模型"""
        try:
            self.logger.info("关闭统一Tiandao模型")
            success = self._model_manager.shutdown_all()
            self._sub_models.clear()
            self._is_initialized = False
            self._corpus_callosum = None
            self.logger.info("统一Tiandao模型关闭完成")
            return success
        except Exception as e:
            self.logger.error("关闭模型失败: %s", e)
            return False

    def get_model_info(self) -> Dict[str, Any]:
        """获取模型详细信息"""
        return {
            "name": "Unified Tiandao Model",
            "description": "统一的Tiandao认知意识矩阵系统",
            "version": "1.0.0",
            "components": list(self._sub_models.keys()),
            "status": "initialized" if self._is_initialized else "not_initialized",
            "registered_models": get_registered_model_types(),
            "corpus_callosum": {
                "enabled": self._corpus_callosum is not None,
                "description": "胼胝体系统 - 连接各模块的桥梁"
            },
            "brainstorm_engine": {
                "enabled": "brainstorm_engine" in self._sub_models,
                "description": "脑洞引擎 - 创意生成与验证"
            }
        }


_unified_model = None


def get_unified_model() -> UnifiedWholeBrainModel:
    """获取全局统一模型实例"""
    global _unified_model
    if _unified_model is None:
        _unified_model = UnifiedWholeBrainModel()
    return _unified_model


def initialize_unified_model(config: Dict[str, Any] = None) -> bool:
    """初始化统一模型"""
    model = get_unified_model()
    return model.initialize(config)


def process_with_unified_model(input_data: Any) -> Any:
    """使用统一模型处理数据"""
    model = get_unified_model()
    return model.process(input_data)


def get_unified_model_status() -> Dict[str, Any]:
    """获取统一模型状态"""
    model = get_unified_model()
    return model.get_status()


def shutdown_unified_model() -> bool:
    """关闭统一模型"""
    global _unified_model
    if _unified_model:
        result = _unified_model.shutdown()
        _unified_model = None
        return result
    return True

UnifiedTiandaoModel = UnifiedWholeBrainModel  # [品牌兼容] 旧名别名指向同一类（新代码请用 UnifiedWholeBrainModel）
