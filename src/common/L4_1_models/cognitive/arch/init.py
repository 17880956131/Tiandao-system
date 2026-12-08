# -*- coding: utf-8 -*-
"""
集成架构 - 模块初始化

从 integrated_architecture.py 拆分，处理模块初始化逻辑
"""

import logging
from typing import Dict, Any


logger = logging.getLogger(__name__)


from common.L3_0_base import BaseModule
class ModuleInitializer(BaseModule):
    """模块初始化器"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.visual_cognition = None
        self.language_cognition = None
        self.physics_intuition = None
        self.prediction_network = None
        self.decision_module = None

        self.enable_visual = self.config.get('enable_visual', True)
        self.enable_language = self.config.get('enable_language', True)
        self.enable_physics = self.config.get('enable_physics', True)
        self.enable_prediction = self.config.get('enable_prediction', True)

    def initialize_modules(self) -> bool:
        """初始化所有模块"""
        try:
            logger.info("开始初始化认知模块...")

            if self.enable_visual:
                from .integrated_vision_pipeline import IntegratedVisionPipeline
                self.visual_cognition = IntegratedVisionPipeline(
                    config=self.config.get('visual_config', {})
                )
                logger.info("视觉认知模块初始化完成")

            if self.enable_language:
                from .language_cognition import LanguageCognitionNetwork
                self.language_cognition = LanguageCognitionNetwork(
                    config=self.config.get('language_config', {})
                )
                logger.info("语言认知模块初始化完成")

            if self.enable_physics:
                from .physics_prior import PhysicsPriorNetwork
                self.physics_intuition = PhysicsPriorNetwork(
                    config=self.config.get('physics_config', {})
                )
                logger.info("物理直觉模块初始化完成")

            if self.enable_prediction:
                from .prediction_network import PredictionNetwork
                self.prediction_network = PredictionNetwork(
                    config=self.config.get('prediction_config', {})
                )
                logger.info("预测网络初始化完成")

            from .integrated_decision_layer import IntegratedDecisionLayer
            self.decision_module = IntegratedDecisionLayer(
                config=self.config.get('decision_config', {})
            )
            logger.info("决策模块初始化完成")

            logger.info("所有模块初始化完成,系统就绪")
            return True

        except Exception as e:
            logger.error("模块初始化失败: %s", e)
            return False
