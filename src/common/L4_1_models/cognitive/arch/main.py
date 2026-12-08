# -*- coding: utf-8 -*-
"""
集成架构 - 整合主模块

整合 arch_types、arch_init、arch_process、arch_learning
"""

from typing import Dict, Any, Optional
from datetime import datetime
import logging
import numpy as np

from .types import CognitiveProcessingPhase, ProcessingMode, ProcessingResult
from .init import ModuleInitializer
from .process import ProcessingEngine
from .learning import LearningManager, StateManager

logger = logging.getLogger(__name__)


from common.L3_0_base import BaseModule
class MOSSIntegratedArchitecture(BaseModule):
    """MOSS 感知决策系统集成架构"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.state = CognitiveProcessingPhase.INITIALIZING
        self.current_mode = ProcessingMode.INTEGRATED

        self.start_time = datetime.now()
        self.processed_count = 0
        self.error_count = 0
        self.last_processing_time = 0.0
        self.processing_history = []

        self.confidence_threshold = self.config.get('confidence_threshold', 0.5)

        self.initializer = ModuleInitializer(self.config)
        self.state_manager = StateManager(self.config)
        self.processing_engine = None
        self.learning_manager = None

        logger.info("MOSS 感知决策系统初始化中...")

    def initialize_modules(self) -> bool:
        """初始化所有模块"""
        success = self.initializer.initialize_modules()
        if success:
            self.state = CognitiveProcessingPhase.READY
            modules = {
                'visual_cognition': self.initializer.visual_cognition,
                'language_cognition': self.initializer.language_cognition,
                'physics_intuition': self.initializer.physics_intuition,
                'prediction_network': self.initializer.prediction_network,
                'decision_module': self.initializer.decision_module
            }
            self.processing_engine = ProcessingEngine(modules, self.config)
            self.learning_manager = LearningManager(modules)
            self.state_manager.set_modules(modules)
        else:
            self.state = CognitiveProcessingPhase.ERROR
        return success

    def process(
        self,
        visual_input: Optional[np.ndarray] = None,
        language_input: Optional[str] = None,
        physics_input: Optional[Dict[str, Any]] = None,
        mode: Optional[ProcessingMode] = None
    ) -> ProcessingResult:
        """统一处理入口"""
        start_time = datetime.now()
        self.state = CognitiveProcessingPhase.PROCESSING

        if mode is not None:
            self.current_mode = mode
            self.state_manager.current_mode = mode

        try:
            result = self.processing_engine.process_by_mode(
                visual_input, language_input, physics_input, self.current_mode)

            processing_time = (datetime.now() - start_time).total_seconds()
            result.processing_time = processing_time
            self.last_processing_time = processing_time
            self.processed_count += 1
            self.processing_history.append({
                'timestamp': datetime.now().isoformat(),
                'processing_time': processing_time,
                'success': result.success,
                'mode': result.mode.value
            })

            self.state = CognitiveProcessingPhase.READY
            return result

        except Exception as e:
            self.error_count += 1
            self.state = CognitiveProcessingPhase.READY
            logger.error("处理失败: %s", e)
            return ProcessingResult(
                success=False,
                mode=self.current_mode,
                error_message=str(e)
            )

    def learn(self, feedback: Dict[str, Any]) -> bool:
        """在线学习"""
        self.state = CognitiveProcessingPhase.LEARNING
        success = self.learning_manager.learn(feedback)
        self.state = CognitiveProcessingPhase.READY
        return success

    def get_status(self):
        """获取系统状态"""
        return self.state_manager.get_status()

    def reset(self) -> bool:
        """重置系统"""
        return self.state_manager.reset()

    def set_mode(self, mode: ProcessingMode) -> None:
        """设置处理模式"""
        self.current_mode = mode
        self.state_manager.current_mode = mode
        logger.info("处理模式已设置为: %s", mode.value)

    def get_config(self) -> Dict[str, Any]:
        """获取系统配置"""
        return {
            'mode': self.current_mode.value,
            'confidence_threshold': self.confidence_threshold,
            'enable_visual': self.initializer.enable_visual,
            'enable_language': self.initializer.enable_language,
            'enable_physics': self.initializer.enable_physics,
            'enable_prediction': self.initializer.enable_prediction
        }


__all__ = [
    "CognitiveProcessingPhase",
    "ProcessingMode",
    "ProcessingResult",
    "MOSSIntegratedArchitecture",
]
