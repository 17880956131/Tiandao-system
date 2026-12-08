# -*- coding: utf-8 -*-
"""
集成架构 - 学习与状态管理

从 integrated_architecture.py 拆分，包含在线学习和状态管理功能
"""

from typing import Dict, Any
from datetime import datetime
import logging

from .types import CognitiveProcessingPhase, SystemStatus

logger = logging.getLogger(__name__)


from common.L3_0_base import BaseModule
class LearningManager(BaseModule):
    """学习管理器"""

    def __init__(self, modules):
        self.modules = modules

    def learn(self, feedback: Dict[str, Any]) -> bool:
        """在线学习"""
        try:
            if 'visual_feedback' in feedback and self.modules['visual_cognition']:
                self.modules['visual_cognition'].update(feedback['visual_feedback'])

            if 'language_feedback' in feedback and self.modules['language_cognition']:
                self.modules['language_cognition'].update(feedback['language_feedback'])

            if 'physics_feedback' in feedback and self.modules['physics_intuition']:
                self.modules['physics_intuition'].update(feedback['physics_feedback'])

            if 'prediction_feedback' in feedback and self.modules['prediction_network']:
                self.modules['prediction_network'].update(feedback['prediction_feedback'])

            logger.info("在线学习完成")
            return True

        except Exception as e:
            logger.error("在线学习失败: %s", e)
            return False


class StateManager(BaseModule):
    """状态管理器"""

    def __init__(self, config):
        self.state = CognitiveProcessingPhase.INITIALIZING
        self.current_mode = config.get('mode', 'integrated')
        self.start_time = datetime.now()
        self.processed_count = 0
        self.error_count = 0
        self.last_processing_time = 0.0
        self.processing_history = []
        self.modules = {}

    def set_modules(self, modules):
        """设置模块引用"""
        self.modules = modules

    def get_status(self) -> SystemStatus:
        """获取系统状态"""
        uptime = (datetime.now() - self.start_time).total_seconds()

        module_status = {
            'visual_cognition': self.modules.get('visual_cognition') is not None,
            'language_cognition': self.modules.get('language_cognition') is not None,
            'physics_intuition': self.modules.get('physics_intuition') is not None,
            'prediction_network': self.modules.get('prediction_network') is not None,
            'decision_module': self.modules.get('decision_module') is not None
        }

        return SystemStatus(
            state=self.state,
            mode=self.current_mode,
            uptime=uptime,
            processed_count=self.processed_count,
            error_count=self.error_count,
            last_processing_time=self.last_processing_time,
            memory_usage=self._estimate_memory_usage(),
            module_status=module_status
        )

    def _estimate_memory_usage(self) -> float:
        """估算内存使用"""
        base_usage = 50.0
        module_usage = sum([
            20.0 if self.modules.get('visual_cognition') else 0.0,
            15.0 if self.modules.get('language_cognition') else 0.0,
            25.0 if self.modules.get('physics_intuition') else 0.0,
            15.0 if self.modules.get('prediction_network') else 0.0,
            10.0 if self.modules.get('decision_module') else 0.0
        ])
        return base_usage + module_usage

    def reset(self) -> bool:
        """重置系统"""
        try:
            self.state = CognitiveProcessingPhase.INITIALIZING
            self.processed_count = 0
            self.error_count = 0
            self.processing_history = []
            self.start_time = datetime.now()
            logger.info("系统重置完成")
            self.state = CognitiveProcessingPhase.READY
            return True
        except Exception as e:
            logger.error("系统重置失败: %s", e)
            self.state = CognitiveProcessingPhase.ERROR
            return False
