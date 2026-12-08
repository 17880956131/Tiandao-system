# -*- coding: utf-8 -*-
"""
集成架构 - 处理逻辑

从 integrated_architecture.py 拆分，包含不同处理模式的实现
"""

import numpy as np
from typing import Dict, Any, Optional
import logging

from .types import ProcessingMode, ProcessingResult

logger = logging.getLogger(__name__)


from common.L3_0_base import BaseModule
class ProcessingEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。ProcessingEngine是认知处理引擎，多模态处理，位于认知架构处理层。)
    处理引擎"""

    def __init__(self, modules, config):
        self.modules = modules
        self.confidence_threshold = config.get('confidence_threshold', 0.5)

    def process_by_mode(
        self,
        visual_input: Optional[np.ndarray],
        language_input: Optional[str],
        physics_input: Optional[Dict[str, Any]],
        current_mode: ProcessingMode
    ) -> ProcessingResult:
        """根据模式执行处理"""
        if current_mode == ProcessingMode.VISUAL_ONLY:
            return self._process_visual_only(visual_input)
        elif current_mode == ProcessingMode.LANGUAGE_ONLY:
            return self._process_language_only(language_input)
        elif current_mode == ProcessingMode.PHYSICS_ONLY:
            return self._process_physics_only(physics_input)
        elif current_mode == ProcessingMode.MULTIMODAL:
            return self._process_multimodal(visual_input, language_input, physics_input)
        else:
            return self._process_integrated(visual_input, language_input, physics_input)

    def _process_visual_only(self, visual_input: np.ndarray) -> ProcessingResult:
        """仅视觉处理模式"""
        if visual_input is None:
            return ProcessingResult(
                success=False,
                mode=ProcessingMode.VISUAL_ONLY,
                error_message="视觉输入为空"
            )

        visual_output = self.modules['visual_cognition'].process(visual_input)
        return ProcessingResult(
            success=True,
            mode=ProcessingMode.VISUAL_ONLY,
            visual_output=visual_output,
            confidence=visual_output.get('confidence', 0.0)
        )

    def _process_language_only(self, language_input: str) -> ProcessingResult:
        """仅语言处理模式"""
        if language_input is None:
            return ProcessingResult(
                success=False,
                mode=ProcessingMode.LANGUAGE_ONLY,
                error_message="语言输入为空"
            )

        language_output = self.modules['language_cognition'].process(language_input)
        return ProcessingResult(
            success=True,
            mode=ProcessingMode.LANGUAGE_ONLY,
            language_output=language_output,
            confidence=language_output.get('confidence', 0.0)
        )

    def _process_physics_only(self, physics_input: Dict[str, Any]) -> ProcessingResult:
        """仅物理处理模式"""
        if physics_input is None:
            return ProcessingResult(
                success=False,
                mode=ProcessingMode.PHYSICS_ONLY,
                error_message="物理输入为空"
            )

        physics_output = self.modules['physics_intuition'].simulate(physics_input)
        return ProcessingResult(
            success=True,
            mode=ProcessingMode.PHYSICS_ONLY,
            physics_output=physics_output,
            confidence=physics_output.get('confidence', 0.0)
        )

    def _process_multimodal(
        self,
        visual_input: Optional[np.ndarray],
        language_input: Optional[str],
        physics_input: Optional[Dict[str, Any]]
    ) -> ProcessingResult:
        """多模态融合处理"""
        visual_output = None
        language_output = None
        physics_output = None

        if visual_input is not None and self.modules['visual_cognition']:
            visual_output = self.modules['visual_cognition'].process(visual_input)

        if language_input is not None and self.modules['language_cognition']:
            language_output = self.modules['language_cognition'].process(language_input)

        if physics_input is not None and self.modules['physics_intuition']:
            physics_output = self.modules['physics_intuition'].simulate(physics_input)

        combined_confidence = self._fuse_confidence(visual_output, language_output, physics_output)

        return ProcessingResult(
            success=True,
            mode=ProcessingMode.MULTIMODAL,
            visual_output=visual_output,
            language_output=language_output,
            physics_output=physics_output,
            confidence=combined_confidence
        )

    def _process_integrated(
        self,
        visual_input: Optional[np.ndarray],
        language_input: Optional[str],
        physics_input: Optional[Dict[str, Any]]
    ) -> ProcessingResult:
        """集成处理 (完整流程)"""
        multimodal_result = self._process_multimodal(visual_input, language_input, physics_input)
        if not multimodal_result.success:
            return multimodal_result

        prediction_output = None
        if self.modules['prediction_network']:
            prediction_input = self._prepare_prediction_input(multimodal_result)
            prediction_output = self.modules['prediction_network'].predict(prediction_input)

        decision_output = None
        if self.modules['decision_module']:
            decision_input = self._prepare_decision_input(multimodal_result, prediction_output)
            decision_output = self.modules['decision_module'].decide(decision_input)

        return ProcessingResult(
            success=True,
            mode=ProcessingMode.INTEGRATED,
            visual_output=multimodal_result.visual_output,
            language_output=multimodal_result.language_output,
            physics_output=multimodal_result.physics_output,
            prediction_output=prediction_output,
            decision_output=decision_output,
            confidence=decision_output.get('confidence', multimodal_result.confidence)
        )

    def _fuse_confidence(self, visual_output, language_output, physics_output) -> float:
        """融合多个模态的置信度"""
        confidences = []
        if visual_output:
            confidences.append(visual_output.get('confidence', 0.0))
        if language_output:
            confidences.append(language_output.get('confidence', 0.0))
        if physics_output:
            confidences.append(physics_output.get('confidence', 0.0))

        if not confidences:
            return 0.0

        weights = [0.4, 0.35, 0.25]
        total_weight = sum(weights[:len(confidences)])
        weighted_sum = sum(c * w for c, w in zip(confidences, weights[:len(confidences)]))
        return weighted_sum / total_weight if total_weight > 0 else 0.0

    def _prepare_prediction_input(self, multimodal_result):
        """准备预测输入"""
        from datetime import datetime
        return {
            'visual_features': multimodal_result.visual_output,
            'language_features': multimodal_result.language_output,
            'physics_features': multimodal_result.physics_output,
            'timestamp': datetime.now().isoformat()
        }

    def _prepare_decision_input(self, multimodal_result, prediction_output):
        """准备决策输入"""
        return {
            'visual_output': multimodal_result.visual_output,
            'language_output': multimodal_result.language_output,
            'physics_output': multimodal_result.physics_output,
            'prediction_output': prediction_output,
            'confidence': multimodal_result.confidence,
            'confidence_threshold': self.confidence_threshold
        }
