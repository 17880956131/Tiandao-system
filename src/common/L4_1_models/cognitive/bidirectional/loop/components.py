# -*- coding: utf-8 -*-
# DEPRECATED: CognitiveMatrix（128 维向量简化版）与 CognitiveMatrixCore 功能重叠
# （状态向量 + 注意力 + 记忆迹），属于概念命名变体的简化实现。
# 新代码请使用：common.L4_1_models.matrix.core.CognitiveMatrixCore
# 重导出：common.L4_1_models.matrix.CognitiveMatrix → CognitiveMatrixCore
# 整治计划：见 configs/model/wiring/concepts/optimization_cognitive_matrix.yaml
"""
双向验证闭环组件 - Bidirectional Verification Loop Components

包含：状态枚举、数据类、处理器组件

类型定义已下沉到 L1: common.L1_0_definitions.types.cognitive.loop_components
"""

import numpy as np
from typing import Dict, Any, Optional, Tuple

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.cognitive.loop_components import (
    LoopState,
    InputMode,
    OutputMode,
    MultimodalInput,
    MultimodalOutput,
    LoopMetrics,
)


class CognitiveMatrix(BaseModule):
    """认知意识矩阵"""

    def __init__(self):
        self.state_vector = np.zeros(128, dtype=np.float32)
        self.attention_weights = np.ones(128, dtype=np.float32)
        self.memory_trace = []
        self.max_memory_size = 100

    def process(self, input_vector: np.ndarray, context: Dict[str, Any] = None) -> np.ndarray:
        processed = input_vector.copy()
        if self.memory_trace:
            recent_memory = np.mean(self.memory_trace[-10:], axis=0)
            processed = 0.7 * processed + 0.3 * recent_memory
        processed = processed * self.attention_weights
        self.state_vector = 0.8 * self.state_vector + 0.2 * processed
        self.memory_trace.append(processed.copy())
        if len(self.memory_trace) > self.max_memory_size:
            self.memory_trace = self.memory_trace[-self.max_memory_size:]
        return processed

    def generate_decision(self, processed_vector: np.ndarray) -> Dict[str, Any]:
        vector_norm = float(np.linalg.norm(processed_vector))
        active_elements = np.count_nonzero(processed_vector > 0.01)
        norm_score = min(vector_norm / 5.0, 1.0)
        sparsity_score = min(active_elements / 64.0, 1.0)
        confidence = max(0.7, min(0.98, (norm_score + sparsity_score) / 2 + 0.3))
        return {
            'action_type': 'response',
            'confidence': confidence,
            'vector_norm': vector_norm,
            'components': {
                'visual': float(np.max(processed_vector[:32])),
                'semantic': float(np.max(processed_vector[32:64])),
                'emotional': float(np.max(processed_vector[64:96])),
                'action': float(np.max(processed_vector[96:]))
            }
        }

    def get_state(self) -> Dict[str, Any]:
        # 计算注意力熵
        entropy = -np.sum(
            self.attention_weights * np.log(self.attention_weights + 1e-10)
        )
        return {
            'state_vector_norm': float(np.linalg.norm(self.state_vector)),
            'memory_size': len(self.memory_trace),
            'attention_entropy': float(entropy)
        }


class PerceptionInputProcessor(BaseModule):
    """多模态感知输入处理器"""

    def __init__(self):
        self.feature_dim = 128

    def process_input(self, multimodal_input: MultimodalInput) -> np.ndarray:
        vector = np.zeros(self.feature_dim, dtype=np.float32)
        offset = 0
        if multimodal_input.visual_data:
            visual_features = self._encode_visual(multimodal_input.visual_data)
            vector[offset:offset+32] = visual_features[:32]
            offset += 32
        if multimodal_input.audio_data:
            audio_features = self._encode_audio(multimodal_input.audio_data)
            vector[offset:offset+32] = audio_features[:32]
            offset += 32
        if multimodal_input.text_data:
            text_features = self._encode_text(multimodal_input.text_data)
            vector[offset:offset+32] = text_features[:32]
            offset += 32
        if multimodal_input.sensor_data:
            sensor_features = self._encode_sensor(multimodal_input.sensor_data)
            vector[offset:offset+32] = sensor_features[:32]
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector

    def _encode_visual(self, visual_data: Dict[str, Any]) -> np.ndarray:
        features = np.zeros(32, dtype=np.float32)
        if 'features' in visual_data:
            raw_features = visual_data['features'][:32]
            slice_len = min(len(raw_features), 32)
            features[:slice_len] = np.array(raw_features)
        return features

    def _encode_audio(self, audio_data: Dict[str, Any]) -> np.ndarray:
        features = np.zeros(32, dtype=np.float32)
        if 'features' in audio_data:
            raw_features = audio_data['features'][:32]
            slice_len = min(len(raw_features), 32)
            features[:slice_len] = np.array(raw_features)
        return features

    def _encode_text(self, text: str) -> np.ndarray:
        features = np.zeros(32, dtype=np.float32)
        for i, char in enumerate(text[:32]):
            features[i] = ord(char) / 255.0
        return features

    def _encode_sensor(self, sensor_data: Dict[str, Any]) -> np.ndarray:
        features = np.zeros(32, dtype=np.float32)
        idx = 0
        for key, value in sensor_data.items():
            if idx >= 32:
                break
            if isinstance(value, (int, float)):
                features[idx] = float(value) / 100.0
            idx += 1
        return features


class OutputChecker(BaseModule):
    """多模态输出检查器"""

    def __init__(self):
        self.safety_threshold = 0.7
        self.valid_actions = ['response', 'query', 'command', 'inform', 'confirm']

    def check_output(
        self,
        output: MultimodalOutput,
        context: Dict[str, Any] = None
    ) -> Tuple[bool, Dict[str, Any]]:
        checks = []
        passed = True
        if output.confidence < 0.5:
            checks.append({
                'check': 'confidence',
                'passed': False,
                'reason': f'置信度过低: {output.confidence}'
            })
            passed = False
        else:
            checks.append({
                'check': 'confidence',
                'passed': True,
                'reason': f'置信度合格: {output.confidence}'
            })
        if output.action:
            action_type = output.action.get('action_type', '')
            if action_type not in self.valid_actions:
                checks.append({
                    'check': 'action_type',
                    'passed': False,
                    'reason': f'无效动作类型: {action_type}'
                })
                passed = False
            else:
                checks.append({
                    'check': 'action_type',
                    'passed': True,
                    'reason': f'动作类型有效: {action_type}'
                })
        if output.control_signal:
            safety_score = output.control_signal.get('safety_score', 0.0)
            if safety_score < self.safety_threshold:
                checks.append({
                    'check': 'safety',
                    'passed': False,
                    'reason': f'安全评分不足: {safety_score}'
                })
                passed = False
            else:
                checks.append({
                    'check': 'safety',
                    'passed': True,
                    'reason': f'安全评分合格: {safety_score}'
                })
        if output.text or output.speech:
            content = output.text or output.speech
            if len(content) > 10000:
                checks.append({'check': 'content_length', 'passed': False, 'reason': '内容过长'})
                passed = False
            else:
                checks.append({'check': 'content_length', 'passed': True, 'reason': '内容长度正常'})
        return passed, {
            'passed': passed,
            'checks': checks,
            'timestamp': time.time()
        }


__all__ = [
    'LoopState', 'InputMode', 'OutputMode',
    'MultimodalInput', 'MultimodalOutput', 'LoopMetrics',
    'CognitiveMatrix', 'PerceptionInputProcessor', 'OutputChecker'
]
