# -*- coding: utf-8 -*-
"""认知处理器 - 子模块2"""

import logging
from typing import Dict, Any
from common.L3_0_base import BaseModule


class CognitiveProcessor(BaseModule):
    """认知处理器 - 处理多模态认知信息"""

    def __init__(self, fusion_strategy='weighted'):
        self.logger = logging.getLogger(__name__)
        self.fusion_strategy = fusion_strategy
        self.modality_weights = {
            'visual': 0.5,
            'audio': 0.2,
            'text': 0.3
        }
        self.cognitive_memory = []
        self.logger.info("认知处理器初始化完成: %s", fusion_strategy)

    def process_multimodal(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """处理多模态输入"""
        results = {}
        for modality, data in inputs.items():
            if modality == 'visual':
                results['visual'] = self._process_visual(data)
            elif modality == 'audio':
                results['audio'] = self._process_audio(data)
            elif modality == 'text':
                results['text'] = self._process_text(data)
        fused = self._fuse_results(results)
        self.cognitive_memory.append(fused)
        if len(self.cognitive_memory) > 50:
            self.cognitive_memory.pop(0)
        return fused

    def _process_visual(self, data: Any) -> Dict[str, Any]:
        if isinstance(data, dict):
            return {
                'awareness': data.get('awareness', 0.0),
                'attention': data.get('attention', 0.0),
                'energy': data.get('energy', 0.0),
                'coherence': data.get('coherence', 0.0)
            }
        return {'awareness': 0.0, 'attention': 0.0,
                'energy': 0.0, 'coherence': 0.0}

    def _process_audio(self, data: Any) -> Dict[str, Any]:
        if isinstance(data, dict):
            return {
                'awareness': data.get('awareness', 0.0) * 0.8,
                'energy': data.get('energy', 0.0) * 0.5
            }
        return {'awareness': 0.0, 'energy': 0.0}

    def _process_text(self, data: Any) -> Dict[str, Any]:
        if isinstance(data, dict):
            return {
                'coherence': data.get('coherence', 0.0),
                'attention': data.get('attention', 0.0) * 0.6
            }
        return {'coherence': 0.0, 'attention': 0.0}

    def _fuse_results(self, results: Dict) -> Dict[str, Any]:
        fused = {'awareness': 0.0, 'attention': 0.0,
                 'energy': 0.0, 'coherence': 0.0}
        if self.fusion_strategy == 'weighted':
            for mod, weight in self.modality_weights.items():
                if mod in results:
                    for key in fused:
                        fused[key] += results[mod].get(key, 0.0) * weight
        elif self.fusion_strategy == 'max':
            for mod, r in results.items():
                for key in fused:
                    fused[key] = max(fused[key], r.get(key, 0.0))
        else:
            for mod, r in results.items():
                for key in fused:
                    fused[key] += r.get(key, 0.0) / len(results)
        return fused

    def get_memory(self, window=10):
        return self.cognitive_memory[-window:]

    def set_modality_weight(self, modality, weight):
        if modality in self.modality_weights:
            self.modality_weights[modality] = weight
            self.logger.info("模态权重更新: %s = %s", modality, weight)

    def get_status(self):
        return {
            'fusion_strategy': self.fusion_strategy,
            'modality_weights': self.modality_weights,
            'memory_len': len(self.cognitive_memory)
        }


__all__ = ['CognitiveProcessor']
