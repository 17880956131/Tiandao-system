# -*- coding: utf-8 -*-
"""
AI行为分析引擎子模块

包含：AIBehaviorAnalyzer（检测异常AI行为）
从 ai_security_defense.py 拆分，行数 ≤200
"""

import logging
import time
from typing import Dict, Any, List

logger = logging.getLogger(__name__)


from common.L3_0_base import BaseModule
class AIBehaviorAnalyzer(BaseModule):
    def __init__(self):
        self.behavior_baseline: Dict[str, Dict[str, float]] = {}
        self.anomaly_threshold = 0.7
        self.behavior_history: List[Dict[str, Any]] = []
        self.max_history = 1000

    def analyze_behavior(self, model_id: str,
                         behavior_data: Dict[str, Any]) -> Dict[str, Any]:
        try:
            features = self._extract_features(behavior_data)
            deviation = self._compare_with_baseline(model_id, features)
            anomalies = self._detect_anomalies(features)
            attack_patterns = self._recognize_attack_patterns(features)
            risk_score = self._calculate_risk(
                deviation, anomalies, attack_patterns)
            self._record_behavior(model_id, features, risk_score)
            return {
                'deviation': deviation,
                'anomalies': anomalies,
                'attack_patterns': attack_patterns,
                'risk_score': risk_score,
                'is_suspicious': risk_score > self.anomaly_threshold
            }
        except Exception as e:
            logger.error(f"行为分析失败: {str(e)}")
            return {'error': str(e), 'risk_score': 0.0, 'is_suspicious': False}

    def _extract_features(self,
                          behavior_data: Dict[str, Any]) -> Dict[str, float]:
        features = {}
        if 'inference_latency' in behavior_data:
            features['latency'] = behavior_data['inference_latency']
            features['latency_variance'] = behavior_data.get(
                'latency_variance', 0)
        if 'confidence' in behavior_data:
            features['confidence'] = behavior_data['confidence']
            features['confidence_entropy'] = behavior_data.get(
                'confidence_entropy', 0)
        if 'output_distribution' in behavior_data:
            features['output_entropy'] = self._calculate_entropy(
                behavior_data['output_distribution'])
        if 'resource_usage' in behavior_data:
            ru = behavior_data['resource_usage']
            features['cpu_usage'] = ru.get('cpu', 0)
            features['memory_usage'] = ru.get('memory', 0)
            features['gpu_usage'] = ru.get('gpu', 0)
        if 'call_frequency' in behavior_data:
            features['call_frequency'] = behavior_data['call_frequency']
            features['call_frequency_variance'] = behavior_data.get(
                'call_frequency_variance', 0)
        return features

    def _calculate_entropy(self, distribution: List[float]) -> float:
        import math
        entropy = 0.0
        for p in distribution:
            if p > 0:
                entropy -= p * math.log2(p)
        return entropy

    def _compare_with_baseline(self, model_id: str,
                               features: Dict[str, float]) -> float:
        if model_id not in self.behavior_baseline:
            self.behavior_baseline[model_id] = features.copy()
            return 0.0
        baseline = self.behavior_baseline[model_id]
        total_deviation = 0.0
        feature_count = 0
        for fn, fv in features.items():
            if fn in baseline and baseline[fn] != 0:
                deviation = abs((fv - baseline[fn]) / baseline[fn])
                total_deviation += deviation
                feature_count += 1
        if feature_count == 0:
            return 0.0
        avg_deviation = total_deviation / feature_count
        alpha = 0.1
        for fn, fv in features.items():
            if fn in baseline:
                baseline[fn] = (1 - alpha) * baseline[fn] + alpha * fv
            else:
                baseline[fn] = fv
        return avg_deviation

    def _detect_anomalies(self, features: Dict[str, float]) -> List[str]:
        anomalies = []
        if 'latency' in features and features['latency'] > 5.0:
            anomalies.append('high_latency')
        if 'confidence' in features:
            if features['confidence'] < 0.3:
                anomalies.append('low_confidence')
            if 'confidence_entropy' in features and \
               features['confidence_entropy'] > 0.8:
                anomalies.append('high_confidence_entropy')
        if 'cpu_usage' in features and features['cpu_usage'] > 90:
            anomalies.append('high_cpu_usage')
        if 'memory_usage' in features and features['memory_usage'] > 90:
            anomalies.append('high_memory_usage')
        return anomalies

    def _recognize_attack_patterns(self,
                                   features: Dict[str, float]):
        # [修复 2026-08-17 懒加载死引用] .threat_types 无实现 → 真实落点
        from common.L1_0_definitions.types.threat_types import AttackType
        
        patterns = []
        if 'confidence_entropy' in features and \
           features['confidence_entropy'] > 0.7:
            patterns.append(AttackType.ADVERSARIAL_EXAMPLE)
        if 'call_frequency' in features and \
           features['call_frequency'] > 100:
            patterns.append(AttackType.MODEL_THEFT)
        if all(k in features for k in ['cpu_usage', 'memory_usage']):
            if features['cpu_usage'] > 95 and features['memory_usage'] > 95:
                patterns.append(AttackType.AI_VIRUS)
        if not patterns:
            patterns.append(AttackType.UNKNOWN)
        return patterns

    def _calculate_risk(self, deviation: float, anomalies,
                        attack_patterns):
        # [修复 2026-08-17 懒加载死引用] .threat_types 无实现 → 真实落点
        from common.L1_0_definitions.types.threat_types import AttackType
        
        risk_score = deviation * 0.3
        risk_score += len(anomalies) * 0.1
        for pattern in attack_patterns:
            if pattern == AttackType.AI_VIRUS:
                risk_score += 0.5
            elif pattern == AttackType.ADVERSARIAL_EXAMPLE:
                risk_score += 0.3
            elif pattern == AttackType.MODEL_THEFT:
                risk_score += 0.25
            elif pattern != AttackType.UNKNOWN:
                risk_score += 0.2
        return min(risk_score, 1.0)

    def _record_behavior(self, model_id: str, features: Dict[str, float],
                         risk_score: float):
        record = {
            'model_id': model_id, 'features': features,
            'risk_score': risk_score, 'timestamp': time.time()
        }
        self.behavior_history.append(record)
        if len(self.behavior_history) > self.max_history:
            self.behavior_history = self.behavior_history[-self.max_history:]
