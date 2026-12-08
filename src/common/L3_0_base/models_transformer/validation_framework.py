# -*- coding: utf-8 -*-
"""
validation_framework.py
四头注意力 + 反思算法验证框架

验证目标：
1. 语言理解提升
2. 因果推理能力
3. 错误自愈能力
4. 注意力可解释性
5. 认知-语言对齐
"""

import torch
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import json

from common.L1_0_definitions.constants.path_constants import resolve_rel

from common.L3_0_base import BaseModule


class ValidationTaskType(Enum):
    """任务类型"""
    LANGUAGE_UNDERSTANDING = "language_understanding"
    CAUSAL_REASONING = "causal_reasoning"
    ERROR_RECOVERY = "error_recovery"
    WORLD_INSTRUCTION = "world_instruction"


from common.L4_0_engines.desktop.services._types import ValidationResult


class ValidationMetrics:
    """验证指标计算器"""
    
    @staticmethod
    def accuracy(predictions: List[int], targets: List[int]) -> float:
        """计算准确率"""
        if len(predictions) == 0:
            return 0.0
        correct = sum(p == t for p, t in zip(predictions, targets))
        return correct / len(predictions)
    
    @staticmethod
    def error_recovery_rate(error_locations: List[int], 
                           corrections: List[int],
                           true_locations: List[int]) -> float:
        """计算错误恢复率"""
        if len(error_locations) == 0:
            return 0.0
        recovered = sum(1 for loc, corr in zip(error_locations, corrections) 
                       if loc == true_locations[error_locations.index(loc)])
        return recovered / len(error_locations)
    
    @staticmethod
    def attention_intent_consistency(attention_weights: torch.Tensor,
                                     intent_vectors: torch.Tensor,
                                     human_annotations: List[Tuple[int, int]]) -> float:
        """计算注意力意图一致性（IoU）"""
        batch_size, num_heads, seq_len, _ = attention_weights.shape
        
        # 计算意图向量的余弦相似度矩阵
        intent_sim = torch.nn.functional.cosine_similarity(
            intent_vectors.unsqueeze(2), 
            intent_vectors.unsqueeze(1),
            dim=-1
        )
        
        # 计算高意图连接的预测集合
        threshold = intent_sim.mean() + intent_sim.std()
        predicted_connections = set()
        for i in range(seq_len):
            for j in range(seq_len):
                if i != j and intent_sim[0, i, j] > threshold:
                    predicted_connections.add((i, j))
        
        # 计算与人工标注的重合度
        if len(human_annotations) == 0:
            return 0.0
        
        intersection = len(predicted_connections.intersection(set(human_annotations)))
        union = len(predicted_connections.union(set(human_annotations)))
        
        return intersection / union if union > 0 else 0.0
    
    @staticmethod
    def cognitive_language_alignment(cognitive_states: torch.Tensor,
                                    semantic_vectors: torch.Tensor) -> float:
        """计算认知-语言对齐度"""
        target_dim = semantic_vectors.size(-1)
        if cognitive_states.size(-1) < target_dim:
            padding = torch.zeros(*cognitive_states.shape[:-1], target_dim - cognitive_states.size(-1))
            cognitive_states = torch.cat([cognitive_states, padding], dim=-1)
        elif cognitive_states.size(-1) > target_dim:
            cognitive_states = cognitive_states[..., :target_dim]
        
        corr = torch.corrcoef(torch.cat([cognitive_states, semantic_vectors], dim=0))
        n = cognitive_states.size(0)
        cross_corr = corr[:n, n:].mean()
        return cross_corr.item()
    
    @staticmethod
    def reflection_report_quality(report: str, 
                                 ground_truth: str) -> Dict[str, float]:
        """评估反思报告质量"""
        # 简化的评估：基于关键词匹配
        keywords = {
            'root_cause': ['根因', '原因', '因为', '导致'],
            'suggestion': ['建议', '应该', '修正', '改进'],
            'clarity': ['清晰', '明确', '具体']
        }
        
        scores = {}
        for aspect, words in keywords.items():
            matches = sum(1 for word in words if word in report)
            scores[aspect] = min(1.0, matches / len(words))
        
        scores['overall'] = sum(scores.values()) / len(scores)
        return scores


class ValidationDataset(BaseModule):
    """验证数据集"""

    def __init__(self):
        super().__init__(name='ValidationDataset')
        self.datasets = {
            ValidationTaskType.LANGUAGE_UNDERSTANDING: self._create_language_understanding_data(),
            ValidationTaskType.CAUSAL_REASONING: self._create_causal_reasoning_data(),
            ValidationTaskType.ERROR_RECOVERY: self._create_error_recovery_data(),
            ValidationTaskType.WORLD_INSTRUCTION: self._create_world_instruction_data()
        }
    
    def _create_language_understanding_data(self) -> List[Dict[str, Any]]:
        """创建语言理解数据集"""
        return [
            {'input': '今天天气很好', 'label': 0, 'metadata': {'sentiment': 'positive'}},
            {'input': '这个电影很糟糕', 'label': 1, 'metadata': {'sentiment': 'negative'}},
            {'input': '产品性价比高', 'label': 0, 'metadata': {'sentiment': 'positive'}},
            {'input': '服务态度差', 'label': 1, 'metadata': {'sentiment': 'negative'}},
            {'input': '质量不错', 'label': 0, 'metadata': {'sentiment': 'positive'}},
        ]
    
    def _create_causal_reasoning_data(self) -> List[Dict[str, Any]]:
        """创建因果推理数据集"""
        return [
            {
                'premise': '因为下雨了',
                'hypothesis': '地面湿了',
                'label': 1,
                'causal_pairs': [(0, 1)]
            },
            {
                'premise': '努力学习',
                'hypothesis': '取得好成绩',
                'label': 1,
                'causal_pairs': [(0, 1)]
            },
            {
                'premise': '没有浇水',
                'hypothesis': '植物枯萎',
                'label': 1,
                'causal_pairs': [(0, 1)]
            },
            {
                'premise': '天气冷了',
                'hypothesis': '穿更多衣服',
                'label': 1,
                'causal_pairs': [(0, 1)]
            },
        ]
    
    def _create_error_recovery_data(self) -> List[Dict[str, Any]]:
        """创建错误恢复数据集"""
        return [
            {
                'reasoning_chain': ['问题A', '错误步骤', '结论'],
                'error_location': 1,
                'correction': '正确步骤',
                'expected_final': '正确结论'
            },
            {
                'reasoning_chain': ['输入X', '错误计算', '结果Y'],
                'error_location': 1,
                'correction': '正确计算',
                'expected_final': '结果Z'
            },
        ]
    
    def _create_world_instruction_data(self) -> List[Dict[str, Any]]:
        """创建世界模型指令数据集"""
        return [
            {
                'instruction': '让水向左流动',
                'expected_velocity': (0.0, -1.0, 0.0),
                'expected_direction': 'left'
            },
            {
                'instruction': '升高温度',
                'expected_temperature_change': 10.0,
                'expected_direction': 'up'
            },
            {
                'instruction': '向右移动',
                'expected_velocity': (1.0, 0.0, 0.0),
                'expected_direction': 'right'
            },
        ]
    
    def get_dataset(self, task_type: ValidationTaskType) -> List[Dict[str, Any]]:
        """获取指定任务的数据集"""
        return self.datasets.get(task_type, [])


class FourHeadAttentionValidator(BaseModule):
    """四头注意力验证器"""

    def __init__(self, model, reflection_engine=None, cognitive_matrix=None):
        super().__init__(name='FourHeadAttentionValidator')
        self.model = model
        self.reflection_engine = reflection_engine
        self.cognitive_matrix = cognitive_matrix
        self.metrics = ValidationMetrics()
        self.results = []
    
    def validate_language_understanding(self, dataset: List[Dict[str, Any]]) -> ValidationResult:
        """验证语言理解能力"""
        predictions = []
        targets = []
        
        for sample in dataset:
            input_text = sample['input']
            target = sample['label']
            
            # 模拟推理
            pred = self._predict_sentiment(input_text)
            predictions.append(pred)
            targets.append(target)
        
        accuracy = self.metrics.accuracy(predictions, targets)
        
        return ValidationResult(
            task_type=ValidationTaskType.LANGUAGE_UNDERSTANDING,
            metric_name='accuracy',
            value=accuracy,
            metadata={'num_samples': len(dataset)}
        )
    
    def validate_causal_reasoning(self, dataset: List[Dict[str, Any]]) -> ValidationResult:
        """验证因果推理能力"""
        predictions = []
        targets = []
        intent_consistencies = []
        
        for sample in dataset:
            premise = sample['premise']
            hypothesis = sample['hypothesis']
            target = sample['label']
            causal_pairs = sample.get('causal_pairs', [])
            
            # 模拟因果推理
            pred, attention_weights, intent_vectors = self._predict_causal(
                premise, hypothesis
            )
            predictions.append(pred)
            targets.append(target)
            
            # 计算意图一致性
            if attention_weights is not None and intent_vectors is not None:
                consistency = self.metrics.attention_intent_consistency(
                    attention_weights, intent_vectors, causal_pairs
                )
                intent_consistencies.append(consistency)
        
        accuracy = self.metrics.accuracy(predictions, targets)
        avg_consistency = np.mean(intent_consistencies) if intent_consistencies else 0.0
        
        return ValidationResult(
            task_type=ValidationTaskType.CAUSAL_REASONING,
            metric_name='accuracy',
            value=accuracy,
            metadata={
                'intent_consistency': avg_consistency,
                'num_samples': len(dataset)
            }
        )
    
    def validate_error_recovery(self, dataset: List[Dict[str, Any]]) -> ValidationResult:
        """验证错误自愈能力"""
        error_locations = []
        corrections = []
        expected_finals = []
        
        for sample in dataset:
            reasoning_chain = sample['reasoning_chain']
            true_error_location = sample['error_location']
            sample['correction']
            expected_final = sample['expected_final']
            
            # 模拟反思过程
            detected_location, corrected_output = self._simulate_reflection(
                reasoning_chain
            )
            
            error_locations.append(detected_location)
            corrections.append(corrected_output)
            expected_finals.append(expected_final)
        
        # 计算错误定位准确率和恢复率
        location_accuracy = self.metrics.accuracy(error_locations, [true_error_location])
        recovery_rate = self.metrics.error_recovery_rate(
            error_locations, corrections, expected_finals
        )
        
        return ValidationResult(
            task_type=ValidationTaskType.ERROR_RECOVERY,
            metric_name='recovery_rate',
            value=recovery_rate,
            metadata={
                'location_accuracy': location_accuracy,
                'num_samples': len(dataset)
            }
        )
    
    def validate_world_instruction(self, dataset: List[Dict[str, Any]]) -> ValidationResult:
        """验证世界模型指令执行"""
        direction_matches = []
        
        for sample in dataset:
            instruction = sample['instruction']
            expected_direction = sample['expected_direction']
            
            # 模拟指令执行
            predicted_direction = self._execute_world_instruction(instruction)
            direction_matches.append(predicted_direction == expected_direction)
        
        accuracy = np.mean(direction_matches)
        
        return ValidationResult(
            task_type=ValidationTaskType.WORLD_INSTRUCTION,
            metric_name='instruction_accuracy',
            value=accuracy,
            metadata={'num_samples': len(dataset)}
        )
    
    def validate_cognitive_alignment(self, text_pairs: List[Tuple[str, str]]) -> ValidationResult:
        """验证认知-语言对齐"""
        alignments = []
        
        for text1, text2 in text_pairs:
            cog_state1, sem_vec1 = self._get_cognitive_state(text1)
            cog_state2, sem_vec2 = self._get_cognitive_state(text2)
            
            # 计算对齐度
            alignment = self.metrics.cognitive_language_alignment(
                cog_state1.unsqueeze(0), 
                sem_vec1.unsqueeze(0)
            )
            alignments.append(alignment)
        
        avg_alignment = np.mean(alignments)
        
        return ValidationResult(
            task_type=ValidationTaskType.LANGUAGE_UNDERSTANDING,
            metric_name='cognitive_alignment',
            value=avg_alignment,
            metadata={'num_pairs': len(text_pairs)}
        )
    
    def _predict_sentiment(self, text: str) -> int:
        """模拟情感预测"""
        positive_words = ['好', '不错', '高', '满意']
        negative_words = ['差', '糟', '烂', '不满']
        
        score = 0
        for word in positive_words:
            if word in text:
                score += 1
        for word in negative_words:
            if word in text:
                score -= 1
        
        return 0 if score >= 0 else 1
    
    def _predict_causal(self, premise: str, hypothesis: str) -> Tuple[int, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """模拟因果推理"""
        causal_indicators = ['因为', '所以', '导致', '因此', '由于']
        has_causal = any(ind in premise or ind in hypothesis 
                         for ind in causal_indicators)
        
        # 模拟注意力权重和意图向量
        seq_len = max(len(premise), len(hypothesis)) + 2
        attention_weights = torch.randn(1, 8, seq_len, seq_len)
        intent_vectors = torch.randn(1, seq_len, 64)
        
        return 1 if has_causal else 0, attention_weights, intent_vectors
    
    def _simulate_reflection(self, reasoning_chain: List[str]) -> Tuple[int, str]:
        """模拟反思过程"""
        # 简化：随机选择一个位置作为错误位置
        error_idx = np.random.randint(0, len(reasoning_chain))
        
        # 生成修正建议
        if self.reflection_engine:
            reflection_result = self.reflection_engine.analyze(
                reasoning_chain, error_idx
            )
            return error_idx, reflection_result.get('correction', '已修正')
        
        return error_idx, '修正后的步骤'
    
    def _execute_world_instruction(self, instruction: str) -> str:
        """模拟世界模型指令执行"""
        direction_keywords = {
            'left': ['左', '向左'],
            'right': ['右', '向右'],
            'up': ['上', '向上', '升高'],
            'down': ['下', '向下', '降低']
        }
        
        for direction, keywords in direction_keywords.items():
            if any(kw in instruction for kw in keywords):
                return direction
        
        return 'neutral'
    
    def _get_cognitive_state(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取认知状态"""
        # 模拟认知状态和语义向量
        cognitive_state = torch.randn(3)  # energy, entropy, attention
        semantic_vector = torch.randn(512)
        
        return cognitive_state, semantic_vector
    
    def run_all_validations(self) -> List[ValidationResult]:
        """运行所有验证"""
        dataset = ValidationDataset()
        results = []
        
        print("=" * 70)
        print("🧪 四头注意力 + 反思算法验证")
        print("=" * 70)
        
        # 语言理解验证
        print("\n📝 1. 语言理解验证...")
        lang_data = dataset.get_dataset(ValidationTaskType.LANGUAGE_UNDERSTANDING)
        result = self.validate_language_understanding(lang_data)
        results.append(result)
        print(f"   准确率: {result.value:.2%}")
        
        # 因果推理验证
        print("\n🔗 2. 因果推理验证...")
        causal_data = dataset.get_dataset(ValidationTaskType.CAUSAL_REASONING)
        result = self.validate_causal_reasoning(causal_data)
        results.append(result)
        print(f"   准确率: {result.value:.2%}")
        print(f"   意图一致性: {result.metadata.get('intent_consistency', 0):.2%}")
        
        # 错误恢复验证
        print("\n🔧 3. 错误自愈验证...")
        error_data = dataset.get_dataset(ValidationTaskType.ERROR_RECOVERY)
        result = self.validate_error_recovery(error_data)
        results.append(result)
        print(f"   恢复率: {result.value:.2%}")
        print(f"   定位准确率: {result.metadata.get('location_accuracy', 0):.2%}")
        
        # 世界模型指令验证
        print("\n🌍 4. 世界模型指令验证...")
        world_data = dataset.get_dataset(ValidationTaskType.WORLD_INSTRUCTION)
        result = self.validate_world_instruction(world_data)
        results.append(result)
        print(f"   指令准确率: {result.value:.2%}")
        
        # 认知-语言对齐验证
        print("\n🧠 5. 认知-语言对齐验证...")
        text_pairs = [
            ('今天天气很好', '阳光明媚'),
            ('价格很高', '性价比低'),
            ('服务态度好', '体验不错')
        ]
        result = self.validate_cognitive_alignment(text_pairs)
        results.append(result)
        print(f"   对齐度: {result.value:.2%}")
        
        self.results = results
        return results
    
    def generate_report(self) -> str:
        """生成验证报告"""
        report = []
        report.append("=" * 70)
        report.append("📊 四头注意力 + 反思算法 验证报告")
        report.append("=" * 70)
        
        for result in self.results:
            report.append(f"\n【{result.task_type.value}】")
            report.append(f"  指标: {result.metric_name}")
            report.append(f"  结果: {result.value:.4f}")
            
            if result.metadata:
                report.append("  元数据:")
                for key, value in result.metadata.items():
                    if isinstance(value, float):
                        report.append(f"    - {key}: {value:.4f}")
                    else:
                        report.append(f"    - {key}: {value}")
        
        report.append("\n" + "=" * 70)
        report.append("✅ 验证完成")
        report.append("=" * 70)
        
        return "\n".join(report)
    
    def save_results(self, path: str = None):
        """保存验证结果"""
        if path is None:
            path = resolve_rel("logs_output_dir") + "/validation_results.json"
        results_data = []
        for result in self.results:
            results_data.append({
                'task_type': result.task_type.value,
                'metric_name': result.metric_name,
                'value': float(result.value),
                'baseline_values': {k: float(v) for k, v in result.baseline_values.items()},
                'metadata': {k: float(v) if isinstance(v, (int, float)) else v 
                           for k, v in result.metadata.items()}
            })
        
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, ensure_ascii=False, indent=2)
        
        print(f"✅ 验证结果已保存到: {path}")


# ==================== 使用示例 ====================
if __name__ == "__main__":
    print("=" * 70)
    print("🧪 四头注意力 + 反思算法验证框架")
    print("=" * 70)
    
    # 创建模拟模型（实际使用时替换为真实模型）
    # [占位状态: deprecated] 零引用废弃登记（治理收尾 2026-08-05，用户拍板登记不删；删除清单见 治理收尾专项方案.md）
    class MockFourHeadModel:
        pass
    
    model = MockFourHeadModel()
    
    # 创建验证器
    validator = FourHeadAttentionValidator(model)
    
    # 运行验证
    results = validator.run_all_validations()
    
    # 生成报告
    report = validator.generate_report()
    print(report)
    
    # 保存结果
    validator.save_results()
    
    print("\n✅ 验证框架演示完成")
