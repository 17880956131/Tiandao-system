# -*- coding: utf-8 -*-
"""
三线并行验证机制 - 与现有认知系统的整合模块

将三线验证(知识图谱,环境感知,Transformer预测)与现有的回光立镜递归认知模型整合.
整合后使用 TripleLineVerification 作为核心验证器.
"""

from __future__ import annotations

import time
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, field
from enum import Enum
import numpy as np

try:
    from common.L4_1_models.cognitive.triple.line.verification import (
        VerificationLineType as CoreVerificationLineType
    )
except ImportError:
    CoreVerificationLineType = str

from common.L3_0_base.cognitive.core import BaseCognitiveCore


class VerificationCognitiveState:
    """递归认知流程兼容的 VerificationCognitiveState 占位类

    注：recursive_cognition_states.py 实际定义的是 RecursiveCognitiveState，
    本模块对外保留 VerificationCognitiveState 名称作为接口契约。
    """
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


# 尝试导入递归认知模块（可能不存在，作为可选依赖）
# 顶层 try/except 容错降级：保证 verification_integration 模块整体可导入，
# 即使递归认知子模块损坏也不影响三线验证机制的核心功能。

class CognitiveProcessStateFallback(Enum):
    UNDERSTANDING = "understanding"
    CONTRADICTION_CHECK = "contradiction_check"
    SELF_CORRECTION = "self_correction"

try:
    from ..recursive_cognition.cores import MetaCore, CognitiveCore
    from ..recursive_cognition.memory import MemorySystem
except ImportError:
    CognitiveCore = BaseCognitiveCore
    MetaCore = BaseCognitiveCore
    from common.L3_0_base.base.entity.memory_system import BaseMemorySystem as MemorySystem


# 使用导入的验证线类型作为本地别名
VerificationLineType = CoreVerificationLineType


from common.L1_0_definitions.types.verification_types import VerificationResult


from common.L1_0_definitions.types.verification_types import ConsistencyCheck


def create_verification_result(line_type: VerificationLineType,
                               data: Union[np.ndarray, Dict[str, Any]],
                               confidence: float = 0.8,
                               metadata: Optional[Dict[str, Any]] = None) -> VerificationResult:
    """创建验证结果(辅助函数)"""
    if isinstance(data, dict):
        vector_data = _data_to_vector(data)
    else:
        vector_data = data

    target_dim = 128
    if len(vector_data) > target_dim:
        vector_data = vector_data[:target_dim]
    elif len(vector_data) < target_dim:
        vector_data = np.pad(vector_data, (0, target_dim - len(vector_data)))

    return VerificationResult(
        line_type=line_type,
        result_vector=vector_data,
        confidence=confidence,
        metadata=metadata or {}
    )


def _data_to_vector(data: Dict[str, Any]) -> np.ndarray:
    """将数据字典转换为向量表示"""
    vector_size = 128
    vector = np.zeros(vector_size, dtype=np.float32)
    idx = 0
    for key, value in data.items():
        if isinstance(value, (int, float)) and idx < vector_size:
            vector[idx] = float(value)
            idx += 1
        elif isinstance(value, str) and idx < vector_size:
            hash_val = hash(value) % 1000 / 1000.0
            vector[idx] = hash_val
            idx += 1
        elif isinstance(value, bool) and idx < vector_size:
            vector[idx] = 1.0 if value else 0.0
            idx += 1
    return vector


class VerificationIntegrationMode(str, Enum):
    """验证整合模式"""
    PARALLEL = "PARALLEL"
    SEQUENTIAL = "SEQUENTIAL"
    HYBRID = "HYBRID"


@dataclass
class IntegratedVerificationResult:
    """整合的验证结果"""
    consistency_check: ConsistencyCheck
    cognitive_state: VerificationCognitiveState
    verification_time_ms: float
    recommendations: List[str] = None


class VerificationIntegrator:
    """
    三线验证机制与现有认知系统的整合器

    核心功能:
    1. 将三线验证结果映射到认知状态
    2. 在认知的关键阶段进行一致性检查
    3. 根据验证结果调整认知流程
    4. 提供自修复和学习机制

    使用 core.architecture.three_way_verifier.ThreeWayVerifier 作为核心验证器
    """

    def __init__(self, mode: VerificationIntegrationMode = VerificationIntegrationMode.HYBRID):
        # [修复 2026-08-17] 原引用 core.architecture.three_way_verifier.ThreeWayVerifier
        # 该类不存在（死引用，构造必失败）→ 替换为实际的三线验证器 TripleLineVerification
        # （triple.line.verification），其 verify(*results) 返回 ConsistencyCheck。
        try:
            from common.L4_1_models.cognitive.triple.line.verification import (
                TripleLineVerification,
            )
            self.verifier = TripleLineVerification(threshold=0.5)
        except Exception as e:  # noqa: BLE001 — L8：三线验证器不可用降级 None
            self.verifier = None
            self._verifier_error = f"{type(e).__name__}: {e}"
        self.mode = mode
        self.verification_history = []
        self.learning_enabled = True
        self._kg_encoder = getattr(self.verifier, "kg_encoder", None)
        self._tf_encoder = getattr(self.verifier, "cf_encoder", None)
        self._nn_encoder = getattr(self.verifier, "nc_encoder", None)
        self.integration_stats = {
            'total_verifications': 0,
            'passed_verifications': 0,
            'failed_verifications': 0,
            'inconsistencies_detected': 0,

            'corrections_made': 0
        }

    def integrate_with_cognition(self,
                                 cognitive_state: VerificationCognitiveState,
                                 knowledge_graph_data: Dict[str, Any],
                                 perception_data: Dict[str, Any],
                                 prediction_data: Dict[str, Any],
                                 scenario: str = 'default') -> IntegratedVerificationResult:
        """
        将三线验证与认知过程整合

        使用 ThreeWayVerifier 进行三线独立编码和一致性验证

        Args:
            cognitive_state: 当前认知状态
            knowledge_graph_data: 知识图谱数据(对应知识图谱基线)
            perception_data: 感知数据(对应环境感知映射)
            prediction_data: 预测数据(对应Transformer预测)
            scenario: 场景类型(医疗,自动驾驶等) - ThreeWayVerifier暂不使用

        Returns:
            整合的验证结果
        """
        start_time = time.time()

        # 将输入数据转换为向量并合并
        kg_vector = self._data_to_vector(knowledge_graph_data)
        perception_vector = self._data_to_vector(perception_data)
        prediction_vector = self._data_to_vector(prediction_data)

        # 合并三线向量作为综合特征
        combined_vector = np.concatenate([
            kg_vector[:42],
            perception_vector[:42],
            prediction_vector[:44]
        ])  # 总计128维

        # 提取hint用于知识图谱编码器
        hint = knowledge_graph_data.get('category', perception_data.get('object', ''))

        # 执行三线验证（TripleLineVerification.verify 接收 3 条 VerificationResult）
        if self.verifier is None:
            core_result = None
        else:
            from common.L1_0_definitions.types.verification_types import (
                VerificationLineType, VerificationResult as TVResult,
            )
            kg_res = TVResult(line_type=VerificationLineType.KNOWLEDGE_GRAPH,
                              result_vector=kg_vector, confidence=0.85)
            freq_res = TVResult(line_type=VerificationLineType.COGNITIVE_FREQUENCY,
                                result_vector=perception_vector, confidence=0.80)
            nc_res = TVResult(line_type=VerificationLineType.NEURAL_CIRCUIT,
                              result_vector=prediction_vector, confidence=0.80)
            core_result = self.verifier.verify(kg_res, freq_res, nc_res)

        # 转换为核心验证结果格式
        consistency_check = ConsistencyCheck(
            passed=bool(core_result.passed) if core_result else False,
            overall_similarity=core_result.overall_similarity if core_result else 0.0,
            line_similarities=core_result.line_similarities if core_result else {},
            contradictions=(core_result.contradictions or []) if core_result else [],
            suggested_weights=(core_result.suggested_weights or {}) if core_result else {},
            vote=core_result.vote if core_result else "ERROR",
            reason=(core_result.reason or "") if core_result else "三线验证器不可用"
        )

        # 更新统计
        self.integration_stats['total_verifications'] += 1
        if consistency_check.passed:
            self.integration_stats['passed_verifications'] += 1
        else:
            self.integration_stats['failed_verifications'] += 1

        if consistency_check.contradictions:
            self.integration_stats['inconsistencies_detected'] += len(
                consistency_check.contradictions)

        # 生成建议
        recommendations = self._generate_recommendations(
            consistency_check, cognitive_state)

        # 计算验证时间
        verification_time_ms = (time.time() - start_time) * 1000

        # 保存历史
        self.verification_history.append({
            'timestamp': time.time(),
            'scenario': scenario,
            'consistency_check': consistency_check,
            'cognitive_state': cognitive_state,
            'recommendations': recommendations
        })

        # 如果启用了学习且验证失败,触发对齐训练
        if self.learning_enabled and not consistency_check.passed:
            self._learn_from_inconsistency(combined_vector, hint)

        return IntegratedVerificationResult(
            consistency_check=consistency_check,
            cognitive_state=cognitive_state,
            verification_time_ms=verification_time_ms,
            recommendations=recommendations
        )

    def _create_verification_result(self,
                                    line_type: VerificationLineType,
                                    data: Dict[str, Any],
                                    confidence: float = 0.8,
                                    metadata: Dict[str, Any] = None) -> VerificationResult:
        """创建验证结果(内部辅助)"""
        # 将数据转换为向量
        vector_data = self._data_to_vector(data)
        return create_verification_result(line_type, vector_data, confidence, metadata)

    def _data_to_vector(self, data: Dict[str, Any]) -> np.ndarray:
        """将数据字典转换为向量表示"""
        # 简单实现:将数值字段提取为向量,其他编码为哈希值
        vector_size = 128
        vector = np.zeros(vector_size, dtype=np.float32)

        # 处理数值字段
        idx = 0
        for key, value in data.items():
            if isinstance(value, (int, float)) and idx < vector_size:
                vector[idx] = float(value)
                idx += 1
            elif isinstance(value, str) and idx < vector_size:
                # 简单字符串哈希
                hash_val = hash(value) % 1000 / 1000.0
                vector[idx] = hash_val
                idx += 1
            elif isinstance(value, bool) and idx < vector_size:
                vector[idx] = 1.0 if value else 0.0
                idx += 1

        return vector

    def _generate_recommendations(self,
                                  consistency_check: ConsistencyCheck,
                                  cognitive_state: VerificationCognitiveState) -> List[str]:
        """根据验证结果生成建议"""
        recommendations = []

        if not consistency_check.passed:
            recommendations.append(
                f"验证失败,总体一致性: {consistency_check.overall_similarity:.2f}"
            )

        for contradiction in consistency_check.contradictions:
            recommendations.append(f"检测到不一致: {contradiction}")

            # 根据矛盾类型生成具体建议
            if "知识图谱" in contradiction:
                recommendations.append("建议:更新或验证知识图谱数据")
            elif "环境感知" in contradiction:
                recommendations.append("建议:检查传感器状态或重新校准")
            elif "Transformer" in contradiction:
                recommendations.append("建议:考虑重新训练或调整预测参数")

        if consistency_check.suggested_weights:
            recommendations.append(
                f"建议的验证权重: {consistency_check.suggested_weights}")

        return recommendations

    def _learn_from_inconsistency(self, feature_vector: np.ndarray, hint: Optional[str]):
        """从不一致性中学习 - 调用ThreeWayVerifier的对齐训练"""
        self.integration_stats['corrections_made'] += 1
        # 调用ThreeWayVerifier的对齐训练
        if hint:
            self.verifier.align(hint, feature_vector)

    def align_verification(self, concept_name: str, feature_vector: np.ndarray):
        """手动触发三线对齐训练

        Args:
            concept_name: 概念名称
            feature_vector: 特征向量
        """
        self.verifier.align(concept_name, feature_vector)

    def get_integration_stats(self) -> Dict[str, Any]:
        """获取整合统计信息"""
        stats = self.integration_stats.copy()

        # 计算比率
        if stats['total_verifications'] > 0:
            stats['pass_rate'] = stats['passed_verifications'] / \
                stats['total_verifications']

        return stats

    def adjust_cognition_flow(self,
                              verification_result: IntegratedVerificationResult,
                              cognitive_core: CognitiveCore,
                              cognitive_state: VerificationCognitiveState) -> VerificationCognitiveState:
        """
        根据验证结果调整认知流程

        Args:
            verification_result: 整合的验证结果
            cognitive_core: 认知核心
            cognitive_state: 当前认知状态

        Returns:
            调整后的认知状态
        """
        try:
            from common.L4_1_models.cognitive.recursive.cognition.states import CognitiveProcessState
        except ImportError:
            CognitiveProcessState = CognitiveProcessStateFallback
        # 如果验证失败,切换到矛盾检查和自我修正状态
        if not verification_result.consistency_check.passed:
            if verification_result.consistency_check.contradictions:
                cognitive_state.process_state = CognitiveProcessState.CONTRADICTION_CHECK
                cognitive_state.contradictions.extend(
                    verification_result.consistency_check.contradictions)

                # 触发自我修正
                cognitive_state.process_state = CognitiveProcessState.SELF_CORRECTION

        return cognitive_state


def create_integrated_cognition_system():
    """
    创建整合了三线验证机制的认知系统

    Returns:
        包含验证器的完整认知系统
    """
    integrator = VerificationIntegrator(VerificationIntegrationMode.HYBRID)
    meta_core = MetaCore()
    cognitive_core = CognitiveCore()
    memory_system = MemorySystem()

    return {
        'verification_integrator': integrator,
        'meta_core': meta_core,
        'cognitive_core': cognitive_core,
        'memory_system': memory_system
    }


if __name__ == "__main__":
    print("=" * 60)
    print("三线验证机制与认知系统整合测试")
    print("=" * 60)

    try:
        from common.L4_1_models.cognitive.recursive.cognition.states import CognitiveProcessState
    except ImportError:
        CognitiveProcessState = CognitiveProcessStateFallback

    # 创建整合系统
    system = create_integrated_cognition_system()
    integrator = system['verification_integrator']

    # 创建测试认知状态
    cognitive_state = VerificationCognitiveState(
        process_state=CognitiveProcessState.UNDERSTANDING,
        understanding={'category': 'object', 'confidence': 0.8}
    )

    # 测试数据
    print("\n[测试1] 高度一致的情况")
    kg_data = {'category': 'apple', 'type': 'fruit',
               'color': 'red', 'validated': True}
    perception_data = {'color': 'red',
                       'shape': 'round', 'sensor_status': 'good'}
    prediction_data = {'category': 'apple',
                       'confidence': 0.9, 'expected_use': 'eating'}

    result = integrator.integrate_with_cognition(
        cognitive_state, kg_data, perception_data, prediction_data, scenario='default'
    )

    print(f"验证时间: {result.verification_time_ms:.2f}ms")
    print(f"总体一致性: {result.consistency_check.overall_similarity:.3f}")
    print(f"是否通过: {'✅ 通过' if result.consistency_check.passed else '❌ 失败'}")

    for rec in result.recommendations:
        print(f"建议: {rec}")

    # 测试不一致情况
    print("\n[测试2] 不一致的情况")
    inconsistent_prediction = {'category': 'banana',
                               'confidence': 0.95, 'expected_use': 'eating'}

    result2 = integrator.integrate_with_cognition(
        cognitive_state, kg_data, perception_data, inconsistent_prediction, scenario='default'
    )

    print(f"总体一致性: {result2.consistency_check.overall_similarity:.3f}")
    print(f"是否通过: {'✅ 通过' if result2.consistency_check.passed else '❌ 失败'}")

    for rec in result2.recommendations:
        print(f"建议: {rec}")

    # 显示统计信息
    print("\n[统计信息]")
    stats = integrator.get_integration_stats()
    print(f"总验证次数: {stats['total_verifications']}")
    print(f"通过率: {stats.get('pass_rate', 0):.1%}")
    print(f"检测到的不一致: {stats['inconsistencies_detected']}")

    print("\n" + "=" * 60)
    print("✅ 整合测试完成!")
    print("=" * 60)
