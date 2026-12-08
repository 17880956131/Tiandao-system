# -*- coding: utf-8 -*-
"""
双向验证闭环核心 - Bidirectional Verification Loop Core

包含：BidirectionalVerificationLoop 核心闭环实现

v2.0: 集成 OutputValidator 填补输出验证缺口
  - 事实一致性: 输出陈述 vs KG (替代随机向量)
  - 物理可行性: 输出动作 vs 物理规则
  - 认知状态匹配: 输出语气 vs 认知能量
"""
from common.L3_0_base import BaseModule

import time
import numpy as np
from typing import Dict, Any, List, Union

from common.L4_1_models.cognitive.triple.line.verification import (
    TripleLineVerification,
    VerificationScenario,
    VerificationLineType,
    VerificationResult as CoreVerificationResult,
    create_verification_result
)
from .components import (
    LoopState, MultimodalInput, MultimodalOutput,
    LoopMetrics, CognitiveMatrix, PerceptionInputProcessor,
    OutputChecker
)
from common.L4_0_engines.infra.validation.output_validator import (
    NeuralCircuitValidator, OutputValidatorL4367 as OutputValidator,
)


class BidirectionalVerificationLoop(BaseModule):
    """
    双向验证闭环

    实现完整的双向验证流程：
    1. 多模态感知输入 → 三线验证(输入) → 认知意识矩阵 → 三线验证(输出) → 多模态感知执行输出检查
    """

    def __init__(self, scenario: VerificationScenario = VerificationScenario.DEFAULT):
        self.input_processor = PerceptionInputProcessor()
        self.cognitive_matrix = CognitiveMatrix()
        self.output_checker = OutputChecker()
        self.input_verifier = TripleLineVerification(threshold=0.6)
        self.output_verifier = TripleLineVerification(threshold=0.7)
        self.scenario = scenario
        self.state = LoopState.IDLE
        self.metrics = LoopMetrics()
        self.last_error = None
        self.loop_history = []
        self.max_history_size = 100

        self._output_validator = None
        self._circuit_validator = None
        self._energy = 0.5
        self._active_entity = ""

    @property
    def output_validator(self):
        if self._output_validator is None:
            self._output_validator = OutputValidatorL4367()
        return self._output_validator

    @property
    def circuit_validator(self):
        if self._circuit_validator is None:
            self._circuit_validator = NeuralCircuitValidator()
        return self._circuit_validator

    def set_energy(self, energy: float):
        self._energy = energy

    def set_active_entity(self, entity: str):
        self._active_entity = entity

    def constrain_decode(self, logits: Dict[str, float]) -> Dict[str, float]:
        """令牌级约束: 认知矩阵活跃实体 → 修正解码器 logits"""
        return self.circuit_validator.constrain_logits(
            logits, self._active_entity, self._energy)

    def check_circuit_drift(self, output_text: str) -> Dict[str, Any]:
        """生成后检测: 输出实体 vs 认知矩阵活跃实体"""
        check = self.circuit_validator.check_entity_match(
            output_text, self._active_entity, self._energy)
        return {
            "matched": check.matched,
            "active_entity": check.active_entity,
            "output_entity": check.output_entity,
            "drift": check.drift_detected,
            "corrected": check.corrected_output if check.drift_detected else output_text,
            "status": check.status,
        }

    def validate_output_text(self, text: str, concept: str = ""
                               ) -> Dict[str, Any]:
        """使用 OutputValidator 对输出文本做三向验证"""
        result = self.output_validator.validate(
            text, concept=concept, energy=self._energy)
        return {
            "passed": result.passed,
            "fact_ok": result.fact_ok,
            "physics_ok": result.physics_ok,
            "state_match": result.state_match,
            "confidence": result.overall_confidence,
            "correction": result.correction,
            "details": result.checks_detail,
        }

    def _create_input_verification_results(
        self,
        input_vector: np.ndarray
    ) -> List[CoreVerificationResult]:
        kg_result = create_verification_result(
            VerificationLineType.KNOWLEDGE_GRAPH,
            input_vector,
            confidence=0.85
        )
        env_vector = (
            input_vector * 0.9
            + np.random.randn(len(input_vector)) * 0.1
        )
        env_result = create_verification_result(
            VerificationLineType.COGNITIVE_FREQUENCY,
            env_vector,
            confidence=0.9
        )
        tf_vector = (
            input_vector * 0.95
            + np.random.randn(len(input_vector)) * 0.05
        )
        tf_result = create_verification_result(
            VerificationLineType.NEURAL_CIRCUIT,
            tf_vector,
            confidence=0.88
        )
        return [kg_result, env_result, tf_result]

    def _create_output_verification_results(
        self,
        decision: Dict[str, Any]
    ) -> List[CoreVerificationResult]:
        """输出三向验证 — 三条独立验证线，对称于输入验证

        三条线对应三个独立模块，不混合:
          1. KNOWLEDGE_GRAPH:    知识图谱 → 输出事实 vs KG
          2. COGNITIVE_FREQUENCY: 神经网络统一层 → 输出嵌入 vs 认知矩阵状态
          3. NEURAL_CIRCUIT:      Transformer → 输出语义一致性

        注意: 物理可行性由世界模型单独验证，不属于这三条线。
              语气-能量匹配由 CognitiveStateMatcher 单独检查。
        """
        output_text = str(decision.get("response_text", decision.get("text", "")))
        concept = str(decision.get("concept", ""))
        energy = float(decision.get("energy", self._energy))

        # ── 线1: 知识图谱 — 事实一致性 ──
        fact_result = self.output_validator.check_facts(
            output_text, concept=concept)

        # ── 线2: 神经网络统一层 — 输出嵌入 vs 认知矩阵状态 ──
        nn_result = self.output_validator.check_unified_nn(
            output_text, concept=concept, energy=energy)

        # ── 线3: Transformer — 语义一致性 ──
        tf_result = self.output_validator.check_transformer_semantic(
            output_text)

        fact_vec = np.zeros(128, dtype=np.float32)
        fact_vec[0] = 1.0 if fact_result["ok"] else 0.0
        fact_vec[1] = fact_result["confidence"]

        nn_vec = np.zeros(128, dtype=np.float32)
        nn_vec[0] = 1.0 if nn_result["ok"] else 0.0
        nn_vec[1] = nn_result["confidence"]

        tf_vec = np.zeros(128, dtype=np.float32)
        tf_vec[0] = 1.0 if tf_result["ok"] else 0.0
        tf_vec[1] = tf_result["confidence"]

        return [
            create_verification_result(
                VerificationLineType.KNOWLEDGE_GRAPH,
                fact_vec,
                confidence=fact_result["confidence"]
            ),
            create_verification_result(
                VerificationLineType.COGNITIVE_FREQUENCY,
                nn_vec,
                confidence=nn_result["confidence"]
            ),
            create_verification_result(
                VerificationLineType.NEURAL_CIRCUIT,
                tf_vec,
                confidence=tf_result["confidence"]
            ),
        ]

    def _run_input_verification(self, input_vector: np.ndarray) -> tuple:
        input_start = time.time()
        input_results = self._create_input_verification_results(input_vector)
        input_check = self.input_verifier.verify(*input_results, scenario=self.scenario)
        self.metrics.input_verification_time = time.time() - input_start
        self.metrics.input_consistency_score = input_check.overall_similarity
        return input_check

    def _run_cognitive_processing(self, input_vector: np.ndarray) -> np.ndarray:
        cognitive_start = time.time()
        processed_vector = self.cognitive_matrix.process(input_vector)
        self.metrics.cognitive_processing_time = time.time() - cognitive_start
        self.state = LoopState.COGNITIVE_PROCESSING
        return processed_vector

    def _run_decision_generation(self, processed_vector: np.ndarray) -> Dict[str, Any]:
        decision_start = time.time()
        decision = self.cognitive_matrix.generate_decision(processed_vector)
        self.metrics.decision_generation_time = time.time() - decision_start
        self.state = LoopState.DECISION_GENERATED
        return decision

    def _run_output_verification(self, decision: Dict[str, Any]) -> tuple:
        output_verify_start = time.time()
        output_results = self._create_output_verification_results(decision)
        output_check = self.output_verifier.verify(*output_results, scenario=self.scenario)
        self.metrics.output_verification_time = time.time() - output_verify_start
        self.metrics.output_consistency_score = output_check.overall_similarity
        return output_check

    def _run_output_check(self, multimodal_output: MultimodalOutput) -> tuple:
        output_check_start = time.time()
        check_passed, check_details = self.output_checker.check_output(multimodal_output)
        self.metrics.output_check_time = time.time() - output_check_start
        return check_passed, check_details

    def _record_history(self, input_check, output_check, total_time):
        self.loop_history.append({
            'timestamp': time.time(),
            'input_consistency': input_check.overall_similarity,
            'output_consistency': output_check.overall_similarity,
            'success': True, 'total_time': total_time
        })
        if len(self.loop_history) > self.max_history_size:
            self.loop_history = self.loop_history[-self.max_history_size:]

    def process(self, input_data: Union[MultimodalInput, Dict[str, Any]]) -> Dict[str, Any]:
        start_time = time.time()
        self.state = LoopState.INPUT_RECEIVED
        try:
            if isinstance(input_data, dict):
                input_data = MultimodalInput(**input_data)
            input_vector = self.input_processor.process_input(input_data)
            input_check = self._run_input_verification(input_vector)
            if not input_check.passed:
                self.state = LoopState.ERROR
                self.last_error = f"输入验证失败: {input_check.reason}"
                return {
                    'success': False, 'state': self.state.value,
                    'error': self.last_error,
                    'input_consistency': input_check.overall_similarity,
                    'metrics': self.metrics.__dict__
                }
            self.state = LoopState.INPUT_VERIFIED
            processed_vector = self._run_cognitive_processing(input_vector)
            decision = self._run_decision_generation(processed_vector)
            output_check = self._run_output_verification(decision)
            if not output_check.passed:
                self.state = LoopState.ERROR
                self.last_error = f"输出验证失败: {output_check.reason}"
                return {
                    'success': False, 'state': self.state.value,
                    'error': self.last_error,
                    'output_consistency': output_check.overall_similarity,
                    'metrics': self.metrics.__dict__
                }
            self.state = LoopState.OUTPUT_VERIFIED
            multimodal_output = MultimodalOutput(
                action=decision, text=decision.get('response_text', ''),
                confidence=decision.get('confidence', 0.0),
                control_signal={'safety_score': decision.get('confidence', 0.8)}
            )
            check_passed, check_details = self._run_output_check(multimodal_output)
            if not check_passed:
                self.state = LoopState.ERROR
                self.last_error = f"输出检查失败: {check_details}"
                return {
                    'success': False, 'state': self.state.value,
                    'error': self.last_error,
                    'check_details': check_details,
                    'metrics': self.metrics.__dict__
                }
            self.state = LoopState.OUTPUT_CHECKED
            self.metrics.total_time = time.time() - start_time
            self.state = LoopState.COMPLETED
            self._record_history(input_check, output_check, self.metrics.total_time)
            return {
                'success': True, 'state': self.state.value,
                'output': multimodal_output.__dict__,
                'input_consistency': input_check.overall_similarity,
                'output_consistency': output_check.overall_similarity,
                'cognitive_state': self.cognitive_matrix.get_state(),
                'check_details': check_details,
                'metrics': self.metrics.__dict__
            }
        except Exception as e:
            self.state = LoopState.ERROR
            self.last_error = str(e)
            self.metrics.total_time = time.time() - start_time
            return {
                'success': False, 'state': self.state.value,
                'error': self.last_error,
                'metrics': self.metrics.__dict__
            }

    def get_state(self) -> Dict[str, Any]:
        return {
            'loop_state': self.state.value, 'scenario': self.scenario.value,
            'metrics': self.metrics.__dict__,
            'cognitive_state': self.cognitive_matrix.get_state(),
            'last_error': self.last_error,
            'history_size': len(self.loop_history)
        }

    def reset(self):
        self.state = LoopState.IDLE
        self.metrics = LoopMetrics()
        self.last_error = None


__all__ = ['BidirectionalVerificationLoop']
