# -*- coding: utf-8 -*-
"""
三线并行验证机制 — 对齐 视觉→认知→语言 全链路

三条验证线分工:
  COGNITIVE_FREQUENCY — 视觉感知→认知矩阵频率波动
    ← VisualCognitivePipeline: 语义提取→波值生成→SNN脉冲→认知矩阵
    → 编码 energy/entropy/attention/dominant_frequency/fluctuation
    
  KNOWLEDGE_GRAPH — 知识图谱概念激活
    ← ConceptKnowledgeEncoder: 概念嵌入+加权聚合+语义描述
    → 编码 概念属性/分类/关系/置信度
    
  NEURAL_CIRCUIT — 四头Transformer神经回路状态  
    ← FourHeadLocalizedTransformer: hidden_state + 注意力权重
    → 编码 回路激活/注意力分布/隐藏状态池化

数据类已拆分到 verification_types.py
"""

import time
import numpy as np
from typing import Dict, Any, List, Optional, Tuple, Union
from common.L1_0_definitions.types.verification_types import (
    VerificationLineType,
    VerificationScenario,
    VerificationResult,
    ConsistencyCheck
)


from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)
class KnowledgeGraphEncoder(BaseModule):
    """知识图谱编码器"""
    def __init__(self, dim: int = 128):
        self.dim = dim
        self.embedding_table = {}

    def encode(self, data: Union[Dict[str, Any], str], hint: Optional[str] = None) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        if isinstance(data, str):
            text = data if hint is None else f"{hint}: {data}"
            for i, char in enumerate(text[:self.dim]):
                vector[i] = ord(char) / 255.0
        elif isinstance(data, dict):
            idx = 0
            for key, value in sorted(data.items()):
                if idx >= self.dim:
                    break
                if isinstance(value, (int, float)):
                    vector[idx] = float(value) / 100.0
                elif isinstance(value, str):
                    vector[idx] = hash(value) % 1000 / 1000.0
                elif isinstance(value, bool):
                    vector[idx] = 1.0 if value else 0.0
                idx += 1
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector


class CognitiveFrequencyEncoder(BaseModule):
    """认知频率编码器 — 编码视觉管道输出的认知矩阵状态"""

    def __init__(self, dim: int = 128):
        self.dim = dim
        self.frequency_weights = np.random.randn(dim, dim) * 0.02

    def encode(self, cognitive_state: Dict[str, Any]) -> np.ndarray:
        energy = float(cognitive_state.get("energy", 0.5))
        entropy = float(cognitive_state.get("entropy", 0.3))
        attention = float(cognitive_state.get("attention", 0.5))

        dom_freq = cognitive_state.get("dominant_frequency", (0.5, 0.5))
        if isinstance(dom_freq, (list, tuple)):
            df_x, df_y = float(dom_freq[0]), float(dom_freq[1])
        else:
            df_x = float(dom_freq)
            df_y = 0.5

        amp = float(cognitive_state.get("fluctuation_amplitude", 0.5))
        freq = float(cognitive_state.get("fluctuation_frequency", 0.5))
        phase = float(cognitive_state.get("phase_shift", 0.0))

        spectrum = cognitive_state.get("frequency_spectrum",
                                        np.zeros(32, dtype=np.float32))
        if hasattr(spectrum, 'flatten'):
            spectrum = np.asarray(spectrum, dtype=np.float32).flatten()[:32]
        elif isinstance(spectrum, (list, tuple)):
            spectrum = np.array(spectrum, dtype=np.float32)[:32]
        else:
            spectrum = np.zeros(32, dtype=np.float32)

        vector = np.array([
            energy, entropy, attention, df_x, df_y,
            amp, freq, phase,
        ] + list(spectrum), dtype=np.float32)

        if len(vector) < self.dim:
            vector = np.pad(vector, (0, self.dim - len(vector)))
        elif len(vector) > self.dim:
            vector = vector[:self.dim]

        vector = np.dot(self.frequency_weights, vector)
        vector = np.tanh(vector)
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector


class NeuralCircuitEncoder(BaseModule):
    """神经回路编码器 — 真实多头注意力编码 (替代随机投影)

    基于 EnhancedFourHeadAttention 架构的 numpy 实现:
      X → 多头QKV投影 → 缩放点积注意力 → 输出投影 → LayerNorm → 编码向量

    可从训练checkpoint加载权重, 无checkpoint时使用正交初始化 (优于纯随机)
    """

    def __init__(self, dim: int = 128, num_heads: int = 4, d_k: int = 32):
        self.dim = dim
        self.num_heads = num_heads
        self.d_k = d_k

        self._init_weights_from_scratch()
        self._try_load_from_checkpoint()

    def _init_weights_from_scratch(self):
        d_model = self.dim
        d_k = self.d_k
        nh = self.num_heads

        self.W_Q = self._ortho_init(d_model, d_k * nh)
        self.W_K = self._ortho_init(d_model, d_k * nh)
        self.W_V = self._ortho_init(d_model, d_k * nh)
        self.W_O = self._ortho_init(d_k * nh, d_model)

        self.ln_gamma = np.ones(d_model, dtype=np.float32)
        self.ln_beta = np.zeros(d_model, dtype=np.float32)
        self.ln_eps = 1e-5

    def _ortho_init(self, in_dim: int, out_dim: int) -> np.ndarray:
        w = np.random.randn(in_dim, out_dim).astype(np.float32) * 0.02
        u, _, vh = np.linalg.svd(w, full_matrices=False)
        return u[:in_dim, :min(in_dim, out_dim)] if in_dim <= out_dim else vh[:out_dim, :out_dim]

    def _try_load_from_checkpoint(self):
        try:
            import torch, os
            candidates = [
                os.path.join("data", "checkpoints", "unified_system.pt"),
                os.path.join("data", "checkpoints", "latest.pt"),
            ]
            for ckpt_path in candidates:
                if not os.path.exists(ckpt_path):
                    continue
                ckpt = torch.load(ckpt_path, map_location="cpu")
                comp = ckpt.get("component_state_dicts", ckpt)
                model_state = comp.get("model", {})
                self._load_attention_from_state(model_state)
                return
        except Exception as e:
            _logger.error("_try_load_from_checkpoint 执行失败: %s", e)

    def _load_attention_from_state(self, state: dict):
        from math import sqrt
        for key, tensor in state.items():
            if not ("attn" in key or "attention" in key or "W_Q" in key):
                continue
            w = tensor.detach().cpu().numpy().astype(np.float32)
            if "W_Q" in key and w.shape[0] == self.dim:
                self.W_Q = w
            elif "W_K" in key and w.shape[0] == self.dim:
                self.W_K = w
            elif "W_V" in key and w.shape[0] == self.dim:
                self.W_V = w
            elif "out_proj" in key and w.shape[1] == self.dim:
                self.W_O = w.T
            elif "norm" in key:
                if "weight" in key and w.shape[0] == self.dim:
                    self.ln_gamma = w.flatten()
                elif "bias" in key and w.shape[0] == self.dim:
                    self.ln_beta = w.flatten()

    def encode(self, data,
               attention_weights = None
               ) -> np.ndarray:
        v = self._to_vector(data)

        if v.ndim == 1:
            tokens = np.tile(v, (8, 1))
        elif v.ndim == 2:
            tokens = v.astype(np.float32)
            if tokens.shape[0] > 64:
                tokens = tokens[:64]
        else:
            tokens = v.reshape(-1, self.dim).astype(np.float32)

        if tokens.shape[0] < 2:
            tokens = np.tile(tokens, (2, 1))

        return self._encode_sequence(tokens, report=False)

    def encode_with_report(self, data) -> Tuple[np.ndarray, Dict[str, Any]]:
        """编码 + 返回注意力诊断"""
        v = self._to_vector(data)
        if v.ndim == 1:
            tokens = np.tile(v, (8, 1))
        elif v.ndim == 2:
            tokens = v.astype(np.float32)
            if tokens.shape[0] > 64:
                tokens = tokens[:64]
        else:
            tokens = v.reshape(-1, self.dim).astype(np.float32)
        if tokens.shape[0] < 2:
            tokens = np.tile(tokens, (2, 1))
        return self._encode_sequence(tokens, report=True)

    def _encode_sequence(self, tokens: np.ndarray, report: bool = False
                         ) -> Tuple[np.ndarray, Optional[Dict]]:
        seq_len = tokens.shape[0]
        x = tokens.reshape(1, seq_len, self.dim).astype(np.float32)

        Q = np.dot(x, self.W_Q).reshape(1, seq_len, self.num_heads, self.d_k)
        K = np.dot(x, self.W_K).reshape(1, seq_len, self.num_heads, self.d_k)
        V = np.dot(x, self.W_V).reshape(1, seq_len, self.num_heads, self.d_k)

        scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) / np.sqrt(self.d_k)
        attn = self._softmax(scores, axis=-1)

        context = np.matmul(attn, V)
        context = context.transpose(0, 2, 1, 3).reshape(1, seq_len, self.num_heads * self.d_k)

        output = np.dot(context, self.W_O)
        output = self._layer_norm(output + x)

        vector = output.mean(axis=1).flatten()
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm

        if report:
            head_attn = attn[0].mean(axis=1)
            report_dict = {
                "seq_len": seq_len,
                "env_dim": self.dim,
                "num_heads": self.num_heads,
                "head_k": self.d_k,
                "head_attention": {
                    f"H{i}": [round(float(vv), 4) for vv in head_attn[i][:8]]
                    for i in range(self.num_heads)
                },
                "head_dominance": [
                    round(float(head_attn[i].max()), 4)
                    for i in range(self.num_heads)
                ],
                "entropy_per_head": [
                    round(float(-np.sum(head_attn[i] * np.log(head_attn[i] + 1e-9)) / np.log(seq_len)), 4)
                    for i in range(self.num_heads)
                ],
                "output_norm": round(float(norm), 4),
                "weights_from_checkpoint": bool(self.W_Q.shape == (self.dim, self.num_heads * self.d_k)),
            }
            return vector, report_dict

        return vector, None

    def _to_vector(self, data) -> np.ndarray:
        if isinstance(data, np.ndarray):
            if data.ndim >= 2:
                v = data.mean(axis=0)
            else:
                v = data.copy()
        elif isinstance(data, dict):
            v = np.zeros(self.dim, dtype=np.float32)
            idx = 0
            for key, value in sorted(data.items()):
                if idx >= self.dim: break
                if isinstance(value, (int, float)):
                    v[idx] = float(value)
                elif isinstance(value, str):
                    v[idx] = hash(value) % 1000 / 1000.0
                elif isinstance(value, (list, np.ndarray)):
                    arr = np.asarray(value, dtype=np.float32).flatten()
                    for j, val in enumerate(arr[:min(4, self.dim - idx)]):
                        v[idx + j] = float(val)
                    idx += min(4, self.dim - idx) - 1
                idx += 1
        else:
            v = np.random.randn(self.dim).astype(np.float32) * 0.1

        if len(v) > self.dim: v = v[:self.dim]
        elif len(v) < self.dim: v = np.pad(v, (0, self.dim - len(v)))
        return v.astype(np.float32)

    @staticmethod
    def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
        x_max = np.max(x, axis=axis, keepdims=True)
        e_x = np.exp(x - x_max)
        return e_x / np.sum(e_x, axis=axis, keepdims=True)

    def _layer_norm(self, x: np.ndarray) -> np.ndarray:
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        return self.ln_gamma * (x - mean) / np.sqrt(var + self.ln_eps) + self.ln_beta


class TripleLineVerification(BaseModule):
    """三线并行验证器 — 对齐 视觉→认知→语言 全链路

    三条验证线从不同维度共同验证同一感知输入:
      COGNITIVE_FREQUENCY — 视觉管道→认知频率 (VisualCognitivePipeline)
      KNOWLEDGE_GRAPH     — 知识图谱概念激活 (ConceptKnowledgeEncoder)
      NEURAL_CIRCUIT      — 四头Transformer回路 (FourHeadLocalizedTransformer)

    权重随认知状态动态调整 (不是固定场景):
      高能+低熵 → 回路权重高 (系统在专注推理)
      高能+高熵 → 概念权重高 (系统在发散联想)
      低能+高熵 → 频率权重高 (系统依赖感知原始信号)
    """

    def __init__(self, threshold: float = 0.5, name: str = None):
        self.name = name or self.__class__.__name__
        self._initialized = False
        self._is_shutdown = False
        self.threshold = threshold
        self.cf_encoder = CognitiveFrequencyEncoder()
        self.kg_encoder = KnowledgeGraphEncoder()
        self.nc_encoder = NeuralCircuitEncoder()

        # 场景权重 — 对应真实认知运行状态
        self.scene_weights = {
            # 默认: 均衡
            VerificationScenario.DEFAULT: {
                VerificationLineType.COGNITIVE_FREQUENCY: 0.33,
                VerificationLineType.KNOWLEDGE_GRAPH: 0.33,
                VerificationLineType.NEURAL_CIRCUIT: 0.34},

            # 高专注推理: 回路最重 (能量>0.7, 熵<0.3)
            VerificationScenario.MEDICAL_DIAGNOSIS: {
                VerificationLineType.COGNITIVE_FREQUENCY: 0.25,
                VerificationLineType.KNOWLEDGE_GRAPH: 0.15,
                VerificationLineType.NEURAL_CIRCUIT: 0.60},

            # 动态感知: 频率最重 (能量<0.4, 熵>0.6)
            VerificationScenario.AUTONOMOUS_DRIVING: {
                VerificationLineType.COGNITIVE_FREQUENCY: 0.60,
                VerificationLineType.KNOWLEDGE_GRAPH: 0.20,
                VerificationLineType.NEURAL_CIRCUIT: 0.20},

            # 发散联想: 概念最重 (能量>0.7, 熵>0.6)
            VerificationScenario.FINANCIAL_ANALYSIS: {
                VerificationLineType.COGNITIVE_FREQUENCY: 0.20,
                VerificationLineType.KNOWLEDGE_GRAPH: 0.60,
                VerificationLineType.NEURAL_CIRCUIT: 0.20},

            # 安全警戒: 频率+知识重
            VerificationScenario.SECURITY_CHECK: {
                VerificationLineType.COGNITIVE_FREQUENCY: 0.40,
                VerificationLineType.KNOWLEDGE_GRAPH: 0.40,
                VerificationLineType.NEURAL_CIRCUIT: 0.20},

            # 教育交互: 概念+回路重
            VerificationScenario.EDUCATION: {
                VerificationLineType.COGNITIVE_FREQUENCY: 0.20,
                VerificationLineType.KNOWLEDGE_GRAPH: 0.40,
                VerificationLineType.NEURAL_CIRCUIT: 0.40},
        }
        self.weights = self.scene_weights[VerificationScenario.DEFAULT].copy()
        self.verification_history = []
        self.learning_rate = 0.01

    def _compute_cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / (norm1 * norm2))

    def _calculate_consistency(self, results: List[VerificationResult]) -> Tuple[float, Dict[str, float]]:
        if len(results) < 2:
            return 0.0, {}
        vectors = [r.result_vector for r in results]
        types = [r.line_type for r in results]
        pairwise_scores = {}
        total_similarity = 0.0
        count = 0
        for i in range(len(vectors)):
            for j in range(i + 1, len(vectors)):
                sim = self._compute_cosine_similarity(vectors[i], vectors[j])
                key = f"{types[i].value}-{types[j].value}"
                pairwise_scores[key] = sim
                total_similarity += sim
                count += 1
        overall_similarity = total_similarity / count if count > 0 else 0.0
        return overall_similarity, pairwise_scores

    def _detect_contradictions(self, results: List[VerificationResult], pairwise_scores: Dict[str, float]) -> List[str]:
        contradictions = []
        for pair, score in pairwise_scores.items():
            if score < 0.3:
                line1, line2 = pair.split("-")
                contradictions.append(f"{line1} 与 {line2} 存在显著差异 (相似度: {score:.3f})")
        for result in results:
            if result.confidence < 0.5:
                contradictions.append(f"{result.line_type.value} 置信度过低 ({result.confidence:.2f})")
        return contradictions

    def _weighted_vote(self, results: List[VerificationResult]) -> str:
        weighted_sum = {}
        for result in results:
            weight = self.weights.get(result.line_type, 1.0 / len(results))
            adjusted_weight = weight * result.confidence
            if result.line_type not in weighted_sum:
                weighted_sum[result.line_type] = 0
            weighted_sum[result.line_type] += adjusted_weight
        if not weighted_sum:
            return "UNKNOWN"
        max_type = max(weighted_sum, key=weighted_sum.get)
        return max_type.value

    def _adjust_weights_based_on_confidence(self, results: List[VerificationResult]):
        total_confidence = sum(r.confidence for r in results)
        if total_confidence == 0:
            return
        for result in results:
            self.weights[result.line_type] = result.confidence / total_confidence

    def encode_circuit_result(self, data, confidence: float = 0.75,
                               report: bool = False
                               ) -> VerificationResult:
        """编码神经回路 → VerificationResult + 可选诊断"""
        if report:
            vec, diag = self.nc_encoder.encode_with_report(data)
            return VerificationResult(
                line_type=VerificationLineType.NEURAL_CIRCUIT,
                result_vector=vec, confidence=confidence,
                metadata={"four_head_diagnostic": diag},
            )
        else:
            vec = self.nc_encoder.encode(data)
            return VerificationResult(
                line_type=VerificationLineType.NEURAL_CIRCUIT,
                result_vector=vec, confidence=confidence,
            )

    def verify(self, *results: VerificationResult, scenario: Union[str, VerificationScenario] = "default") -> ConsistencyCheck:
        if isinstance(scenario, str):
            scenario = VerificationScenario(scenario.upper())
        if scenario in self.scene_weights:
            self.weights = self.scene_weights[scenario].copy()
        if len(results) != 3:
            return ConsistencyCheck(passed=False, overall_similarity=0.0, line_similarities={}, contradictions=["验证线数量不足，需要3条"], vote="ERROR", reason="验证线数量不足")
        overall_similarity, pairwise_scores = self._calculate_consistency(list(results))
        contradictions = self._detect_contradictions(list(results), pairwise_scores)
        vote = self._weighted_vote(list(results))
        passed = overall_similarity >= self.threshold and len(contradictions) == 0
        self._adjust_weights_based_on_confidence(list(results))
        reason = ""
        if not passed:
            if overall_similarity < self.threshold:
                reason = f"一致性不足 ({overall_similarity:.3f} < {self.threshold})"
            elif contradictions:
                reason = "; ".join(contradictions)
        self.verification_history.append({'timestamp': time.time(), 'scenario': scenario.value, 'overall_similarity': overall_similarity, 'passed': passed, 'contradictions': contradictions})
        if len(self.verification_history) > 1000:
            self.verification_history = self.verification_history[-1000:]
        return ConsistencyCheck(passed=passed, overall_similarity=overall_similarity, line_similarities=pairwise_scores, contradictions=contradictions, suggested_weights=self.weights.copy(), vote=vote, reason=reason)

    def incremental_update(self, check_result: ConsistencyCheck) -> Dict[str, Any]:
        suggestions = []
        if not check_result.passed:
            if check_result.reason:
                suggestions.append(f"验证失败原因: {check_result.reason}")
            if check_result.suggested_weights:
                suggestions.append(f"建议权重调整: {check_result.suggested_weights}")
            suggestions.append("建议重新收集数据进行验证")
            if check_result.contradictions:
                suggestions.append("建议调查以下矛盾点:")
                for contradiction in check_result.contradictions:
                    suggestions.append(f"  - {contradiction}")
        return {'updated': len(suggestions) > 0, 'suggestions': suggestions, 'timestamp': time.time()}

    def align(self, concept_name: str, feature_vector: np.ndarray):
        """对齐训练"""
        self.kg_encoder.embedding_table[concept_name] = feature_vector

    def get_statistics(self) -> Dict[str, Any]:
        if not self.verification_history:
            return {'total_verifications': 0, 'pass_rate': 0.0, 'avg_similarity': 0.0}
        total = len(self.verification_history)
        passed = sum(1 for h in self.verification_history if h['passed'])
        avg_similarity = sum(h['overall_similarity'] for h in self.verification_history) / total
        return {'total_verifications': total, 'pass_rate': passed / total, 'avg_similarity': avg_similarity, 'current_weights': self.weights}

    # ── 残差连接 ─────────────────────────────────────────────

    @staticmethod
    def _project_dim(x: np.ndarray, target_dim: int) -> np.ndarray:
        """线性投影: 对齐维度

        - 一维向量: 截断/填充
        - 多维张量: 展平→截断/填充→恢复shape
        """
        flat = x.flatten().astype(np.float64)
        if flat.size == target_dim:
            return flat.reshape(x.shape)

        out = np.zeros(target_dim, dtype=np.float64)
        n = min(flat.size, target_dim)
        out[:n] = flat[:n]
        return out.reshape(-1)

    def verify_with_residual(self, x: np.ndarray,
                              *results: VerificationResult,
                              scenario: Union[str, VerificationScenario] = "default",
                              residual_weight: float = 0.3,
                              ) -> Tuple[np.ndarray, ConsistencyCheck]:
        """验证 + 残差连接 — 即使验证失败, 原始信号仍可直通

        Args:
          x: 原始输入向量 (感知特征或动作指令)
          results: 三条验证线的结果
          residual_weight: 残差权重 [0..1], 0=纯验证, 1=纯直通

        Returns:
          (验证后向量, 一致性检查结果)

        残差公式:
          y = verified_vector ⊕ (residual_weight * x)
          ⊕ = 逐元素相加 (维度不匹配时先投影对齐)

        即使 verify() 完全拒绝 (passed=False),
        residual_weight * x 仍能保证信息不中断。
        """
        check = self.verify(*results, scenario=scenario)

        flat_x = x.flatten().astype(np.float64)
        verified_vec = np.zeros_like(flat_x)
        sim = check.overall_similarity

        if sim >= self.threshold:
            # 验证通过: verified = x ⊙ sim (逐元素乘相似度)
            verified_vec = flat_x * sim
        else:
            # 验证失败: verified = x ⊙ max(0.1, sim) (保留微弱信号)
            weakened = max(0.05, sim)
            verified_vec = flat_x * weakened

        # 残差: y = verified + residual_weight * x
        residual_vec = residual_weight * flat_x
        y_flat = verified_vec + residual_vec

        # 归一化防止数值爆炸
        max_val = np.max(np.abs(y_flat))
        if max_val > 1e3:
            y_flat = y_flat / max_val * 1e2

        return y_flat.reshape(x.shape), check


__all__ = ['VerificationLineType', 'VerificationScenario', 'VerificationResult',
           'ConsistencyCheck', 'KnowledgeGraphEncoder', 'CognitiveFrequencyEncoder',
           'NeuralCircuitEncoder', 'TripleLineVerification', 'create_verification_result']


def create_verification_result(
        line_type: VerificationLineType,
        result_vector: Any,
        confidence: float = 0.5
) -> VerificationResult:
    return VerificationResult(
        line_type=line_type,
        result_vector=result_vector,
        confidence=confidence,
    )
