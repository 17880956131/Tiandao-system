# -*- coding: utf-8 -*-
"""意识准入门控核心 — 基底神经节 + 丘脑网状核类比实现

神经科学映射:
  ┌─────────────────────────────────────────────────────────┐
  │  直接通路 (D1/Go):                                      │
  │    三线验证全部通过 + 高置信度                            │
  │    → 直接写入认知矩阵 (striatum→GPi→thalamus→cortex)     │
  │                                                         │
  │  间接通路 (D2/No-Go):                                    │
  │    验证失败或低置信度                                     │
  │    → 抑制信号, 记录驳回原因 (striatum→GPe→STN→GPi)       │
  │                                                         │
  │  丘脑网状核 (TRN):                                       │
  │    动态调节门控阈值, 选择性过滤                           │
  │    → 根据认知状态(能量/熵/注意力)调整灵敏度               │
  └─────────────────────────────────────────────────────────┘

数据流:
  感知输入 → [三线验证器] → 三条线结果
    → [ConsciousnessGateway] 加权投票 + 门控决策
    → 通过: CognitiveMatrixCore.update(visual_feat, graph_feat, neural_feat)
    → 驳回: 记录驳回日志, 反馈给学习模块
"""


from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L3_0_base import BaseModule

logger = logging.getLogger("ConsciousnessGateway")


# ═══════════════════════════════════════════════════════════════
# 数据类
# ═══════════════════════════════════════════════════════════════

@dataclass
class GatewayDecision:
    """门控决策结果"""
    passed: bool
    pathway: str = ""  # "direct" / "indirect" / "hyperdirect"
    consensus_score: float = 0.0
    threshold: float = 0.5
    line_scores: Dict[str, float] = field(default_factory=dict)
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class GatewayState:
    """门控状态 — 用于监控和学习"""
    total_attempts: int = 0
    total_passed: int = 0
    total_rejected: int = 0
    rejection_reasons: Dict[str, int] = field(default_factory=dict)
    avg_consensus: float = 0.0
    dynamic_threshold: float = 0.5
    cognitive_state: Dict[str, float] = field(default_factory=dict)
    last_decision: Optional[GatewayDecision] = None
    history: List[GatewayDecision] = field(default_factory=list)

    def record(self, decision: GatewayDecision):
        self.total_attempts += 1
        self.last_decision = decision
        self.history.append(decision)
        if len(self.history) > 1000:
            self.history = self.history[-500:]

        if decision.passed:
            self.total_passed += 1
        else:
            self.total_rejected += 1
            reason = decision.reason or "unknown"
            self.rejection_reasons[reason] = self.rejection_reasons.get(reason, 0) + 1

        # 滑动平均共识度
        alpha = 0.1
        self.avg_consensus = (
            alpha * decision.consensus_score
            + (1 - alpha) * self.avg_consensus
        )

    @property
    def pass_rate(self) -> float:
        if self.total_attempts == 0:
            return 0.0
        return self.total_passed / self.total_attempts

    @property
    def needs_threshold_adjustment(self) -> bool:
        """是否需要调整阈值（通过率过高或过低）"""
        if self.total_attempts < 10:
            return False
        return self.pass_rate > 0.95 or self.pass_rate < 0.05


# ═══════════════════════════════════════════════════════════════
# 核心门控
# ═══════════════════════════════════════════════════════════════

class ConsciousnessGateway(BaseModule):
    """意识准入门控 — 三线验证 → 门控 → 认知矩阵提交

    三条验证线分工:
      COGNITIVE_FREQUENCY — 认知频率特征 (能量/熵/注意力/频谱)
      KNOWLEDGE_GRAPH     — 知识图谱概念激活 (实体/关系/置信度)
      NEURAL_CIRCUIT      — Transformer回路状态 (多头注意力/隐藏状态)

    门控逻辑:
      1. 三线加权投票得出共识分数
      2. 动态阈值判定（TRN 丘脑网状核模拟）
      3. 通过 → 直接通路提交矩阵
      4. 驳回 → 间接通路抑制 + 反馈学习

    用法:
      gw = ConsciousnessGateway(base_threshold=0.5)
      gw.bind_matrix(cognitive_matrix)
      gw.bind_verifier(triple_verifier)

      decision = gw.gate_and_submit(
          frequency_data=cognitive_state_dict,
          knowledge_data=kg_concept_dict,
          neural_data=transformer_hidden_state,
      )
      # → GatewayDecision(passed=True/False, pathway="direct"/"indirect")
    """

    # ── 三线默认权重 ──
    DEFAULT_LINE_WEIGHTS = {
        "COGNITIVE_FREQUENCY": 0.30,
        "KNOWLEDGE_GRAPH": 0.30,
        "NEURAL_CIRCUIT": 0.40,
    }

    def __init__(
        self,
        base_threshold: float = 0.50,
        min_threshold: float = 0.30,
        max_threshold: float = 0.85,
        learning_rate: float = 0.01,
    ):
        """
        Args:
            base_threshold: 基础门控阈值（共识分数 >= 此值才通过）
            min_threshold: 最小阈值（即使低能量状态也不会低于此值）
            max_threshold: 最大阈值（即使高专注状态也不会超过此值）
            learning_rate: 阈值自适应学习率
        """
        super().__init__(name="ConsciousnessGateway")
        self.base_threshold = base_threshold
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self.learning_rate = learning_rate

        # ── 三线权重 ──
        self.line_weights = self.DEFAULT_LINE_WEIGHTS.copy()

        # ── 外部绑定 ──
        self._matrix = None
        self._verifier = None
        self._neural_verifier = None  # 新增: 神经网络验证线

        # ── 状态 ──
        self.state = GatewayState(dynamic_threshold=base_threshold)
        self._lock = threading.RLock()

        logger.info(
            "意识准入门控初始化: 基础阈值=%.2f, 范围=[%.2f, %.2f]",
            base_threshold, min_threshold, max_threshold,
        )

    # ── 绑定方法 ──

    def bind_matrix(self, cognitive_matrix):
        """绑定认知矩阵核心"""
        self._matrix = cognitive_matrix
        logger.info("认知矩阵已绑定")

    def bind_verifier(self, triple_verifier):
        """绑定三线验证器"""
        self._verifier = triple_verifier
        logger.info("三线验证器已绑定")

    def bind_neural_verifier(self, neural_verifier):
        """绑定神经网络验证线（第四线）"""
        self._neural_verifier = neural_verifier
        logger.info("神经网络验证线已绑定")

    # ── 阈值动态调节 (TRN类比) ──

    def _compute_dynamic_threshold(self, cognitive_state: Dict[str, float]) -> float:
        """根据认知状态动态调节门控阈值 (丘脑网状核模拟)

        TRN 调节原则:
          - 高能量 + 低熵 (专注态): 阈值↑ — 要求更高的一致性, 减少杂念进入
          - 低能量 + 高熵 (发散态): 阈值↓ — 放松门槛, 允许更多联想进入
          - 高注意力 (警觉态):  阈值↓ — 快速反应, 降低判断门槛

        Returns:
            动态阈值 (min_threshold ~ max_threshold)
        """
        energy = cognitive_state.get("energy", 0.5)
        entropy = cognitive_state.get("entropy", 0.5)
        attention = cognitive_state.get("attention", 0.5)

        # 专注度 = energy * (1 - entropy): 高能量低熵 = 高度专注
        focus = energy * (1.0 - entropy)

        # 警觉度 = attention * energy: 高注意力高能量 = 警觉
        alertness = attention * energy

        # TRN调节公式: 专注提升阈值, 警觉降低阈值
        t_focus_adjust = 0.2 * (focus - 0.25)       # 专注→阈值升高
        t_alert_adjust = -0.15 * (alertness - 0.25)  # 警觉→阈值降低

        threshold = self.base_threshold + t_focus_adjust + t_alert_adjust
        threshold = np.clip(threshold, self.min_threshold, self.max_threshold)

        # 更新状态
        self.state.cognitive_state = {
            "energy": energy, "entropy": entropy, "attention": attention,
            "focus": focus, "alertness": alertness,
        }
        self.state.dynamic_threshold = float(threshold)

        return float(threshold)

    def _auto_adjust_threshold(self):
        """自动调整基础阈值（基于历史通过率）"""
        if not self.state.needs_threshold_adjustment:
            return

        rate = self.state.pass_rate
        if rate > 0.95:
            # 几乎全通过 → 阈值太低, 上调
            self.base_threshold = min(
                self.max_threshold,
                self.base_threshold + self.learning_rate * 0.5,
            )
            logger.debug("通过率过高(%.2f), 上调阈值→%.3f", rate, self.base_threshold)
        elif rate < 0.05:
            # 几乎全驳回 → 阈值太高, 下调
            self.base_threshold = max(
                self.min_threshold,
                self.base_threshold - self.learning_rate * 0.5,
            )
            logger.debug("通过率过低(%.2f), 下调阈值→%.3f", rate, self.base_threshold)

    # ── 核心门控方法 ──

    def gate_and_submit(
        self,
        frequency_data: Dict[str, float],
        knowledge_data: Dict[str, Any],
        neural_data: Any,
        visual_feat: Optional[np.ndarray] = None,
        text_feat: Optional[np.ndarray] = None,
        scenario: str = "DEFAULT",
        neural_net_features: Optional[np.ndarray] = None,
    ) -> GatewayDecision:
        """核心门控: 三线验证 → 加权投票 → 阈值判定 → 矩阵提交

        Args:
            frequency_data: 认知频率数据 (energy, entropy, attention, ...)
            knowledge_data: 知识图谱概念数据
            neural_data: Transformer隐藏状态
            visual_feat: 可选的视觉特征向量 (用于矩阵提交)
            text_feat: 可选的文本特征向量 (用于矩阵提交)
            scenario: 验证场景 (DEFAULT/MEDICAL/EDUCATION/...)
            neural_net_features: 神经网络特征向量 (第四线, 可选)

        Returns:
            GatewayDecision: 门控决策结果
        """
        with self._lock:
            # Step 1: 计算动态阈值
            threshold = self._compute_dynamic_threshold(frequency_data)

            # Step 2: 通过三线验证器编码各线结果
            if self._verifier is not None:
                # 使用现有 TripleLineVerification 编码
                # 认知频率线
                cf_encoded = float(
                    max(0.0, min(1.0,
                        frequency_data.get("energy", 0.5) * 0.4
                        + (1 - frequency_data.get("entropy", 0.5)) * 0.3
                        + frequency_data.get("attention", 0.5) * 0.3
                    ))
                )
                # 知识图谱线
                kg_confidence = self._estimate_kg_confidence(knowledge_data)
                # 神经回路线
                nc_confidence = self._estimate_nc_confidence(neural_data)

                line_scores = {
                    "COGNITIVE_FREQUENCY": cf_encoded,
                    "KNOWLEDGE_GRAPH": kg_confidence,
                    "NEURAL_CIRCUIT": nc_confidence,
                }

                # 神经网络第四线 (可选)
                if neural_net_features is not None and self._neural_verifier is not None:
                    nn_line_score = self._neural_verifier.evaluate(neural_net_features)
                    line_scores["NEURAL_NETWORK"] = nn_line_score
            else:
                # 无验证器时用数据本身估算
                line_scores = self._estimate_from_raw_data(
                    frequency_data, knowledge_data, neural_data)

            # 神经网络第四线（独立于验证器，始终可用）
            if neural_net_features is not None and self._neural_verifier is not None \
                    and "NEURAL_NETWORK" not in line_scores:
                nn_line_score = self._neural_verifier.evaluate(neural_net_features)
                line_scores["NEURAL_NETWORK"] = nn_line_score

            # Step 3: 加权投票
            consensus_score = 0.0
            total_weight = 0.0
            for line_name, score in line_scores.items():
                weight = self.line_weights.get(line_name, 0.25)
                consensus_score += score * weight
                total_weight += weight

            if total_weight > 0:
                consensus_score /= total_weight

            # Step 4: 判定通路
            passed = consensus_score >= threshold
            if passed:
                pathway = "direct"
                reason = f"三线共识 {consensus_score:.3f} >= 阈值 {threshold:.3f}"
            else:
                pathway = "indirect"
                gap = threshold - consensus_score
                reason = f"三线共识 {consensus_score:.3f} < 阈值 {threshold:.3f} (差 {gap:.3f})"

            logger.debug(
                "门控判定: %s | 共识=%.3f 阈值=%.3f | %s",
                "通过" if passed else "驳回",
                consensus_score, threshold, reason,
            )

            # Step 5: 通过时提交到认知矩阵
            if passed and self._matrix is not None:
                self._submit_to_matrix(
                    frequency_data, knowledge_data, neural_data,
                    visual_feat=visual_feat, text_feat=text_feat,
                    consensus=consensus_score,
                )

            # Step 6: 生成决策
            decision = GatewayDecision(
                passed=passed,
                pathway=pathway,
                consensus_score=round(consensus_score, 4),
                threshold=round(threshold, 4),
                line_scores={k: round(v, 4) for k, v in line_scores.items()},
                reason=reason,
                metadata={
                    "scenario": scenario,
                    "cognitive_state": self.state.cognitive_state.copy(),
                    "line_weights": self.line_weights.copy(),
                },
            )

            # 记录状态
            self.state.record(decision)

            # 自适应调整
            self._auto_adjust_threshold()

            return decision

    # ── 辅助方法 ──

    def _estimate_kg_confidence(self, knowledge_data: Dict[str, Any]) -> float:
        """估算知识图谱线置信度"""
        if not knowledge_data:
            return 0.0
        if isinstance(knowledge_data, dict):
            concepts = knowledge_data.get("concepts", knowledge_data.get("entities", []))
            if isinstance(concepts, (list, tuple)):
                return min(1.0, len(concepts) * 0.2)
            return 0.5
        return 0.5

    def _estimate_nc_confidence(self, neural_data: Any) -> float:
        """估算神经回路置信度"""
        if neural_data is None:
            return 0.0
        try:
            if hasattr(neural_data, 'mean'):
                val = float(np.mean(neural_data))
                # 映射到 [0, 1]: sigmoid(val * 2)
                return float(1.0 / (1.0 + np.exp(-val * 3.0)))
        except Exception as e:
            logger.warning("_estimate_nc_confidence 执行失败: %s", e)
        return 0.5

    def _estimate_from_raw_data(
        self,
        frequency_data: Dict[str, float],
        knowledge_data: Dict[str, Any],
        neural_data: Any,
    ) -> Dict[str, float]:
        """从原始数据估算三线分数"""
        scores = {}
        # 认知频率: 能量越高越可信
        energy = frequency_data.get("energy", 0.5)
        entropy = frequency_data.get("entropy", 0.5)
        attention = frequency_data.get("attention", 0.5)
        scores["COGNITIVE_FREQUENCY"] = float(
            max(0.0, min(1.0, energy * 0.4 + (1.0 - entropy) * 0.3 + attention * 0.3))
        )
        # 知识图谱
        scores["KNOWLEDGE_GRAPH"] = self._estimate_kg_confidence(knowledge_data)
        # 神经回路
        scores["NEURAL_CIRCUIT"] = self._estimate_nc_confidence(neural_data)
        return scores

    def _submit_to_matrix(
        self,
        frequency_data: Dict[str, float],
        knowledge_data: Dict[str, Any],
        neural_data: Any,
        visual_feat: Optional[np.ndarray] = None,
        text_feat: Optional[np.ndarray] = None,
        consensus: float = 0.5,
    ):
        """提交通过门控的信息到认知矩阵

        将三条验证线的结果编码为矩阵可接受的格式:
          - visual_feat → 实体维度 (entity_dim)
          - graph_feat  → 关系维度 (relation_dim)
          - imagined_feat → 状态维度 (state_dim)
        """
        if self._matrix is None:
            return

        try:
            # 将各线结果编码为矩阵输入
            v_feat = self._encode_to_matrix_dim(
                frequency_data if visual_feat is None else visual_feat,
                getattr(self._matrix, 'entity_dim', 64),
            )
            g_feat = self._encode_to_matrix_dim(
                knowledge_data,
                getattr(self._matrix, 'relation_dim', 32),
            )
            n_feat = self._encode_to_matrix_dim(
                neural_data,
                getattr(self._matrix, 'state_dim', 128),
            )

            # 共识分数调制: 高共识→更强写入
            v_feat *= consensus
            g_feat *= consensus
            n_feat *= consensus

            # 调用矩阵更新
            self._matrix.update(
                visual_feat=v_feat,
                graph_feat=g_feat,
                imagined_feat=n_feat,
                text_feat=text_feat,
            )

            logger.debug(
                "矩阵已更新: visual=%dD graph=%dD neural=%dD consensus=%.3f",
                len(v_feat), len(g_feat), len(n_feat), consensus,
            )

        except Exception as e:
            logger.warning("矩阵提交失败: %s", e, exc_info=True)

    def _encode_to_matrix_dim(self, data: Any, target_dim: int) -> np.ndarray:
        """将任意数据编码为指定维度的向量"""
        vec = np.zeros(target_dim, dtype=np.float32)

        if data is None:
            return vec

        if isinstance(data, np.ndarray):
            flat = data.flatten().astype(np.float32)
        elif isinstance(data, dict):
            flat = np.zeros(target_dim, dtype=np.float32)
            idx = 0
            for value in data.values():
                if idx >= target_dim:
                    break
                if isinstance(value, (int, float)):
                    flat[idx] = float(value)
                elif isinstance(value, str):
                    flat[idx] = hash(value) % 1000 / 1000.0
                idx += 1
        elif isinstance(data, (list, tuple)):
            flat = np.array(data, dtype=np.float32).flatten()
        elif isinstance(data, (int, float)):
            vec[0] = float(data)
            return vec
        else:
            # 尝试获取数值表示
            try:
                if hasattr(data, 'numpy'):
                    flat = data.numpy().flatten().astype(np.float32)
                elif hasattr(data, 'detach'):
                    flat = data.detach().cpu().numpy().flatten().astype(np.float32)
                else:
                    return vec
            except Exception as e:
                logger.warning("_encode_to_matrix_dim 执行失败: %s", e)
                return vec

        n = min(len(flat), target_dim)
        vec[:n] = flat[:n]
        return vec

    # ── 权重管理 ──

    def update_line_weights(self, new_weights: Dict[str, float]):
        """更新三线权重"""
        for k, v in new_weights.items():
            if k in self.line_weights:
                self.line_weights[k] = max(0.0, min(1.0, v))

    def get_state(self) -> Dict[str, Any]:
        """获取门控状态"""
        return {
            "total_attempts": self.state.total_attempts,
            "total_passed": self.state.total_passed,
            "total_rejected": self.state.total_rejected,
            "pass_rate": round(self.state.pass_rate, 4),
            "avg_consensus": round(self.state.avg_consensus, 4),
            "dynamic_threshold": round(self.state.dynamic_threshold, 4),
            "base_threshold": round(self.base_threshold, 4),
            "cognitive_state": self.state.cognitive_state,
            "line_weights": self.line_weights,
            "last_decision_passed": (
                self.state.last_decision.passed if self.state.last_decision else None
            ),
        }

    def reset(self):
        """重置门控状态"""
        with self._lock:
            self.state = GatewayState(dynamic_threshold=self.base_threshold)
            self.line_weights = self.DEFAULT_LINE_WEIGHTS.copy()


# ═══════════════════════════════════════════════════════════════
# 工厂函数
# ═══════════════════════════════════════════════════════════════

def create_consciousness_gateway(
    cognitive_matrix=None,
    triple_verifier=None,
    base_threshold: float = 0.50,
    use_neural_line: bool = False,
) -> ConsciousnessGateway:
    """创建意识准入门控实例

    Args:
        cognitive_matrix: CognitiveMatrixCore 实例
        triple_verifier: TripleLineVerification 实例
        base_threshold: 基础门控阈值
        use_neural_line: 是否启用神经网络第四验证线

    Returns:
        ConsciousnessGateway 实例（已完成绑定）
    """
    gw = ConsciousnessGateway(base_threshold=base_threshold)

    if cognitive_matrix is not None:
        gw.bind_matrix(cognitive_matrix)

    if triple_verifier is not None:
        gw.bind_verifier(triple_verifier)

    if use_neural_line:
        from common.L4_1_models.cognitive.consciousness_gateway.neural_verification_line import (
            NeuralVerificationLine,
        )
        nv = NeuralVerificationLine()
        gw.bind_neural_verifier(nv)

    return gw
