# -*- coding: utf-8 -*-
"""BaseGatekeeper — 意识门控抽象基类 (L3)

金字塔定位:
  L3_0_base/base/consciousness/gatekeeper.py  ← 本文件
  │
  ├── L4_1_models/cognitive/consciousness_gateway/gate.py
  │     ConsciousnessGate(BaseGatekeeper)  纯算法实现
  │
  └── L5_2_services/orchestrators/consciousness_gate/orchestrator.py
        ConsciousnessGateOrchestrator  → 绑定矩阵、执行提交、调度策略

神经科学映射:
  直接通路(D1/Go):     三线验证通过 → 信息进入意识
  间接通路(D2/No-Go):  验证失败 → 抑制信号
  丘脑网状核(TRN):     动态阈值调节 → 选择性过滤
  基底神经节(GPe/GPi):  门控输出 → 通过/驳回二值决策

子类必须实现:
  - _compute_dynamic_threshold(cognitive_state) → float
  - _weighed_vote(line_scores, line_weights) → float
  - _decide(consensus, threshold) → Tuple[bool, str]
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L3_0_base import BaseModule


# ═══════════════════════════════════════════════════════════════
# 数据类 (L3 级别，可被 L4/L5 复用)
# ═══════════════════════════════════════════════════════════════

import logging
_logger = logging.getLogger(__name__)
@dataclass
class GateDecision:
    """门控决策结果 — 纯数据，无副作用"""
    passed: bool
    pathway: str = ""                     # "direct" / "indirect"
    consensus_score: float = 0.0
    threshold: float = 0.5
    line_scores: Dict[str, float] = field(default_factory=dict)
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class GateHistory:
    """门控历史记录"""
    total_attempts: int = 0
    total_passed: int = 0
    total_rejected: int = 0
    rejection_reasons: Dict[str, int] = field(default_factory=dict)
    avg_consensus: float = 0.0
    last_decision: Optional[GateDecision] = None

    def record(self, decision: GateDecision):
        self.total_attempts += 1
        self.last_decision = decision
        if decision.passed:
            self.total_passed += 1
        else:
            self.total_rejected += 1
            reason = decision.reason or "unknown"
            self.rejection_reasons[reason] = (
                self.rejection_reasons.get(reason, 0) + 1
            )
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
        if self.total_attempts < 10:
            return False
        return self.pass_rate > 0.95 or self.pass_rate < 0.05


# ═══════════════════════════════════════════════════════════════
# 抽象基类
# ═══════════════════════════════════════════════════════════════

class BaseGatekeeper(BaseModule, ABC):
    """意识门控抽象基类 — 纯算法, 无外部依赖, 无副作用

    职责:
      1. 接收三线（或四线）验证分数
      2. 动态计算决策阈值 (TRN模拟)
      3. 加权投票得出共识分数
      4. 返回通过/驳回决策

    禁止:
      - 直接调用认知矩阵
      - 发起网络请求
      - 读写文件系统
      (这些属于 L5 编排层职责)
    """

    # ── 默认三线权重 ──
    DEFAULT_LINE_WEIGHTS: Dict[str, float] = {
        "COGNITIVE_FREQUENCY": 0.30,
        "KNOWLEDGE_GRAPH": 0.30,
        "NEURAL_CIRCUIT": 0.40,
    }

    def __init__(
        self,
        name: str = "BaseGatekeeper",
        base_threshold: float = 0.50,
        min_threshold: float = 0.30,
        max_threshold: float = 0.85,
    ):
        super().__init__(name=name)
        self.base_threshold = base_threshold
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self.line_weights = self.DEFAULT_LINE_WEIGHTS.copy()
        self.history = GateHistory()
        self._current_threshold: float = base_threshold

    # ── 抽象方法 (子类实现) ──

    @abstractmethod
    def _compute_dynamic_threshold(
        self, cognitive_state: Dict[str, float]
    ) -> float:
        """根据认知状态计算动态阈值 (TRN丘脑网状核模拟)

        Args:
            cognitive_state: {"energy": 0.x, "entropy": 0.x, "attention": 0.x, ...}

        Returns:
            动态阈值, 范围 [min_threshold, max_threshold]
        """
        ...

    def _weighted_vote(
        self,
        line_scores: Dict[str, float],
        line_weights: Dict[str, float],
    ) -> float:
        """加权投票得出共识分数

        Args:
            line_scores: {"COGNITIVE_FREQUENCY": 0.8, "KNOWLEDGE_GRAPH": 0.6, ...}
            line_weights: {"COGNITIVE_FREQUENCY": 0.3, ...}

        Returns:
            加权共识分数 [0, 1]
        """
        total = 0.0
        total_weight = 0.0
        for name, score in line_scores.items():
            weight = line_weights.get(name, 0.25)
            total += score * weight
            total_weight += weight
        if total_weight > 0:
            total /= total_weight
        return float(total)

    def _decide(
        self, consensus: float, threshold: float
    ) -> Tuple[bool, str]:
        """二元决策: 通过/驳回

        Returns:
            (passed, pathway_str)
            - (True, "direct")   → Go 通路
            - (False, "indirect") → No-Go 通路
        """
        if consensus >= threshold:
            return True, "direct"
        return False, "indirect"

    # ── 核心门控方法 (模板方法) ──

    def gate(
        self,
        line_scores: Dict[str, float],
        cognitive_state: Optional[Dict[str, float]] = None,
        scenario: str = "DEFAULT",
    ) -> GateDecision:
        """核心门控: 多线分数 → 门控决策 (纯算法, 无副作用)

        Args:
            line_scores: 各验证线分数
            cognitive_state: 认知状态 (用于动态阈值)
            scenario: 场景标识

        Returns:
            GateDecision (纯数据, 无副作用)
        """
        # Step 1: 动态阈值
        cog_state = cognitive_state or {
            "energy": 0.5, "entropy": 0.5, "attention": 0.5,
        }
        threshold = self._compute_dynamic_threshold(cog_state)
        self._current_threshold = threshold

        # Step 2: 加权投票
        consensus = self._weighted_vote(line_scores, self.line_weights)

        # Step 3: 决策
        passed, pathway = self._decide(consensus, threshold)
        if passed:
            reason = f"共识 {consensus:.3f} >= 阈值 {threshold:.3f}"
        else:
            reason = f"共识 {consensus:.3f} < 阈值 {threshold:.3f} (差 {threshold - consensus:.3f})"

        # Step 4: 构造决策
        decision = GateDecision(
            passed=passed,
            pathway=pathway,
            consensus_score=round(consensus, 4),
            threshold=round(threshold, 4),
            line_scores={k: round(v, 4) for k, v in line_scores.items()},
            reason=reason,
            metadata={
                "scenario": scenario,
                "cognitive_state": cog_state.copy(),
                "line_weights": self.line_weights.copy(),
            },
        )

        # 记录历史
        self.history.record(decision)

        return decision

    # ── 辅助编码 (子类可覆盖) ──

    def encode_frequency_line(
        self, frequency_data: Dict[str, float]
    ) -> float:
        """认知频率线 → 分数 [0, 1]"""
        energy = frequency_data.get("energy", 0.5)
        entropy = frequency_data.get("entropy", 0.5)
        attention = frequency_data.get("attention", 0.5)
        return float(max(0.0, min(1.0,
            energy * 0.4 + (1.0 - entropy) * 0.3 + attention * 0.3
        )))

    def encode_knowledge_line(
        self, knowledge_data: Dict[str, Any]
    ) -> float:
        """知识图谱线 → 分数 [0, 1]"""
        if not knowledge_data:
            return 0.0
        concepts = knowledge_data.get(
            "concepts", knowledge_data.get("entities", [])
        )
        if isinstance(concepts, (list, tuple)):
            return min(1.0, len(concepts) * 0.2)
        return 0.5

    def encode_neural_line(self, neural_data: Any) -> float:
        """神经回路线 → 分数 [0, 1]"""
        if neural_data is None:
            return 0.0
        try:
            if hasattr(neural_data, 'mean'):
                val = float(np.mean(neural_data))
                return float(1.0 / (1.0 + np.exp(-val * 3.0)))
        except Exception as e:
            _logger.debug("encode_neural_line 操作失败: %s", e)
        return 0.5

    def encode_to_vector(
        self, data: Any, target_dim: int
    ) -> np.ndarray:
        """将任意数据编码为指定维度的特征向量 (供编排层使用)"""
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
            try:
                if hasattr(data, 'detach'):
                    flat = data.detach().cpu().numpy().flatten().astype(np.float32)
                elif hasattr(data, 'numpy'):
                    flat = data.numpy().flatten().astype(np.float32)
                else:
                    return vec
            except Exception:
                return vec
        n = min(len(flat), target_dim)
        vec[:n] = flat[:n]
        return vec

    def update_line_weights(self, new_weights: Dict[str, float]):
        """更新各验证线权重"""
        for k, v in new_weights.items():
            if k in self.line_weights:
                self.line_weights[k] = max(0.0, min(1.0, v))

    def auto_adjust_threshold(self):
        """自动调整基础阈值 (基于 pass_rate)"""
        if not self.history.needs_threshold_adjustment:
            return
        rate = self.history.pass_rate
        lr = 0.005
        if rate > 0.95:
            self.base_threshold = min(self.max_threshold,
                                      self.base_threshold + lr)
        elif rate < 0.05:
            self.base_threshold = max(self.min_threshold,
                                      self.base_threshold - lr)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_attempts": self.history.total_attempts,
            "total_passed": self.history.total_passed,
            "total_rejected": self.history.total_rejected,
            "pass_rate": round(self.history.pass_rate, 4),
            "avg_consensus": round(self.history.avg_consensus, 4),
            "current_threshold": round(self._current_threshold, 4),
            "base_threshold": round(self.base_threshold, 4),
            "line_weights": self.line_weights,
        }
