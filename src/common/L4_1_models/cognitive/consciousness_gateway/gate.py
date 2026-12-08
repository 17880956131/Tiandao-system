# -*- coding: utf-8 -*-
"""ConsciousnessGate — 意识门控纯算法实现 (L4 模型层)

金字塔定位:
  L3_0_base/base/consciousness/gatekeeper.py ← BaseGatekeeper 抽象基类
  │
  └── L4_1_models/cognitive/consciousness_gateway/gate.py  ← 本文件
        ConsciousnessGate(BaseGatekeeper)  纯算法实现

完整的 TRN 动态阈值算法:
  - 专注度 focus = energy * (1 - entropy)
  - 警觉度 alertness = attention * energy
  - 阈值 = base + 0.2*(focus-0.25) - 0.15*(alertness-0.25)

三条线编码:
  COGNITIVE_FREQUENCY: 能量/熵/注意力 → 分数
  KNOWLEDGE_GRAPH:     概念丰富度 → 分数
  NEURAL_CIRCUIT:      隐藏状态 sigmoid → 分数
  NEURAL_NETWORK(可选): NN底层特征评估 → 分数 (第四线)

用法:
  gate = ConsciousnessGate(base_threshold=0.50)

  # 准备各线数据
  freq_data = {"energy": 0.8, "entropy": 0.1, "attention": 0.9}
  kg_data = {"concepts": ["实体A", "实体B"]}
  nc_data = np.ones(128) * 0.8

  # 编码 + 门控 (纯算法, 无副作用)
  decision = gate.evaluate(
      frequency_data=freq_data,
      knowledge_data=kg_data,
      neural_data=nc_data,
  )
  # → GateDecision(passed=True, pathway="direct", ...)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from common.L3_0_base.base.consciousness.gatekeeper import (
    BaseGatekeeper, GateDecision, GateHistory,
)

logger = logging.getLogger("ConsciousnessGate")


class ConsciousnessGateL452(BaseGatekeeper):
    """意识门控 — 纯算法实现 (L4 模型层)

    职责:
      1. 编码三线原始数据 → 置信分数
      2. TRN 动态阈值计算
      3. 加权投票 + 决策

    禁止 (编排层职责):
      - 绑定认知矩阵
      - 调用 matrix.update()
      - 驱动硬件/网络
    """

    def __init__(
        self,
        base_threshold: float = 0.50,
        min_threshold: float = 0.30,
        max_threshold: float = 0.85,
        name: str = "ConsciousnessGate",
    ):
        super().__init__(
            name=name,
            base_threshold=base_threshold,
            min_threshold=min_threshold,
            max_threshold=max_threshold,
        )
        logger.info(
            "意识门控初始化: 基础阈值=%.2f, 范围=[%.2f, %.2f]",
            base_threshold, min_threshold, max_threshold,
        )

    # ── TRN动态阈值 ──

    def _compute_dynamic_threshold(
        self, cognitive_state: Dict[str, float]
    ) -> float:
        """TRN 动态阈值算法

        专注度 ↑ → 阈值 ↑ (杂念过滤)
        警觉度 ↑ → 阈值 ↓ (快速反应)
        """
        energy = cognitive_state.get("energy", 0.5)
        entropy = cognitive_state.get("entropy", 0.5)
        attention = cognitive_state.get("attention", 0.5)

        focus = energy * (1.0 - entropy)
        alertness = attention * energy

        t_focus = 0.2 * (focus - 0.25)
        t_alert = -0.15 * (alertness - 0.25)

        threshold = self.base_threshold + t_focus + t_alert
        return float(np.clip(threshold, self.min_threshold, self.max_threshold))

    # ── 便捷方法: 原始数据 → 门控决策 ──

    def evaluate(
        self,
        frequency_data: Dict[str, float],
        knowledge_data: Dict[str, Any],
        neural_data: Any,
        neural_net_features: Optional[np.ndarray] = None,
        neural_net_score: Optional[float] = None,
        scenario: str = "DEFAULT",
    ) -> GateDecision:
        """一站式评估: 原始三线数据 → 门控决策

        Args:
            frequency_data: 认知频率数据 {"energy":..., "entropy":..., "attention":...}
            knowledge_data: 知识图谱概念数据
            neural_data: Transformer隐藏状态
            neural_net_features: 神经网络特征 (第四线, 可选)
            neural_net_score: 预计算的神经网络分数 (第四线, 可选)
            scenario: 场景标识

        Returns:
            GateDecision
        """
        # 编码各线
        line_scores = {
            "COGNITIVE_FREQUENCY": self.encode_frequency_line(frequency_data),
            "KNOWLEDGE_GRAPH": self.encode_knowledge_line(knowledge_data),
            "NEURAL_CIRCUIT": self.encode_neural_line(neural_data),
        }

        # 第四线
        if neural_net_score is not None:
            line_scores["NEURAL_NETWORK"] = neural_net_score
        elif neural_net_features is not None:
            # 默认编码: 使用神经回路编码器
            line_scores["NEURAL_NETWORK"] = self.encode_neural_line(
                neural_net_features
            )

        # 门控
        return self.gate(
            line_scores=line_scores,
            cognitive_state=frequency_data,
            scenario=scenario,
        )

    # ── 重置 ──

    def reset(self):
        """重置门控历史"""
        self.history = GateHistory()
        self.line_weights = self.DEFAULT_LINE_WEIGHTS.copy()
        self._current_threshold = self.base_threshold


# [Phase 6.5 P3 T1] 别名兼容：__init__.py 和测试导入 ConsciousnessGate
# 实际类名为 ConsciousnessGateL452，此处提供别名保持向后兼容
ConsciousnessGate = ConsciousnessGateL452
