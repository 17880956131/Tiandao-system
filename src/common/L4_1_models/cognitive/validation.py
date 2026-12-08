# -*- coding: utf-8 -*-
"""三线验证算法 — 事实/物理/认知 三线评估

迁移自: L4_0_engines/research/integrated/module_collection/bridge.py (validate_output)
下沉理由: 纯算法,可独立复用,无外部业务依赖

包含:
  - validate_output — 三线验证主函数
  - HallucinationGate — 幻觉门控算法
"""
from __future__ import annotations

import numpy as np
from typing import Any, Dict, Optional, Tuple

from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)


def validate_output(text: str,
                     concept: str = "",
                     energy: float = 0.5,
                     entropy: float = 0.5,
                     output_validator: Any = None,
                     meta_cognition: Any = None) -> Dict[str, Any]:
    """三线验证算法 — 事实/物理/认知 三线评估

    Args:
        text: 待验证文本
        concept: 关联概念
        energy: 认知能量
        entropy: 认知熵
        output_validator: OutputValidator实例(可选)
        meta_cognition: MetaCognitionLayer实例(可选)

    Returns:
        {passed, issues, adjusted_confidence}
    """
    result = {"passed": True, "issues": [], "adjusted_confidence": 1.0}

    if output_validator is not None:
        try:
            fcc = getattr(output_validator, '_facts_checker', None)
            pfc = getattr(output_validator, '_physics_checker', None)
            csc = getattr(output_validator, '_cognitive_checker', None)
        except Exception as e:
            _logger.warning("validate_output 执行失败: %s", e)
            fcc = pfc = csc = None

        if fcc is not None:
            try:
                ok, reason, conf = fcc.check(text, concept)
                if not ok:
                    result["passed"] = False
                    result["issues"].append(f"事实矛盾: {reason}")
                    result["adjusted_confidence"] *= conf
            except Exception as e:
                _logger.warning("validate_output 执行失败: %s", e)

        if pfc is not None:
            try:
                ok, reason, conf = pfc.check(text)
                if not ok:
                    result["passed"] = False
                    result["issues"].append(f"物理不可行: {reason}")
                    result["adjusted_confidence"] *= conf
            except Exception as e:
                _logger.warning("validate_output 执行失败: %s", e)

        if csc is not None:
            try:
                ok, reason, conf = csc.check(energy, entropy, text)
                if not ok:
                    result["issues"].append(f"认知不匹配: {reason}")
                    result["adjusted_confidence"] *= conf
            except Exception as e:
                _logger.warning("validate_output 执行失败: %s", e)

    if meta_cognition is not None:
        try:
            meta_cognition.take_snapshot()
        except Exception as e:
            _logger.warning("validate_output 执行失败: %s", e)

    return result


class HallucinationGate(BaseModule):
    """幻觉门控 — 注意力分数→门控判定

    迁移自: L4_0_engines/research/integrated/module_collection/bridge.py

    判定规则:
      - score < 0.3  → 低注意力: 可能幻觉
      - score > 1.5  → 注意力过饱和: 可能过拟合
      - 返回归一化后的门控值 [0.1, 2.0]
    """

    LOW_THRESHOLD = 0.3
    HIGH_THRESHOLD = 1.5
    MIN_GATE = 0.1
    MAX_GATE = 2.0

    def apply_hallucination_gate(self,
                                   attention_scores: Any,
                                   time_context: Optional[Any] = None,
                                   event_context: Optional[Any] = None,
                                   fact_context: Optional[Any] = None) -> Tuple[float, str]:
        """应用幻觉门控

        Args:
            attention_scores: 注意力分数张量或数组
            time_context: 时间上下文
            event_context: 事件上下文
            fact_context: 事实上下文

        Returns:
            (gate_value, verdict)
            - gate_value: 归一化门控值
            - verdict: 判定描述(""表示正常)
        """
        try:
            import torch
            if not isinstance(attention_scores, torch.Tensor):
                return 1.0, ""
        except ImportError as e:
            _logger.debug("apply_hallucination_gate 执行失败: %s", e)
            if not hasattr(attention_scores, 'mean'):
                return 1.0, ""

        try:
            score = float(attention_scores.mean().item()
                          if hasattr(attention_scores, 'item')
                          else np.mean(attention_scores))
        except Exception as e:
            _logger.warning("apply_hallucination_gate 执行失败: %s", e)
            return 1.0, ""

        verdict = ""

        if score < self.LOW_THRESHOLD:
            verdict = "低注意力: 可能幻觉"
        elif score > self.HIGH_THRESHOLD:
            verdict = "注意力过饱和: 可能过拟合"

        return min(self.MAX_GATE, max(self.MIN_GATE, score)), verdict

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "low_threshold": self.LOW_THRESHOLD,
            "high_threshold": self.HIGH_THRESHOLD,
            "method": "attention-score gating",
        }


__all__ = [
    "validate_output",
    "HallucinationGate",
]
