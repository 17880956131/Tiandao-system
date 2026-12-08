from typing import Any  # auto-added
# -*- coding: utf-8 -*-
"""三线并行验证类型定义

三线分工 (对齐 视觉→认知→语言 全链路):
  COGNITIVE_FREQUENCY — 视觉感知→认知矩阵频率波动 (VisualCognitivePipeline 输出)
  KNOWLEDGE_GRAPH     — 知识图谱概念激活 (概念属性/分类/关系)
  NEURAL_CIRCUIT      — 四头Transformer神经回路状态 (hidden_state + 注意力权重)

这三条线从不维度共同验证同一感知输入，确保:
  - 频率线: 能量/熵/注意力/波动模式 与 预期一致
  - 知识线: 概念激活 与 已知知识对齐
  - 回路线: Transformer隐藏状态 与 认知编码一致
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List
from enum import Enum
import time


import logging
_logger = logging.getLogger(__name__)
class VerificationLineType(str, Enum):
    """验证线类型 — 对齐 视觉→认知→语言 全链路三层"""
    COGNITIVE_FREQUENCY = "COGNITIVE_FREQUENCY"
    KNOWLEDGE_GRAPH = "KNOWLEDGE_GRAPH"
    NEURAL_CIRCUIT = "NEURAL_CIRCUIT"


class VerificationScenario(str, Enum):
    """验证场景"""
    DEFAULT = "DEFAULT"
    MEDICAL_DIAGNOSIS = "MEDICAL_DIAGNOSIS"
    AUTONOMOUS_DRIVING = "AUTONOMOUS_DRIVING"
    FINANCIAL_ANALYSIS = "FINANCIAL_ANALYSIS"
    SECURITY_CHECK = "SECURITY_CHECK"
    EDUCATION = "EDUCATION"


@dataclass
class VerificationResult:
    """单条验证线的结果"""
    line_type: VerificationLineType
    result_vector: Any
    confidence: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=lambda: time.time())
    corrected_input: 'Any' = None
    passed: 'Any' = None
    scores: 'Any' = None


@dataclass
class ConsistencyCheck:
    """一致性检查结果"""
    passed: bool
    overall_similarity: float
    line_similarities: Dict[str, float]
    contradictions: List[str] = field(default_factory=list)
    suggested_weights: Dict[str, float] = field(default_factory=dict)
    vote: str = ""
    reason: str = ""


@dataclass
class VerificationConfig:
    """验证配置"""
    dim: int = 128
    similarity_threshold: float = 0.7
    confidence_threshold: float = 0.6


# 延迟导入 VerificationReport，避免 L1→L4 金字塔违例
# 在需要时通过 lazy_loading 或 TYPE_CHECKING 导入
try:
    from typing import TYPE_CHECKING
    if TYPE_CHECKING:
        from common.L4_0_engines.infra.sandbox.verifier import VerificationReport
except ImportError as e:
    _logger.debug("模块操作失败: %s", e)


def create_result(line_type: VerificationLineType, result_vector: Any,
                 confidence: float, **kwargs) -> VerificationResult:
    """创建验证结果"""
    return VerificationResult(line_type=line_type, result_vector=result_vector, confidence=confidence, **kwargs)


def create_consistency_check(passed: bool, similarity: float,
                           similarities: Dict[str, float], **kwargs) -> ConsistencyCheck:
    """创建一致性检查结果"""
    return ConsistencyCheck(passed=passed, overall_similarity=similarity,
                          line_similarities=similarities, **kwargs)


# 注：VerificationReport 已移除直接导入，需要时请使用延迟导入
# GenericVerificationReport 别名已在 L4 层定义，避免 L1 层污染
