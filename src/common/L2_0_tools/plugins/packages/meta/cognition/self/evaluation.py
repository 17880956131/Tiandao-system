# -*- coding: utf-8 -*-
"""
自我评估模块
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import time
import logging
from typing import Dict, List, Optional
from common.L1_0_definitions.types.meta.cognition_types import SelfEvaluation


class SelfEvaluationModule(ToolBase):
    """自我评估模块"""

    def __init__(self):
        self.logger = logging.getLogger('SelfEvaluationModule')
        self.evaluations: List[SelfEvaluation] = []
        self.current_scores: Dict[str, float] = {}

    def evaluate(
        self, aspect: str, score: float, confidence: float = 1.0
    ) -> SelfEvaluation:
        """执行评估"""
        evaluation = SelfEvaluation(
            evaluation_id=f"eval_{len(self.evaluations)}",
            timestamp=time.time(),
            aspect=aspect,
            score=score,
            confidence=confidence
        )
        self.evaluations.append(evaluation)
        self.current_scores[aspect] = score
        return evaluation

    def add_feedback(
        self, evaluation_id: str, feedback: str, suggestions: List[str]
    ) -> bool:
        """添加反馈"""
        for eval in self.evaluations:
            if eval.evaluation_id == evaluation_id:
                eval.feedback = feedback
                eval.improvement_suggestions = suggestions
                return True
        return False

    def get_latest_evaluation(self, aspect: str) -> Optional[SelfEvaluation]:
        """获取最新的评估"""
        aspect_evals = [e for e in self.evaluations if e.aspect == aspect]
        if aspect_evals:
            return aspect_evals[-1]
        return None

    def get_average_score(self, aspect: str) -> float:
        """获取平均分数"""
        aspect_evals = [e for e in self.evaluations if e.aspect == aspect]
        if not aspect_evals:
            return 0.0
        return sum(e.score for e in aspect_evals) / len(aspect_evals)

    def get_all_aspects(self) -> List[str]:
        """获取所有评估的方面"""
        return list(set(e.aspect for e in self.evaluations))
