# -*- coding: utf-8 -*-
"""适应机制管理 Mixin"""

from typing import Dict, Any, List
from common.L1_0_definitions.types.cognitive.adaptation.types import (
    AdaptationStrategy,
    AdaptationMechanismAdaptation
)


from common.L3_0_base import BaseModule
class AdaptationMixin(BaseModule):
    """适应机制管理能力"""

    def _initialize_adaptation_mechanisms(self):
        """初始化适应机制"""
        self.add_adaptation_mechanism(
            "参数优化", AdaptationStrategy.PARAMETER_ADJUSTMENT,
            triggers=["efficiency_low", "performance_degradation"],
            actions=["adjust_parameters"])
        self.add_adaptation_mechanism(
            "架构重构", AdaptationStrategy.ARCHITECTURE_MODIFICATION,
            triggers=["adaptability_crisis", "structural_issues"],
            actions=["modify_architecture"])
        self.add_adaptation_mechanism(
            "知识融合", AdaptationStrategy.KNOWLEDGE_INTEGRATION,
            triggers=["knowledge_gap", "learning_opportunity"],
            actions=["integrate_knowledge"])
        self.add_adaptation_mechanism(
            "行为调整", AdaptationStrategy.BEHAVIOR_CHANGE,
            triggers=["behavioral_issues", "goal_misalignment"],
            actions=["change_behavior"])

    def add_adaptation_mechanism(self, name: str, strategy: AdaptationStrategy,
                                 triggers: List[str], actions: List[str]) -> str:
        """添加适应机制"""
        mechanism_id = f"mechanism_{strategy.value}_{name}"
        mechanism = AdaptationMechanismAdaptation(
            name=name, strategy=strategy, triggers=triggers, actions=actions)
        self.adaptation_mechanisms[mechanism_id] = mechanism
        return mechanism_id

    def get_adaptation_mechanisms(self) -> Dict[str, AdaptationMechanismAdaptation]:
        """获取适应机制"""
        return self.adaptation_mechanisms.copy()

    def apply_adaptation(self, adaptation_type: str) -> Dict[str, Any]:
        """应用适应措施"""
        for mechanism_id, mechanism in self.adaptation_mechanisms.items():
            if mechanism.name == adaptation_type:
                result = mechanism.execute(self.system_state)
                return {
                    'success': True, 'mechanism': mechanism.name,
                    'strategy': mechanism.strategy.value, 'results': result}
        return {'success': False, 'error': f"未知的适应类型: {adaptation_type}"}

    def _identify_needed_adaptations(self, evaluation) -> List[str]:
        """识别需要的适应措施"""
        adaptations = []
        if evaluation.performance_metrics.get('processing_time', 0) > 0.5:
            adaptations.append("优化处理算法")
        if evaluation.capability_assessment.get('decision_making', 1.0) < 0.6:
            adaptations.append("改进决策系统")
        if evaluation.goal_progress.get('learning_goal', 1.0) < 0.4:
            adaptations.append("增加学习资源")
        return adaptations