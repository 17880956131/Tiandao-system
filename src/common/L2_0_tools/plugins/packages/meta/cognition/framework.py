# -*- coding: utf-8 -*-
"""
元认知框架
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import logging
from typing import Dict, Any, Optional
from .types import MetaCognitionConfig, MetaRule, MetaRuleType
from .self.evaluation import SelfEvaluationModule
from .adaptation import AdaptationMechanismAdaptationL2 as AdaptationMechanism


class MetaCognitionFramework(ToolBase):
    """元认知框架"""

    def __init__(self, config: Optional[MetaCognitionConfig] = None):
        self.logger = logging.getLogger('MetaCognitionFramework')
        self.config = config or MetaCognitionConfig()
        self.self_evaluation = SelfEvaluationModule()
        self.adaptation = AdaptationMechanism()
        self.rules: Dict[str, MetaRule] = {}

    def add_rule(self, rule: MetaRule) -> bool:
        """添加元规则"""
        if len(self.rules) >= self.config.max_rules:
            return False
        self.rules[rule.rule_id] = rule
        return True

    def get_rule(self, rule_id: str) -> Optional[MetaRule]:
        """获取元规则"""
        return self.rules.get(rule_id)

    def update_rule_effectiveness(self, rule_id: str, effectiveness: float):
        """更新规则有效性"""
        if rule_id in self.rules:
            rule = self.rules[rule_id]
            rule.effectiveness = (
                rule.effectiveness * rule.usage_count + effectiveness
            ) / (rule.usage_count + 1)
            rule.usage_count += 1

    def select_rule(self, context: Dict[str, Any]) -> Optional[MetaRule]:
        """选择元规则"""
        if not self.rules:
            return None

        applicable_rules = [
            rule for rule in self.rules.values()
            if self._is_rule_applicable(rule, context)
        ]

        if not applicable_rules:
            return None

        return max(applicable_rules, key=lambda r: r.effectiveness * r.priority)

    def _is_rule_applicable(self, rule: MetaRule, context: Dict[str, Any]) -> bool:
        """检查规则是否适用"""
        for condition in rule.conditions:
            if condition not in str(context):
                return False
        return True

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "total_rules": len(self.rules),
            "rules_by_type": {
                rtype.value: sum(1 for r in self.rules.values()
                                 if r.rule_type == rtype)
                for rtype in MetaRuleType
            },
            "avg_effectiveness": (
                sum(r.effectiveness for r in self.rules.values()) / len(self.rules)
                if self.rules else 0.0
            )
        }
