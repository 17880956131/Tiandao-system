# -*- coding: utf-8 -*-
"""底层反思核心 Mixin — 元规则评估、推荐生成"""

import time
from typing import Dict, Any


from common.L3_0_base import BaseModule
class ReflectionMixin(BaseModule):
    """反思能力 — 单层反思 + 建议生成"""

    def _reflect_at_depth(self, depth: int, system_state: Dict[str, Any]) -> Dict[str, Any]:
        """在特定深度进行反思"""
        reflection_result = {
            'depth': depth, 'timestamp': time.time(),
            'evaluations': [], 'issues': [], 'recommendations': []}
        for rule_id, rule in self.system_rules.items():
            if rule.enabled and rule.evaluate(system_state):
                evaluation = {
                    'rule_id': rule_id, 'rule_name': rule.name,
                    'rule_type': rule.type.value, 'priority': rule.priority,
                    'action': rule.action}
                reflection_result['evaluations'].append(evaluation)
                if rule.priority > 0.7:
                    reflection_result['issues'].append({
                        'type': rule.type.value,
                        'description': f"违反规则: {rule.name}",
                        'severity': rule.priority})
        if reflection_result['issues']:
            for issue in reflection_result['issues']:
                recommendation = self._generate_recommendation(issue, system_state)
                reflection_result['recommendations'].append(recommendation)
        return reflection_result

    def _generate_recommendation(self, issue: Dict[str, Any],
                                 system_state: Dict[str, Any]) -> Dict[str, Any]:
        """生成改进建议"""
        issue_type = issue['type']
        if issue_type == 'safety':
            return {'type': 'immediate_action',
                    'description': '执行安全协议,暂停危险操作', 'priority': 1.0}
        elif issue_type == 'efficiency':
            return {'type': 'optimization',
                    'description': '优化资源分配,调整算法参数', 'priority': 0.8}
        elif issue_type == 'adaptability':
            return {'type': 'adaptation',
                    'description': '更新模型架构,增强适应性', 'priority': 0.7}
        elif issue_type == 'learning':
            return {'type': 'learning',
                    'description': '增加训练数据,提高学习率', 'priority': 0.6}
        elif issue_type == 'creativity':
            return {'type': 'innovation',
                    'description': '引入新的思维模式和方法', 'priority': 0.5}
        return {'type': 'general',
                'description': '监控系统状态,准备进一步分析', 'priority': 0.4}