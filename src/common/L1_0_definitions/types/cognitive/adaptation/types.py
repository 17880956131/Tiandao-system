# -*- coding: utf-8 -*-
"""认知适应类型定义"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, Any, List, Callable


class AdaptationStrategy(Enum):
    """适应策略枚举"""
    PARAMETER_ADJUSTMENT = "parameter_adjustment"
    ARCHITECTURE_MODIFICATION = "architecture_modification"
    KNOWLEDGE_INTEGRATION = "knowledge_integration"
    BEHAVIOR_CHANGE = "behavior_change"
    ADAPTIVE = 'ADAPTIVE'
    AGGRESSIVE = 'AGGRESSIVE'
    CONSERVATIVE = 'CONSERVATIVE'


# 域前缀别名 — 消除与 meta/cognition_types 的命名歧义
CognitiveAdaptationStrategy = AdaptationStrategy


@dataclass
class AdaptationMechanismAdaptation:
    """适应机制"""
    name: str
    strategy: AdaptationStrategy
    triggers: List[str] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)
    enabled: bool = True

    def execute(self, system_state: Dict[str, Any]) -> Dict[str, Any]:
        results = {"success": True, "actions_performed": []}
        for action in self.actions:
            try:
                results["actions_performed"].append(action)
            except Exception as e:
                results["success"] = False
                results.setdefault("errors", []).append(str(e))
        return results


__all__ = ['AdaptationStrategy', 'AdaptationMechanism', 'AdaptationMechanismAdaptation']


# 别名 — 供 __init__.py 导入
AdaptationMechanism = AdaptationMechanismAdaptation
