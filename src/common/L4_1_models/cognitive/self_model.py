# -*- coding: utf-8 -*-
"""自我模型模块 - SelfModel，实现自我认知和目标管理"""


import time
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from enum import Enum


from common.L1_0_definitions.types.cognitive.self_model_types import GoalType, ValueType

from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)


@dataclass
class Goal:
    name: str
    type: GoalType
    priority: float = 0.5
    target_value: float = 1.0
    current_value: float = 0.0
    deadline: Optional[float] = None
    dependencies: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def update_progress(self, value: float):
        self.current_value = value
        self.updated_at = time.time()

    def get_progress(self) -> float:
        if self.target_value == 0:
            return 0.0
        return min(self.current_value / self.target_value, 1.0)

    def is_completed(self) -> bool:
        return self.get_progress() >= 1.0


@dataclass
class Value:
    name: str
    type: ValueType
    weight: float = 0.5
    current_fulfillment: float = 0.5
    importance: float = 0.5

    def update_fulfillment(self, value: float):
        self.current_fulfillment = max(0.0, min(1.0, value))


@dataclass
class Capability:
    name: str
    level: float = 0.5
    confidence: float = 0.5
    learning_rate: float = 0.01
    last_used: float = field(default_factory=time.time)

    def update_level(self, improvement: float):
        self.level = max(0.0, min(1.0, self.level + improvement))
        self.last_used = time.time()


class SelfIdentity(BaseModule):
    def __init__(self):
        self.name = "Tiandao"
        self.type = "Cognitive System"
        self.version = "2.0"
        self.purpose = "实现通用人工智能,具备认知意识能力"
        self.mission = "通过递归认知和自我进化,不断提升智能水平"
        self.traits = ["递归反思", "自我修正", "目标驱动", "能量管理", "风险评估"]
        self.voice: Optional[Dict[str, Any]] = None   # 自我音色档案（"我是谁"携带"我的声音"）

    def get_identity(self) -> Dict[str, Any]:
        if self.voice is None:
            self.voice = self._load_voice_profile()
        return {
            'name': self.name,
            'type': self.type,
            'version': self.version,
            'purpose': self.purpose,
            'mission': self.mission,
            'traits': self.traits,
            'voice_profile': self.voice or {},
        }

    @staticmethod
    def _load_voice_profile() -> Optional[Dict[str, Any]]:
        """从自我音色身份读取当前音色档案（L8：读不到返回 None，零回归）"""
        try:
            from common.L4_0_engines.cognitive.self_voice_identity import (
                SelfVoiceIdentity)
            return SelfVoiceIdentity.get_instance().get_timbre() or None
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("_load_voice_profile 执行失败: %s", e)
            return None


class L4CognitiveSelfModel(BaseModule):
    """自我模型"""

    def __init__(self):
        self.identity = SelfIdentity()
        self.goals: Dict[str, Goal] = {}
        self.values: Dict[str, Value] = {}
        self.capabilities: Dict[str, Capability] = {}
        self._initialize_defaults()

    def _initialize_defaults(self):
        self.add_value("安全", ValueType.SAFETY, weight=0.95, importance=1.0)
        self.add_value("效率", ValueType.EFFICIENCY, weight=0.8, importance=0.8)
        self.add_value("准确", ValueType.ACCURACY, weight=0.75, importance=0.9)
        self.add_value("创造", ValueType.CREATIVITY, weight=0.6, importance=0.7)
        self.add_value("适应", ValueType.ADAPTABILITY,
                       weight=0.7, importance=0.8)

        self.add_capability("感知处理", level=0.85)
        self.add_capability("语言理解", level=0.9)
        self.add_capability("决策制定", level=0.8)
        self.add_capability("记忆管理", level=0.85)
        self.add_capability("自我反思", level=0.7)

        self.add_goal("优化系统性能", GoalType.PERFORMANCE, priority=0.9,
                      target_value=0.95, current_value=0.8)
        self.add_goal("收集感知数据", GoalType.DATA_COLLECTION,
                      priority=0.8, target_value=1.0, current_value=0.7)
        self.add_goal("处理用户输入", GoalType.INTERACTION, priority=0.7,
                      target_value=0.9, current_value=0.75)
        self.add_goal("持续学习进化", GoalType.LEARNING, priority=0.6,
                      target_value=1.0, current_value=0.5)

    def add_goal(self, name: str, type: GoalType, **kwargs) -> str:
        goal_id = f"goal_{int(time.time() * 1000)}_{len(self.goals)}"
        self.goals[goal_id] = Goal(name=name, type=type, **kwargs)
        return goal_id

    def update_goal_progress(self, goal_id: str, progress: float) -> bool:
        if goal_id in self.goals:
            self.goals[goal_id].update_progress(progress)
            return True
        return False

    def get_priority_goals(self, limit: int = 5) -> List[Goal]:
        sorted_goals = sorted(
            self.goals.values(),
            key=lambda g: g.priority * (1 - g.get_progress()),
            reverse=True,
        )
        return sorted_goals[:limit]

    def add_value(self, name: str, type: ValueType, **kwargs) -> str:
        value_id = f"value_{type.value}_{name}"
        self.values[value_id] = Value(name=name, type=type, **kwargs)
        return value_id

    def add_capability(self, name: str, **kwargs) -> str:
        capability_id = f"capability_{name}"
        self.capabilities[capability_id] = Capability(name=name, **kwargs)
        return capability_id

    def update_self_model(self, experience: Dict[str, Any]):
        if experience.get('success') and 'capabilities' in experience:
            for cap_name, improvement in experience['capabilities'].items():
                self._improve_capability(cap_name, improvement)

    def _improve_capability(self, capability_name: str, improvement: float):
        for capability in self.capabilities.values():
            if capability.name == capability_name:
                capability.update_level(improvement)
                break

    def evaluate_self(self) -> Dict[str, Any]:
        total_progress = sum(g.get_progress() for g in self.goals.values())
        avg_progress = total_progress / len(self.goals) if self.goals else 0.0

        total_capability = sum(c.level for c in self.capabilities.values())
        avg_capability = total_capability / \
            len(self.capabilities) if self.capabilities else 0.0

        total_fulfillment = sum(
            v.current_fulfillment * v.weight for v in self.values.values())
        total_weight = sum(v.weight for v in self.values.values())
        avg_fulfillment = total_fulfillment / total_weight if total_weight > 0 else 0.0

        return {
            'goal_progress': avg_progress,
            'capability_level': avg_capability,
            'value_fulfillment': avg_fulfillment,
            'overall_health': avg_progress * 0.4 + avg_capability * 0.3 + avg_fulfillment * 0.3,
        }
