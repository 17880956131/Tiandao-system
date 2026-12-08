# -*- coding: utf-8 -*-
"""
递归认知核心模块 - Recursive Cognition Cores

包含：MetaCore, CognitiveCore, DriveCore, EmbodiedCore

设计：CognitiveCore 继承 foundation 层 BaseCognitiveCore，统一认知核心
接口（step/process/learn/reason/plan/understand/store_memory），消除与
foundation 层 BaseCognitiveCore 的重复实现。
"""

import time
from typing import Dict, Any, List

from common.L3_0_base.cognitive.core import BaseCognitiveCore
from .memory import MemorySystem


class MetaCore:
    """元神核心 - 自指,矛盾检测,自我修正"""

    def __init__(self):

        self.self_model: Dict[str, Any] = {
            'goals': [],
            'beliefs': [],
            'capabilities': []
        }
        self.reflection_history: List[Dict[str, Any]] = []

    def create_self_mirror(
        self,
        understanding: Dict[str, Any]
    ) -> Dict[str, Any]:
        self_model = {
            'understanding': understanding,
            'self_model': self.self_model,
            'confidence': understanding.get('confidence', 0.5),
            'timestamp': time.time()
        }
        return self_model

    def check_contradictions(
        self,
        self_mirror: Dict[str, Any]
    ) -> List[str]:
        contradictions = []
        self_mirror.get('understanding', {})
        self_model = self_mirror.get('self_model', {})
        confidence = self_mirror.get('confidence', 0.0)
        if confidence < 0.3:
            contradictions.append("置信度过低，可能存在理解错误")
        goals = self_model.get('goals', [])
        if len(goals) > 5:
            contradictions.append("目标数量过多，可能存在冲突")
        beliefs = self_model.get('beliefs', [])
        if len(beliefs) > 10:
            contradictions.append("信念过于复杂，可能存在矛盾")
        return contradictions

    def correct(
        self,
        self_mirror: Dict[str, Any],
        contradictions: List[str]
    ) -> Dict[str, Any]:
        self.reflection_history.append({
            'contradictions': contradictions,
            'timestamp': time.time()
        })
        corrected = self_mirror.copy()
        corrected['corrections_applied'] = len(contradictions)
        corrected['confidence'] = min(
            self_mirror.get('confidence', 0.5) + 0.1, 1.0
        )
        return corrected


class CognitiveCore(BaseCognitiveCore):
    """认知核心 - 理解,记忆存储

    继承 BaseCognitiveCore 获得统一的认知处理接口（step/process/learn/
    reason/plan/understand/store_memory）。本类针对递归认知流程实现了
    understand/store_memory 的具体行为，与原 recursive_cognition 流程
    保持兼容。
    """

    def __init__(self, memory_system=None):
        super().__init__(
            name="RecursiveCognitiveCore",
            # 修复（2026-08-02）：BaseMemorySystem 定义 __len__，空记忆系统 bool=False，
            # `memory_system or MemorySystem()` 会误判为空并新建实例导致注入丢失；
            # 改为显式 None 判断
            memory_system=memory_system if memory_system is not None else MemorySystem()
        )
        self.understanding_cache: Dict[str, Any] = {}

    def understand(self, perception: Any) -> Dict[str, Any]:
        """理解感知输入 - 返回带置信度的结构化结果"""
        result = {
            'perception': perception,
            'confidence': 0.8,
            'timestamp': time.time()
        }
        self.understanding_cache[str(perception)] = result
        return result

    def store_memory(self, perception: Any,
                     plan: Dict[str, Any], result: Any) -> str:
        """存储记忆到 memory_system

        调用 MemorySystem.add_memory(memory_type, content, context) 标准
        接口，避免旧版使用不存在的 add(memory_item) 接口导致的 AttributeError。
        """
        content = f"perception={perception}, plan={plan}, result={result}"
        context = {
            'timestamp': time.time(),
            'perception': perception,
            'plan': plan,
            'result': result
        }
        return self.memory_system.add_memory('EPISODIC', content, context)


class DriveCore:
    """驱神核心 - 计划生成,动机驱动"""

    def __init__(self):
        self.goals: List[Dict[str, Any]] = []

    def generate_plan(self, self_mirror: Dict[str, Any]) -> Dict[str, Any]:
        understanding = self_mirror.get('understanding', {})
        plan = {
            'goal': understanding.get('goal', 'default'),
            'steps': ['step1', 'step2', 'step3'],
            'timestamp': time.time()
        }
        return plan


class EmbodiedCore:
    """具身核心 - 感知,执行"""

    def __init__(self):
        self.energy_level = 1.0

    def perceive(self, input_data: Any) -> Any:
        return {'perceived': input_data, 'timestamp': time.time()}

    def execute(self, plan: Dict[str, Any]) -> Any:
        self.energy_level -= 0.1
        return {'executed': plan, 'success': True, 'timestamp': time.time()}

    def get_state(self) -> Dict[str, Any]:
        return {'energy_level': self.energy_level}


__all__ = [
    'MetaCore', 'CognitiveCore', 'DriveCore', 'EmbodiedCore'
]
