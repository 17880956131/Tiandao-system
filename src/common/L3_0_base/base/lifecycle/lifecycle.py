# -*- coding: utf-8 -*-
"""
生命周期管理基类

提炼自 NeuronLifecycleManager 等生命周期类的共同模式。

所有具有生命周期管理的系统（神经元、模块、服务、组件等）都应继承自此基类，
通过统一的生命周期状态机实现动态生长、休眠、死亡等行为。
"""

from abc import abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set

from ..module.module import BaseModule


class LifecycleState(Enum):
    """生命周期状态枚举

    通用的六状态模型，适用于神经元、模块、服务等各类实体：
    GROWING → ACTIVE → DORMANT → ACTIVE（可循环）
                     ↓
                   DYING → DEAD（终态）
    """
    GROWING = "growing"
    ACTIVE = "active"
    DORMANT = "dormant"
    DYING = "dying"
    DEAD = "dead"


@dataclass
class LifecycleEntity:
    """生命周期实体基类

    所有具有生命周期的实体（神经元、模块实例等）都应继承自此结构，
    保证生命周期管理器能统一管理。
    """
    entity_id: int
    state: LifecycleState = LifecycleState.GROWING
    creation_time: float = 0.0
    last_active_time: float = 0.0
    total_active_steps: int = 0
    fitness: float = 0.0
    energy: float = 1.0
    age: int = 0
    performance_history: List[float] = field(default_factory=list)
    energy_history: List[float] = field(default_factory=list)

    def is_alive(self) -> bool:
        """是否存活（非DEAD状态）"""
        return self.state != LifecycleState.DEAD

    def is_active(self) -> bool:
        """是否活跃（ACTIVE或GROWING状态）"""
        return self.state in (LifecycleState.ACTIVE, LifecycleState.GROWING)


class BaseLifecycleManager(BaseModule):
    """生命周期管理器基类 — 统一实体生命周期管理

    提供生命周期管理的标准接口：
    - update(): 更新单个实体的生命周期状态
    - prune(): 清理死亡实体
    - grow(): 生长新实体
    - get_statistics(): 获取生命周期统计

    子类只需实现 _decide_state_transition()、_should_grow() 等决策方法，
    上层模块通过统一接口管理各类实体的生命周期。

    适用范围：
    - 神经元生命周期管理
    - 模块实例生命周期管理
    - 服务实例生命周期管理
    - 连接/突触的生命周期管理
    """

    def __init__(
        self,
        initial_count: int = 100,
        max_count: int = 1000,
        min_count: int = 10,
        name: str = 'BaseLifecycleManager',
    ):
        super().__init__(name=name)
        self.initial_count = initial_count
        self.max_count = max_count
        self.min_count = min_count
        self.entities: Dict[int, LifecycleEntity] = {}
        self.next_entity_id = initial_count
        self.growth_cycle = 0
        self._initialize_entities()

    def _initialize_entities(self) -> None:
        """初始化实体（GROWING状态）"""
        for i in range(self.initial_count):
            self.entities[i] = LifecycleEntity(
                entity_id=i,
                state=LifecycleState.GROWING,
                energy=0.8,
            )

    @abstractmethod
    def _decide_state_transition(self, entity: LifecycleEntity) -> LifecycleState:
        """决定状态转移 — 子类必须实现

        根据实体的当前状态、适应度、能量、年龄等指标，
        计算下一个生命周期状态。

        Args:
            entity: 生命周期实体

        Returns:
            新的生命周期状态
        """
        ...

    def update_entity(
        self,
        entity_id: int,
        activity: float,
        performance: float,
        data_relevance: float = 0.5,
    ) -> None:
        """更新单个实体的生命周期状态

        Args:
            entity_id: 实体ID
            activity: 活跃度（0-1）
            performance: 表现值（0-1）
            data_relevance: 数据相关性（0-1）
        """
        if entity_id not in self.entities:
            return

        entity = self.entities[entity_id]
        entity.age += 1

        entity.performance_history.append(performance)
        entity.energy_history.append(entity.energy)
        if len(entity.performance_history) > 100:
            entity.performance_history.pop(0)
            entity.energy_history.pop(0)

        if activity > 0:
            entity.total_active_steps += 1
            entity.last_active_time = float(entity.age)

        entity.fitness = self._compute_fitness(entity, activity, performance, data_relevance)
        entity.energy = self._compute_energy(entity, activity, data_relevance)

        new_state = self._decide_state_transition(entity)
        entity.state = new_state

    def _compute_fitness(
        self,
        entity: LifecycleEntity,
        activity: float,
        performance: float,
        data_relevance: float,
    ) -> float:
        """计算适应度（默认实现，可覆盖）

        默认权重：表现 40% + 活跃度 40% + 数据相关 20%
        """
        recent_perf = (sum(entity.performance_history[-20:]) / 20
                       if len(entity.performance_history) >= 20 else performance)
        return 0.4 * activity + 0.4 * recent_perf + 0.2 * data_relevance

    def _compute_energy(
        self,
        entity: LifecycleEntity,
        activity: float,
        data_relevance: float,
    ) -> float:
        """计算能量变化（默认实现，可覆盖）

        活动消耗能量，数据相关补充能量
        """
        consumption = 0.01 * activity
        gain = 0.05 * data_relevance
        return max(0.0, min(1.0, entity.energy - consumption + gain))

    def prune_dead(self) -> int:
        """清理死亡实体

        Returns:
            清理的实体数量
        """
        dead_ids = [
            eid for eid, e in self.entities.items()
            if e.state == LifecycleState.DEAD
        ]
        for dead_id in dead_ids:
            self._on_entity_death(dead_id)
            del self.entities[dead_id]
        return len(dead_ids)

    def _on_entity_death(self, entity_id: int) -> None:
        """实体死亡时的回调（子类可覆盖）

        用于清理关联资源（如突触、连接等）
        """
        pass

    def grow(self, count: int = 10) -> int:
        """生长新实体

        Args:
            count: 计划生长的数量

        Returns:
            实际生长的数量
        """
        current = len(self.entities)
        available = self.max_count - current
        actual = min(count, available)

        for i in range(actual):
            new_id = self.next_entity_id
            self.next_entity_id += 1
            self.entities[new_id] = LifecycleEntity(
                entity_id=new_id,
                state=LifecycleState.GROWING,
                energy=0.8,
            )

        self.growth_cycle += 1
        return actual

    def maintain(self, grow_count: int = 5, prune: bool = True) -> Dict[str, int]:
        """执行一次完整的生命周期维护

        包括：清理死亡 + 生长新实体

        Args:
            grow_count: 计划生长的数量
            prune: 是否清理死亡实体

        Returns:
            维护结果统计
        """
        result = {'pruned': 0, 'grown': 0}
        if prune:
            result['pruned'] = self.prune_dead()
        if len(self.entities) < self.max_count:
            result['grown'] = self.grow(grow_count)
        return result

    def get_active_ids(self) -> List[int]:
        """获取所有活跃实体的ID列表"""
        return [
            eid for eid, e in self.entities.items()
            if e.is_active()
        ]

    def get_alive_ids(self) -> List[int]:
        """获取所有存活实体的ID列表"""
        return [
            eid for eid, e in self.entities.items()
            if e.is_alive()
        ]

    def get_statistics(self) -> Dict[str, Any]:
        """获取生命周期统计信息

        Returns:
            统计信息字典
        """
        states = [e.state for e in self.entities.values()]
        state_counts = {s: states.count(s) for s in LifecycleState}

        if not self.entities:
            return {
                'total': 0,
                'state_distribution': {},
                'avg_fitness': 0.0,
                'avg_energy': 0.0,
                'avg_age': 0,
                'growth_cycle': self.growth_cycle,
            }

        avg_fitness = sum(e.fitness for e in self.entities.values()) / len(self.entities)
        avg_energy = sum(e.energy for e in self.entities.values()) / len(self.entities)
        avg_age = sum(e.age for e in self.entities.values()) / len(self.entities)

        return {
            'total': len(self.entities),
            'state_distribution': {s.value: c for s, c in state_counts.items()},
            'avg_fitness': avg_fitness,
            'avg_energy': avg_energy,
            'avg_age': avg_age,
            'growth_cycle': self.growth_cycle,
            'max_count': self.max_count,
            'min_count': self.min_count,
        }


__all__ = [
    'LifecycleState',
    'LifecycleEntity',
    'BaseLifecycleManager',
]
