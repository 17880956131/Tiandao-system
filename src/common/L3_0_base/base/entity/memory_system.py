# -*- coding: utf-8 -*-
"""
记忆系统基类 - 所有记忆系统的基类

提供统一的记忆存储、检索、搜索、淘汰接口。
所有记忆相关模块都应继承或使用此类。

统一真相源：foundation.L3_0_base.memory_system.BaseMemorySystem
已迁移（继承基类）：
  - tiandao.L4_1_models.cognitive.recursive.cognition_memory.MemorySystem
  - tiandao.L4_1_models.cognitive.verification_integration.MemorySystem（re-export）
保持现状（API 完全不同，强行迁移违反轻量原则）：
  - common.L4_1_models.quantum_cognitive_model.MemorySystem
已重命名（语义不同，RL 经验池非认知记忆）：
  - foundation.L4_1_models.snn.lif_neuron.ExperienceReplayBuffer（旧名 MemorySystem 保留为兼容别名）
已删除（拼写错误的重复实现）：
  - tiandao.L4_1_models.cognitive.quadum_cognitive_model.MemorySystem
"""

import time
import logging
from typing import Dict, Any, List, Optional, TypeVar, Generic
from dataclasses import dataclass, field
from enum import Enum

from common.L3_0_base.base.module.module import BaseModule


class MemoryType(Enum):
    """记忆类型"""
    EPISODIC = "episodic"      # 情景记忆
    SEMANTIC = "semantic"      # 语义记忆
    PROCEDURAL = "procedural"  # 程序记忆
    WORKING = "working"        # 工作记忆
    SHORT_TERM = "short_term"  # 短期记忆
    LONG_TERM = "long_term"    # 长期记忆


class EvictionPolicy(Enum):
    """淘汰策略

    MEM1 参照专项（2026-08-30 F1）：新增 VALUE_BASED 价值驱动淘汰，
    按 importance * recency * confirmation_bonus 综合评分淘汰最低分。
    """
    LRU = "lru"                # 最近最少使用
    FIFO = "fifo"              # 先进先出
    LFU = "lfu"                # 最不经常使用
    TIME_BASED = "time_based"  # 基于时间
    VALUE_BASED = "value_based"  # 价值驱动（MEM1参照：importance*recency*confirmation）


@dataclass
class MemoryItemMemorySystem:
    """记忆项基类

    所有具体记忆项都应继承此类，添加领域特定字段。
    """
    memory_id: str = ""
    memory_type: str = MemoryType.SEMANTIC.value
    content: Any = None
    context: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    last_access_time: float = field(default_factory=time.time)
    access_count: int = 0
    importance: float = 1.0
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def access(self):
        """标记访问"""
        self.access_count += 1
        self.last_access_time = time.time()


T = TypeVar('T', bound=MemoryItemMemorySystem)


class BaseMemorySystem(BaseModule, Generic[T]):
    """记忆系统基类

    提供统一的记忆管理接口：
    - 记忆存储与检索
    - 按类型/标签/关键词搜索
    - 容量管理与淘汰策略
    - 记忆重要性评估

    用法:
        class MyMemorySystem(BaseMemorySystem[MemoryItem]):
            def _compute_similarity(self, query, item) -> float:
                # 计算查询与记忆的相似度
                return similarity_score
    """

    DEFAULT_MEMORY_TYPES = [
        MemoryType.EPISODIC.value,
        MemoryType.SEMANTIC.value,
        MemoryType.PROCEDURAL.value,
        MemoryType.WORKING.value,
    ]

    def __init__(self, name: str = "MemorySystem", config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        config = config or {}

        self.max_capacity: int = config.get("max_capacity", 1000)
        self.eviction_policy: EvictionPolicy = EvictionPolicy(
            config.get("eviction_policy", "lru"))
        self.memory_types: List[str] = config.get(
            "memory_types", self.DEFAULT_MEMORY_TYPES)

        self._memories: Dict[str, T] = {}
        self._type_index: Dict[str, List[str]] = {
            t: [] for t in self.memory_types}
        self._tag_index: Dict[str, List[str]] = {}
        self._next_id = 0

    def _initialize(self):
        """初始化记忆系统"""
        self.logger.info(
            "记忆系统初始化完成，容量: %d, 淘汰策略: %s",
            self.max_capacity, self.eviction_policy.value)

    def add_memory(self, memory_type: str, content: Any,
                   context: Dict[str, Any] = None,
                   tags: List[str] = None,
                   importance: float = 1.0) -> str:
        """添加记忆

        Args:
            memory_type: 记忆类型
            content: 记忆内容
            context: 上下文信息
            tags: 标签列表
            importance: 重要性评分 (0-1)

        Returns:
            记忆ID
        """
        if memory_type not in self._type_index:
            self._type_index[memory_type] = []

        if len(self._memories) >= self.max_capacity:
            self._evict()

        memory_id = self._generate_id()
        item = MemoryItemMemorySystem(
            memory_id=memory_id,
            memory_type=memory_type,
            content=content,
            context=context or {},
            tags=tags or [],
            importance=importance,
        )
        self._memories[memory_id] = item
        self._type_index[memory_type].append(memory_id)

        for tag in tags or []:
            if tag not in self._tag_index:
                self._tag_index[tag] = []
            self._tag_index[tag].append(memory_id)

        self.logger.debug("添加记忆: %s (%s)", memory_id, memory_type)
        return memory_id

    def _generate_id(self) -> str:
        """生成记忆ID"""
        self._next_id += 1
        return f"mem_{int(time.time() * 1000)}_{self._next_id}"

    def retrieve(self, memory_id: str) -> Optional[T]:
        """检索记忆

        Args:
            memory_id: 记忆ID

        Returns:
            记忆项，不存在返回 None
        """
        if memory_id not in self._memories:
            return None
        memory = self._memories[memory_id]
        memory.access()
        return memory

    def remove(self, memory_id: str) -> bool:
        """删除记忆

        Args:
            memory_id: 记忆ID

        Returns:
            是否删除成功
        """
        if memory_id not in self._memories:
            return False
        memory = self._memories.pop(memory_id)

        type_list = self._type_index.get(memory.memory_type, [])
        if memory_id in type_list:
            type_list.remove(memory_id)

        for tag in memory.tags:
            tag_list = self._tag_index.get(tag, [])
            if memory_id in tag_list:
                tag_list.remove(memory_id)

        return True

    def search(self, query: str = None,
               memory_type: str = None,
               tag: str = None,
               limit: int = 20) -> List[T]:
        """搜索记忆

        Args:
            query: 搜索关键词（在 content 中搜索）
            memory_type: 按类型过滤
            tag: 按标签过滤
            limit: 返回数量限制

        Returns:
            匹配的记忆项列表
        """
        candidates = list(self._memories.values())

        if memory_type:
            ids = self._type_index.get(memory_type, [])
            candidates = [self._memories[i] for i in ids if i in self._memories]

        if tag:
            ids = self._tag_index.get(tag, [])
            tag_set = set(ids)
            candidates = [m for m in candidates if m.memory_id in tag_set]

        if query:
            query_lower = query.lower()
            candidates = [
                m for m in candidates
                if query_lower in str(m.content).lower()
            ]

        candidates.sort(key=lambda m: m.access_count, reverse=True)
        return candidates[:limit]

    def get_by_type(self, memory_type: str, limit: int = 100) -> List[T]:
        """按类型获取记忆"""
        ids = self._type_index.get(memory_type, [])
        result = [self._memories[i] for i in ids if i in self._memories]
        return result[:limit]

    def get_by_tag(self, tag: str, limit: int = 100) -> List[T]:
        """按标签获取记忆"""
        ids = self._tag_index.get(tag, [])
        result = [self._memories[i] for i in ids if i in self._memories]
        return result[:limit]

    def _evict(self):
        """淘汰记忆"""
        if not self._memories:
            return

        if self.eviction_policy == EvictionPolicy.LRU:
            oldest_id = min(
                self._memories.keys(),
                key=lambda k: self._memories[k].last_access_time)
        elif self.eviction_policy == EvictionPolicy.FIFO:
            oldest_id = min(
                self._memories.keys(),
                key=lambda k: self._memories[k].created_at)
        elif self.eviction_policy == EvictionPolicy.LFU:
            oldest_id = min(
                self._memories.keys(),
                key=lambda k: (self._memories[k].access_count,
                               self._memories[k].importance))
        elif self.eviction_policy == EvictionPolicy.VALUE_BASED:
            # MEM1 F1：价值驱动淘汰——综合 importance * recency * confirmation_bonus
            import time as _time
            now = _time.time()
            def _value_score(mid):
                m = self._memories[mid]
                age_hours = max(0.0, (now - m.last_access_time) / 3600.0)
                recency = 1.0 / (1.0 + age_hours * 0.1)
                confirmation = min(m.access_count / 10.0, 1.0)
                return m.importance * (0.5 + 0.3 * recency + 0.2 * confirmation)
            oldest_id = min(
                self._memories.keys(),
                key=_value_score)
        else:
            oldest_id = min(
                self._memories.keys(),
                key=lambda k: self._memories[k].created_at)

        self.remove(oldest_id)
        self.logger.debug("淘汰记忆: %s (策略: %s)",
                          oldest_id, self.eviction_policy.value)

    def clear(self):
        """清除所有记忆"""
        self._memories.clear()
        self._type_index = {t: [] for t in self.memory_types}
        self._tag_index.clear()
        self.logger.info("已清除所有记忆")

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        type_counts = {
            t: len(ids) for t, ids in self._type_index.items()
        }
        return {
            "total": len(self._memories),
            "capacity": self.max_capacity,
            "usage_percent": len(self._memories) / self.max_capacity * 100
            if self.max_capacity > 0 else 0,
            "by_type": type_counts,
            "tag_count": len(self._tag_index),
            "eviction_policy": self.eviction_policy.value,
        }

    def __len__(self) -> int:
        return len(self._memories)

    def __contains__(self, memory_id: str) -> bool:
        return memory_id in self._memories
