# -*- coding: utf-8 -*-
"""
递归认知记忆系统 - Recursive Cognition Memory System

包含：MemorySystem 完整实现

继承 BaseMemorySystem 以统一类型层级（规则 C：基类统一管理）。
本类与基类设计哲学不同：
  - 基类用 foundation.memory_system.MemoryItem + 泛型 T
  - 本类用项目内 recursive_cognition_states.MemoryItem（含 timestamp 字段）
  - 本类保留原 API（retrieve_memory/search_memories 等）作为主接口
  - 同时提供基类抽象方法的兼容实现（retrieve/search/get_by_type 等）作为薄包装
"""

from __future__ import annotations

import time
from typing import Dict, Any, List, Optional

from common.L3_0_base.base.entity.memory_system import BaseMemorySystem


class L3RecursiveCognitionMemory(BaseMemorySystem):
    """记忆系统 - 实现完整的记忆存储和检索功能

    继承 BaseMemorySystem 以统一类型层级（isinstance(ms, BaseMemorySystem) == True）。
    原有方法名（retrieve_memory/search_memories 等）保持不变以维持向后兼容。
    基类方法（retrieve/search/get_by_type 等）作为薄包装委托到原方法。
    """

    MEMORY_TYPES = ['EPISODIC', 'SEMANTIC', 'PROCEDURAL', 'WORKING']

    def __init__(self, max_capacity: int = 1000):
        super().__init__(name="RecursiveCognitionMemorySystem", config=None)
        self.max_capacity = max_capacity
        # 覆盖基类存储：使用项目内 MemoryItem 类型
        self._memories: Dict[str, MemoryItem] = {}
        self._memory_index: Dict[str, List[str]] = {
            t: [] for t in self.MEMORY_TYPES}
        self._next_id = 0

    # ─── 原 API（保持向后兼容）──────────────────────────────

    def add_memory(
        self,
        memory_type: str,
        content: str,
        context: Dict[str, Any] = None,
        tags: List[str] = None,
        importance: float = 1.0,
    ) -> str:
        """添加记忆 - 兼容基类签名（接受 tags/importance 但暂不索引）"""
        try:
            from common.L4_1_models.cognitive.recursive.cognition.states import MemoryItem
        except ImportError:
            return ""
        if memory_type not in self.MEMORY_TYPES:
            valid_types = ", ".join(self.MEMORY_TYPES)
            raise ValueError(
                f"无效的记忆类型: {memory_type}，必须是 {valid_types} 之一"
            )
        if len(self._memories) >= self.max_capacity:
            self._evict_oldest_memory()
        memory_id = f"mem_{int(time.time() * 1000)}_{self._next_id}"
        self._next_id += 1
        memory_item = MemoryItem(memory_id, memory_type, content, context or {})
        self._memories[memory_id] = memory_item
        if memory_type not in self._memory_index:
            self._memory_index[memory_type] = []
        self._memory_index[memory_type].append(memory_id)
        return memory_id

    def _evict_oldest_memory(self):
        if not self._memories:
            return
        oldest_id = min(
            self._memories.keys(),
            key=lambda k: self._memories[k].last_access_time
        )
        memory_type = self._memories[oldest_id].memory_type
        del self._memories[oldest_id]
        if memory_type in self._memory_index:
            self._memory_index[memory_type].remove(oldest_id)

    def retrieve_memory(self, memory_id: str) -> Optional[MemoryItem]:
        if memory_id not in self._memories:
            return None
        memory = self._memories[memory_id]
        memory.access_count += 1
        memory.last_access_time = time.time()
        return memory

    def search_memories(self, query: str, memory_type: Optional[str] = None) -> List[MemoryItem]:
        results = []
        query_lower = query.lower()
        for memory in self._memories.values():
            if memory_type and memory.memory_type != memory_type:
                continue
            if query_lower in memory.content.lower():
                results.append(memory)
        return sorted(results, key=lambda m: m.access_count, reverse=True)

    def get_memory_by_type(self, memory_type: str) -> List[MemoryItem]:
        if memory_type not in self._memory_index:
            return []
        memory_list = []
        for mid in self._memory_index[memory_type]:
            if mid in self._memories:
                memory_list.append(self._memories[mid])
        return memory_list

    def get_recent_memories(self, limit: int = 10) -> List[MemoryItem]:
        all_memories = list(self._memories.values())
        all_memories.sort(key=lambda m: m.timestamp, reverse=True)
        return all_memories[:limit]

    def get_memory_stats(self) -> Dict[str, Any]:
        type_counts = {}
        for memory_type in self.MEMORY_TYPES:
            type_counts[memory_type] = len(
                self._memory_index.get(memory_type, [])
            )
        total_accesses = sum(m.access_count for m in self._memories.values())
        if self.max_capacity > 0:
            capacity_usage = len(self._memories) / self.max_capacity
        else:
            capacity_usage = 0
        return {
            'total_memories': len(self._memories),
            'by_type': type_counts,
            'total_accesses': total_accesses,
            'capacity_usage': capacity_usage
        }

    def clear_memories(self, memory_type: Optional[str] = None):
        if memory_type:
            if memory_type in self._memory_index:
                for memory_id in self._memory_index[memory_type]:
                    if memory_id in self._memories:
                        del self._memories[memory_id]
                self._memory_index[memory_type] = []
        else:
            self._memories.clear()
            self._memory_index.clear()

    # ─── 基类 API 兼容包装（薄委托到原方法）──────────────────

    def retrieve(self, memory_id: str) -> Optional[MemoryItem]:
        """基类 API - 委托到 retrieve_memory"""
        return self.retrieve_memory(memory_id)

    def search(self, query: str, limit: int = 10,
               memory_type: Optional[str] = None) -> List[MemoryItem]:
        """基类 API - 委托到 search_memories（limit 在原实现中未启用）"""
        results = self.search_memories(query, memory_type=memory_type)
        return results[:limit] if limit else results

    def get_by_type(self, memory_type: str) -> List[MemoryItem]:
        """基类 API - 委托到 get_memory_by_type"""
        return self.get_memory_by_type(memory_type)

    def get_by_tag(self, tag: str) -> List[MemoryItem]:
        """基类 API - 本类未维护 tag 索引，返回空列表"""
        return []

    def get_stats(self) -> Dict[str, Any]:
        """基类 API - 委托到 get_memory_stats"""
        return self.get_memory_stats()

    def clear(self) -> None:
        """基类 API - 委托到 clear_memories（清空全部）"""
        self.clear_memories()

    def remove(self, memory_id: str) -> bool:
        """基类 API - 删除单条记忆"""
        if memory_id not in self._memories:
            return False
        memory_type = self._memories[memory_id].memory_type
        del self._memories[memory_id]
        if memory_type in self._memory_index:
            if memory_id in self._memory_index[memory_type]:
                self._memory_index[memory_type].remove(memory_id)
        return True


# [Phase 6.5 P3 T10] 别名兼容：__all__ 声明 MemorySystem 但未定义
# 实际类名为 L3RecursiveCognitionMemory，此处补全别名
MemorySystem = L3RecursiveCognitionMemory

__all__ = ['MemorySystem', 'L3RecursiveCognitionMemory']
