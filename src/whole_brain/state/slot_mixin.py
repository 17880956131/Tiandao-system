# -*- coding: utf-8 -*-
"""
天道系统 — 脑状态槽位管理 Mixin
================================================
BrainStateSlotMixin: BrainStateManager 的工作记忆槽位管理扩展

提取自 brain_state.py（P168 长文件拆分，2026-09-19）
原位置：src/whole_brain/state/brain_state.py 行 577-750
"""
import logging
from typing import Any, Dict, List, Optional, Set, TYPE_CHECKING

logger = logging.getLogger(__name__)


class BrainStateSlotMixin:
    """脑状态槽位管理 Mixin

    负责：
    - add_slot: 添加工作记忆槽
    - update_slot: 更新槽位
    - remove_slot: 移除槽位
    - get_active_slots: 获取活跃槽位
    - prune_slots: 槽位修剪
    """

    def add_slot(self, region_id: str, slot: Any) -> Optional[str]:
        """W3：向指定脑区添加工作记忆槽

        Args:
            region_id: 脑区标识（BR5 或名称）
            slot: WorkingMemorySlot 实例或可转换为 slot 的 Dict

        Returns:
            slot_id 或 None（失败时）
        """
        resolved = self._resolve_region_id(region_id)
        if resolved is None:
            logger.warning("add_slot: 未知脑区 %s", region_id)
            return None

        region = self._regions[resolved]

        # 支持 dict 或对象
        if isinstance(slot, dict):
            slot_id = slot.get("slot_id", f"slot_{len(region.slots)}_{id(slot)}")
        else:
            slot_id = getattr(slot, "slot_id", f"slot_{len(region.slots)}_{id(slot)}")

        region.slots[slot_id] = slot
        region.active_slot_count = len(region.slots)

        # 触发价值驱动修剪
        if self.value_pruning_enabled and len(region.slots) > self._max_slots_per_region:
            self.prune_slots(resolved, max_slots=self._max_slots_per_region)

        logger.debug("add_slot: %s -> %s (共 %d 槽)", slot_id, resolved, len(region.slots))
        return slot_id

    def update_slot(self, region_id: str, slot_id: str,
                    updates: Dict[str, Any]) -> bool:
        """更新指定槽位的字段"""
        resolved = self._resolve_region_id(region_id)
        if resolved is None:
            return False

        region = self._regions[resolved]
        if slot_id not in region.slots:
            return False

        slot = region.slots[slot_id]

        # dict 类型直接更新
        if isinstance(slot, dict):
            slot.update(updates)
            return True

        # 对象类型更新属性
        for k, v in updates.items():
            if hasattr(slot, k):
                setattr(slot, k, v)
        return True

    def remove_slot(self, region_id: str, slot_id: str) -> bool:
        """移除指定槽位"""
        resolved = self._resolve_region_id(region_id)
        if resolved is None:
            return False

        region = self._regions[resolved]
        if slot_id in region.slots:
            del region.slots[slot_id]
            region.active_slot_count = len(region.slots)
            logger.debug("remove_slot: %s from %s", slot_id, resolved)
            return True
        return False

    def get_active_slots(self, region_id: str,
                        filter_active: bool = True) -> List[Any]:
        """获取指定脑区的活跃槽位列表"""
        resolved = self._resolve_region_id(region_id)
        if resolved is None:
            return []

        region = self._regions[resolved]
        slots = list(region.slots.values())

        if filter_active:
            slots = [s for s in slots if getattr(s, "is_active", True)]

        return slots

    def prune_slots(self, region_id: str, max_slots: int = 20,
                   strategy: str = "value") -> int:
        """修剪槽位：移除低价值/旧槽位，控制内存占用

        Args:
            region_id: 脑区标识
            max_slots: 最大保留槽位数
            strategy: 修剪策略 ("value" 价值驱动 / "fifo" 先进先出)

        Returns:
            移除的槽位数
        """
        resolved = self._resolve_region_id(region_id)
        if resolved is None:
            return 0

        region = self._regions[resolved]
        slots = region.slots

        if len(slots) <= max_slots:
            return 0

        removed = 0
        if strategy == "value" and self.value_pruning_enabled:
            # 价值驱动：按 value_score 排序，移除最低的
            sorted_slots = sorted(
                slots.items(),
                key=lambda x: getattr(x[1], "value_score", 0.5)
            )
            to_remove = len(slots) - max_slots
            for slot_id, _ in sorted_slots[:to_remove]:
                del slots[slot_id]
                removed += 1
        else:
            # FIFO：移除最早的
            to_remove = len(slots) - max_slots
            for i, slot_id in enumerate(list(slots.keys())[:to_remove]):
                del slots[slot_id]
                removed += 1

        region.active_slot_count = len(slots)
        logger.debug("prune_slots: %s 移除 %d 槽 (剩 %d)", resolved, removed, len(slots))
        return removed
