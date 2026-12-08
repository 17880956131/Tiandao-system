# -*- coding: utf-8 -*-
"""调度器基类 — 统一任务/事件/资源/学习率等调度器接口

v2.6.0 新增（规则 J：基类共享与概念合并）：
  - 统一 10+ 调度器实现的共同接口
  - 与 unified_core 主循环协同（规则 D 单循环互补架构）:
      * 调度器不创建独立线程
      * schedule() 一次性生成调度计划（任务列表）
      * next_task() 由主循环逐步调用消费
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from common.L3_0_base.base.module.module import BaseModule


class BaseScheduler(BaseModule):
    """调度器基类

    所有具体调度器（任务调度/事件调度/资源调度/学习率调度等）应继承此类,
    并实现抽象方法 `schedule`。不同方向的差异通过 `scheduler_type` 配置区分,
    禁止为每种调度策略创建独立基类（规则 J）。

    与 unified_core 主循环的协同（规则 D 单循环互补架构）:
        - 调度器不创建独立线程, 不实现 worker_loop
        - schedule() 一次性生成调度计划（任务列表）并缓存到 _plan
        - next_task() 由主循环逐步调用消费, 推进内部游标 _cursor

    用法:
        class TaskScheduler(BaseScheduler):
            def __init__(self):
                super().__init__(scheduler_type="task")

            def schedule(self, tasks):
                # 按优先级排序并生成调度计划
                plan = sorted(tasks, key=lambda t: t.get("priority", 0))
                self._plan = plan  # 缓存到内部 _plan
                self._cursor = 0
                return plan
    """

    def __init__(
        self,
        scheduler_type: str = "generic",
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, config=config)
        if not scheduler_type or not isinstance(scheduler_type, str):
            raise ValueError(
                f"scheduler_type 必须为非空字符串, 当前: {scheduler_type}"
            )
        self.scheduler_type = scheduler_type
        # 调度计划（schedule 生成后缓存）
        self._plan: List[Any] = []
        # 当前消费游标（next_task 推进）
        self._cursor: int = 0

    def schedule(self, tasks: List[Any]) -> List[Any]:
        """生成调度计划 — 子类必须实现

        Args:
            tasks: 待调度的任务列表

        Returns:
            调度计划（排序/筛选后的任务列表）

        Note:
            子类应把生成的计划赋值给 self._plan 并重置 self._cursor = 0,
            以便 next_task() 能正确消费。
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 未实现 schedule()"
        )

    def get_scheduler_type(self) -> str:
        """返回调度器类型标识"""
        return self.scheduler_type

    def next_task(self) -> Optional[Any]:
        """获取下一个任务（按调度计划顺序消费）

        Returns:
            下一个任务对象, 无剩余任务时返回 None
        """
        if self._cursor >= len(self._plan):
            return None
        task = self._plan[self._cursor]
        self._cursor += 1
        return task

    def get_pending_count(self) -> int:
        """返回尚未消费的任务数量"""
        return max(0, len(self._plan) - self._cursor)


# P1-2 fix: 打破 L3↔L5 循环导入 — 改为懒加载
# 原: from common.L5_2_services.dynamic_topology.feedback import AdaptiveScheduler
# 现: 通过 get_adaptive_scheduler() 延迟导入，需要时调用即可


def get_adaptive_scheduler():
    """懒加载 AdaptiveScheduler（打破 L3↔L5 循环依赖）"""
    from common.L5_2_services.dynamic_topology.feedback import AdaptiveScheduler
    return AdaptiveScheduler


__all__ = ["BaseScheduler", "get_adaptive_scheduler"]
