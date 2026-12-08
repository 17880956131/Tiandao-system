# -*- coding: utf-8 -*-
"""执行代理系统 (ExecutionAgency)

与天道 (Tiandao) 同级的 C4 独立业务系统（L6 业务层）。
负责 VM 沙箱、执行代理、任务调度等能力。

[架构-品牌分离] 本目录是规范入口（arch_name: ExecutionAgency）。
品牌层 systems.tianbing 仅作向后兼容再导出薄壳。
"""
from common.L3_0_base import BaseBusinessSystem

from systems.execution_agency.army import TianbingAgent, TianbingArmy
from systems.execution_agency.scheduler import TianbingScheduler, TaskPriority


class ExecutionAgencySystem(BaseBusinessSystem):
    """执行代理系统 — 执行代理统一编排器"""

    def __init__(self, config=None, max_concurrent: int = 4):
        self._max_concurrent = max_concurrent
        super().__init__(name="execution_agency_system", config=config)

    def _init_components(self) -> None:
        self.army = TianbingArmy(max_concurrent=self._max_concurrent)
        self.register_component("army", self.army)

    def _bind_components(self) -> None:
        pass

    def deploy_task(self, task, fn=None, *args, **kwargs):
        """部署并执行一个任务（便捷入口）"""
        agent = self.army.deploy(task)
        if fn is not None:
            self.army.execute(agent.agent_id, fn, *args, **kwargs)
        return agent.agent_id

    def get_army_status(self):
        return self.army.get_army_status()


# 向后兼容别名（品牌名 → 中性名）
TianbingSystem = ExecutionAgencySystem


__all__ = [
    "TianbingAgent",
    "TianbingArmy",
    "TianbingScheduler",
    "TaskPriority",
    "TianbingSystem",
    "ExecutionAgencySystem",
]
