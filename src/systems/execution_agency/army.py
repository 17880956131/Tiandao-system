"""天兵 — 执行代理"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Set

from common.L3_0_base.base.security.module import BaseSecurityModule
from common.L3_0_base.base.stateful.mixin import BaseStatefulMixin
from common.L3_0_base.base.entity.manager import BaseEntityManager

logger = logging.getLogger(__name__)


class TianbingAgent(BaseStatefulMixin):
    VALID_STATUSES: Set[str] = {
        "initialized", "running", "completed", "failed", "destroyed",
    }

    def __init__(self, agent_id: str, task: Dict[str, Any]):
        self._init_state("initialized", entity_id=agent_id)
        self.agent_id = agent_id
        self.task = task
        self.cpu_usage: float = 0.0
        self.memory_mb: float = 0.0
        self.result: Any = None

    def to_dict(self) -> Dict[str, Any]:
        d = self.state_to_dict()
        d.update({
            "cpu": round(self.cpu_usage, 2),
            "memory_mb": round(self.memory_mb, 2),
            "task": self.task.get("name", "unknown"),
        })
        return d


class _AgentManager(BaseEntityManager[TianbingAgent]):
    def _create_entity(self, entity_id: str, **kwargs) -> TianbingAgent:
        return TianbingAgent(agent_id=entity_id, task=kwargs.get('task', {}))


class TianbingArmy(BaseSecurityModule):
    _tiandao_meta = {
        "name": "tianbing_army",
        "brain_region": "supplementary_motor_area",
        "brain_function": "辅助运动区 — 多代理部署与并发执行管理",
        "role": "executor",
        "trainable": False,
        "call_method": "deploy",
        "description": "天兵执行代理集群管理与部署",
    }

    def __init__(self, max_concurrent: int = 4):
        super().__init__("tianbing_army")
        self._max_concurrent = max_concurrent
        self._mgr = _AgentManager(
            name="tianbing_agents",
            max_history=100,
            entity_id_prefix="agent",
        )
        self._init_log("completed", max_size=100, trim_to=50)
        self._init_entities("agents")
        self._init_counter("deployed")
        self._init_counter("completed")

    def deploy(self, task: Dict[str, Any]) -> TianbingAgent:
        with self._lock:
            agent = self._mgr.deploy(
                task=task,
                entity_id=(
                    f"agent_{self._mgr._entity_counter}"
                    f"_{task.get('name', 'task')}"
                ),
            )
            logger.info(
                "agent '%s' deployed: %s",
                agent.agent_id, task.get("name"))
            return agent

    def execute(self, agent_id: str, fn: Callable,
                *args, **kwargs) -> Optional[Any]:
        agent = self._mgr.get(agent_id)
        if agent is None:
            return None
        agent.status = "running"
        try:
            result = fn(*args, **kwargs)
            agent.result = result
            agent.status = "completed"
            self._mgr.record_completion(agent, success=True)
            return result
        except Exception as e:
            agent.status = "failed"
            agent.add_error(str(e))
            self._mgr.record_completion(agent, success=False)
            return None

    def deploy_and_execute(
            self, task: Dict[str, Any],
            fn: Callable, *args, **kwargs) -> str:
        agent = self.deploy(task)
        self.execute(agent.agent_id, fn, *args, **kwargs)
        return agent.agent_id

    def report_health(self, agent_id: str,
                      cpu: float, mem_mb: float) -> None:
        agent = self._mgr.get(agent_id)
        if agent:
            agent.cpu_usage = cpu
            agent.memory_mb = mem_mb

    def destroy(self, agent_id: str) -> bool:
        with self._lock:
            ok = self._mgr.destroy(agent_id, record_history=False)
            if ok:
                logger.info("agent '%s' destroyed", agent_id)
            return ok

    def destroy_all_completed(self) -> int:
        return self._mgr.destroy_completed()

    def get_army_status(self) -> Dict[str, Any]:
        with self._lock:
            stats = self._mgr.get_manager_stats()
            return {
                "total_agents": stats["total_active"],
                "by_status": stats["by_status"],
                "completed_total": stats["total_completed"],
                "recent_completed": self._mgr.get_history(limit=5),
                "max_concurrent": self._max_concurrent,
            }

    def get_agent(
            self,
            agent_id: str) -> Optional[Dict[str, Any]]:
        agent = self._mgr.get(agent_id)
        return agent.to_dict() if agent else None
