# -*- coding: utf-8 -*-
"""多智能体协作框架 - MultiAgentCoordinator

纯类型定义已下沉到 L1: common.L1_0_definitions.types.cognitive.multi_agent_types
"""


from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
import time


from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.cognitive.multi_agent_types import (
    AgentTask,
    CoordinationResult,
)


@dataclass
class Agent:
    id: str
    name: str
    type: str
    capabilities: set = field(default_factory=set)
    status: str = "idle"
    performance_metrics: Dict[str, Any] = field(default_factory=lambda: {
        'tasks_completed': 0,
        'tasks_failed': 0,
        'avg_response_time': 0.0,
    })

    def __post_init__(self):
        if isinstance(self.capabilities, list):
            self.capabilities = set(self.capabilities)


class MultiAgentCoordinator(BaseModule):
    """多智能体协作协调器"""

    def __init__(self):
        self.agents: Dict[str, Agent] = {}
        self.tasks: Dict[str, AgentTask] = {}
        self.results: List[CoordinationResult] = []
        # [P1002] 真实能力处理器：{agent_type: handler(agent, task_input) -> Any}
        # 未注册处理器的智能体走原桩（诚实标注 stub=True），注册后即为真实执行。
        self.capability_handlers: Dict[str, Any] = {}
        self._initialize_default_agents()
        print(f"[MultiAgentCoordinator] 初始化完成, {len(self.agents)} 个智能体已注册")

    def register_capability_handler(self, agent_type: str, handler) -> None:
        """为某类智能体注册真实执行处理器（配置/运行时注入）。"""
        self.capability_handlers[agent_type] = handler

    def _initialize_default_agents(self):
        self.register_agent(Agent(
            id="analyzer_agent",
            name="分析智能体",
            type="analyzer",
            capabilities={"analysis",
                          "pattern_recognition", "data_processing"},
        ))
        self.register_agent(Agent(
            id="executor_agent",
            name="执行智能体",
            type="executor",
            capabilities={"execution", "tool_usage", "action_performance"},
        ))
        self.register_agent(Agent(
            id="planner_agent",
            name="规划智能体",
            type="planner",
            capabilities={"planning", "scheduling", "resource_allocation"},
        ))
        self.register_agent(Agent(
            id="monitor_agent",
            name="监控智能体",
            type="monitor",
            capabilities={"monitoring", "alerting", "health_check"},
        ))

    def register_agent(self, agent: Agent):
        self.agents[agent.id] = agent

    def unregister_agent(self, agent_id: str) -> bool:
        if agent_id in self.agents:
            del self.agents[agent_id]
            return True
        return False

    def create_task(self, name: str, description: str, priority: int = 1) -> str:
        task_id = f"task_{int(time.time() * 1000)}_{len(self.tasks)}"
        task = AgentTask(
            id=task_id,
            name=name,
            description=description,
            priority=priority,
        )
        self.tasks[task_id] = task
        return task_id

    def assign_task(self, task_id: str, agent_id: str) -> bool:
        if task_id not in self.tasks or agent_id not in self.agents:
            return False
        self.tasks[task_id].assigned_agent = agent_id
        self.tasks[task_id].status = "assigned"
        self.agents[agent_id].status = "busy"
        return True

    def coordinate(self, task_input: Dict[str, Any]) -> CoordinationResult:
        best_agent = self._select_best_agent(task_input)
        if not best_agent:
            return CoordinationResult(
                success=False,
                agent_id="none",
                task_id="none",
                output=None,
                error="没有可用的智能体",
            )

        start = time.time()
        try:
            output = self._execute_agent_task(best_agent, task_input)
            elapsed = time.time() - start

            best_agent.performance_metrics['tasks_completed'] += 1
            best_agent.performance_metrics['avg_response_time'] = (
                best_agent.performance_metrics['avg_response_time'] *
                0.9 + elapsed * 0.1
            )
            best_agent.status = "idle"

            result = CoordinationResult(
                success=True,
                agent_id=best_agent.id,
                task_id=task_input.get('task_id', 'unknown'),
                output=output,
                execution_time=elapsed,
            )
        except Exception as e:
            best_agent.performance_metrics['tasks_failed'] += 1
            result = CoordinationResult(
                success=False,
                agent_id=best_agent.id,
                task_id=task_input.get('task_id', 'unknown'),
                output=None,
                error=str(e),
            )

        self.results.append(result)
        return result

    def _select_best_agent(self, task_input: Dict[str, Any]) -> Optional[Agent]:
        required_cap = task_input.get('required_capability', '')
        available = [a for a in self.agents.values() if a.status == "idle"]
        if not available:
            return None
        if required_cap:
            matching = [a for a in available if required_cap in a.capabilities]
            if matching:
                return matching[0]
        return available[0]

    def _execute_agent_task(self, agent: Agent, task_input: Dict[str, Any]) -> Any:
        # [P1002] 真实能力优先：先按 agent.id（互操作名片定向）→ 再按 type → 否则桩
        handler = (self.capability_handlers.get(agent.id)
                   or self.capability_handlers.get(agent.type))
        if handler is not None:
            try:
                return handler(agent, task_input)
            except Exception as e:  # noqa: BLE001 — 单智能体失败不拖垮协调
                return {
                    'agent_id': agent.id,
                    'agent_type': agent.type,
                    'success': False,
                    'error': str(e)[:200],
                }
        action = task_input.get('action', 'analyze')
        data = task_input.get('data', {})
        return {
            'agent_id': agent.id,
            'action': action,
            'result': f"Agent {agent.name} 完成 {action}",
            'data_processed': len(str(data)),
            'stub': True,
        }

    def register_interop_agent(self, card) -> None:
        """[P1003] 注册互操作智能体（MCP/A2A 名片）→ 统一纳入协调器派单。

        - 名片 transport=mcp：派单走 MCPHub._call_external（外部 server 工具）
        - 名片 transport=a2a：派单走 HTTP POST（远程 A2A 智能体）
        处理器按 agent.id 定向，支持同一 transport 下多个外部智能体。
        """
        agent = Agent(
            id=card.id,
            name=card.name,
            type=card.transport,
            capabilities=set(card.capabilities or []),
        )
        self.register_agent(agent)

        def _interop_handler(_agent, task_input, _card=card):
            from common.L4_1_models.cognitive.multi.agent.interop import (
                get_interop_bridge,
            )
            return get_interop_bridge().dispatch(_card, task_input)

        self.register_capability_handler(card.id, _interop_handler)

    def get_system_status(self) -> Dict[str, Any]:
        return {
            'total_agents': len(self.agents),
            'idle_agents': sum(1 for a in self.agents.values() if a.status == "idle"),
            'total_tasks': len(self.tasks),
            'completed_results': sum(1 for r in self.results if r.success),
            'failed_results': sum(1 for r in self.results if not r.success),
        }
