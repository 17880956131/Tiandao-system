# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
"""Shannon Agent Registry — 声明式模块依赖图 + DAG 推导

Shannon (Keygraph) 核心:
  - AgentDefinition: 不可变 Agent 元数据
  - AgentRegistry: Object.freeze 注册表, prerequisites 定义 DAG
  - get_pipeline(): Kahn 拓扑排序 → DAG 分层
  - get_phase_agents(): 按阶段分组 → 并行调度
"""
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List

from common.L1_0_definitions.types.research.shannon.shannon_agent_types import AgentPhase


@dataclass(frozen=True)
class AgentDefinition(BaseModule):
    """Shannon AgentDefinition — 声明式Agent元数据"""
    name: str
    phase: AgentPhase
    prerequisites: List[str] = field(default_factory=list)
    deliverable_filename: str = ""
    retry_config: str = "testing"
    max_turns: int = 100
    timeout_s: float = 600.0
    description: str = ""


class AgentRegistry(BaseModule):
    """Shannon AGENTS 注册表 — 声明式模块依赖 + DAG推导

    Shannon 核心:
      - AGENTS: Object.freeze({...}) 不可变注册表
      - prerequisites 定义 DAG 链
      - AGENT_PHASE_MAP 映射阶段

    Tiandao 适配:
      - registry: {name: AgentDefinition}
      - get_pipeline(): 自动推导执行顺序 → DAG分层
      - get_phase_agents(): 按阶段分组 → 并行调度
    """

    def __init__(self):
        self._agents: Dict[str, AgentDefinition] = {}
        self._lock = threading.Lock()

    def register(self, agent: AgentDefinition):
        with self._lock:
            self._agents[agent.name] = agent

    def register_many(self, agents: List[AgentDefinition]):
        for a in agents:
            self.register(a)

    def get_pipeline(self) -> List[List[str]]:
        """Shannon getPipeline — DAG分层: 每层可并行

        Returns: [[phase1_agents], [phase2_agents], ...]
        """
        in_degree = defaultdict(int)
        adj = defaultdict(list)

        for name, agent in self._agents.items():
            for prereq in agent.prerequisites:
                adj[prereq].append(name)
                in_degree[name] += 1
            if name not in in_degree:
                in_degree[name] = 0

        remaining = set(self._agents.keys())
        pipeline = []

        while remaining:
            current = sorted(
                [name for name in remaining if in_degree[name] == 0]
            )
            if not current:
                phase_map = defaultdict(list)
                for name in remaining:
                    phase_map[self._agents[name].phase.value].append(name)
                for phase_agents in phase_map.values():
                    pipeline.append(sorted(phase_agents))
                break

            pipeline.append(current)
            for name in current:
                remaining.remove(name)
                for child in adj[name]:
                    in_degree[child] = max(0, in_degree[child] - 1)

        return pipeline

    def get_phase_agents(self, phase: AgentPhase) -> List[AgentDefinition]:
        return [a for a in self._agents.values() if a.phase == phase]

    def get_by_phase(self) -> Dict[AgentPhase, List[AgentDefinition]]:
        result = defaultdict(list)
        for agent in self._agents.values():
            result[agent.phase].append(agent)
        return dict(result)

    def __getitem__(self, name: str) -> AgentDefinition:
        return self._agents[name]

    def __contains__(self, name: str) -> bool:
        return name in self._agents

    @property
    def stats(self) -> Dict[str, Any]:
        pipeline = self.get_pipeline()
        return {
            "total_agents": len(self._agents),
            "pipeline_depth": len(pipeline),
            "pipeline": [[a for a in layer] for layer in pipeline],
            "by_phase": {
                p.value: len(agents) for p, agents in self.get_by_phase().items()
            },
        }
