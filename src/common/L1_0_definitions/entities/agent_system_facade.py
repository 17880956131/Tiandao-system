# -*- coding: utf-8 -*-
"""实体 A：智能体系统（魄）薄 facade —— 控制流承载层

P758 阶段③ 接口隔离（薄 facade，纯转发不搬行为）。
边界规则：拥有感知/决策/行动/记忆/编排的**控制流**与生命周期所有权；
**不拥有**张量、权重、训练循环、脑区定义（P758 §4a）。

落点映射（盘点核验）：
- register_action/execute_action → cognitive/action_registry.py:57 ActionRegistry
- plan → pipelines/execution/task_template_planner.py:38 TaskTemplatePlanner
- start/tick → systems/whole_brain_system/L5_1_system/autonomous_loop.py:63 AutonomousLoop
- recall/store → cognitive/memory_recall.py:62 MemoryRecall
- orchestrate/dispatch_sub → agents/runtime/executor.py:130 SubAgentOrchestrator

P145：本 facade 无 optimizer/backward/训练循环；组合根注入或懒取单例，不改既有类行为。
轻 import：目标类在方法内懒 import，模块顶层零重依赖。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

_logger = logging.getLogger(__name__)


class AgentSystemFacade:
    """智能体系统（魄）对外最小接口。

    用法（组合根注入，推荐）：
        facade = AgentSystemFacade(action_registry=my_registry, loop=my_loop)
    或（懒取既有单例，兼容现状）：
        facade = AgentSystemFacade()
        facade.register_action("probe", handler_fn)
    """

    def __init__(
        self,
        action_registry: Any = None,
        planner: Any = None,
        loop: Any = None,
        recall: Any = None,
        orchestrator: Any = None,
    ) -> None:
        # 显式注入优先（C4/C5 显式注入方向）；None 时方法内懒取既有单例
        self._registry = action_registry
        self._planner = planner
        self._loop = loop
        self._recall = recall
        self._orchestrator = orchestrator

    # ── 行动注册/执行（cognitive ActionRegistry）──

    def _resolve_registry(self) -> Any:
        if self._registry is not None:
            return self._registry
        from common.L4_0_engines.cognitive.action_registry import ActionRegistry
        self._registry = ActionRegistry.get_instance()
        return self._registry

    def register_action(self, name: str, handler: Optional[Any] = None,
                        **meta: Any) -> bool:
        """注册动作（转发 ActionRegistry；薄封装不改注册逻辑）。"""
        reg = self._resolve_registry()
        register = getattr(reg, "register_tool", None) or getattr(reg, "register", None)
        if register is None:
            raise AttributeError("ActionRegistry 无 register_tool/register 方法")
        return bool(register(name, handler, **meta))

    def execute_action(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """执行动作（转发 ActionRegistry.execute_action）。"""
        reg = self._resolve_registry()
        result = reg.execute_action(args or {})
        return dict(result) if isinstance(result, dict) else {"ok": False, "raw": result}

    # ── 任务规划（TaskTemplatePlanner）──

    def plan(self, task: str, **kw: Any) -> Dict[str, Any]:
        """任务规划（转发 TaskTemplatePlanner）。"""
        if self._planner is None:
            from common.L4_0_engines.pipelines.execution.task_template_planner import (
                TaskTemplatePlanner,
            )
            self._planner = TaskTemplatePlanner()
        result = self._planner.plan(task, **kw) if hasattr(self._planner, "plan") else \
            self._planner.create_plan(task, **kw)
        return dict(result) if isinstance(result, dict) else {"plan": result}

    # ── 自主循环（AutonomousLoop）──

    def _resolve_loop(self) -> Any:
        if self._loop is not None:
            return self._loop
        from common.systems.whole_brain_system.L5_1_system.autonomous_loop import (
            AutonomousLoop,
        )
        self._loop = AutonomousLoop.get_instance()
        return self._loop

    def start(self, **kw: Any) -> Any:
        """启动自主循环（转发 AutonomousLoop.start）。"""
        return self._resolve_loop().start(**kw)

    def tick(self, **kw: Any) -> Any:
        """单步驱动循环（转发 AutonomousLoop.tick / step）。"""
        loop = self._resolve_loop()
        tick = getattr(loop, "tick", None) or getattr(loop, "step", None)
        if tick is None:
            raise AttributeError("AutonomousLoop 无 tick/step 方法")
        return tick(**kw)

    # ── 记忆召回/存储（MemoryRecall）──

    def recall(self, query: Any, **kw: Any) -> Any:
        """记忆召回（转发 MemoryRecall.recall/search）。"""
        if self._recall is None:
            from common.L4_0_engines.cognitive.memory_recall import MemoryRecall
            self._recall = MemoryRecall.get_instance()
        rec = getattr(self._recall, "recall", None) or getattr(self._recall, "search", None)
        if rec is None:
            raise AttributeError("MemoryRecall 无 recall/search 方法")
        return rec(query, **kw)

    def store(self, memory: Any, **kw: Any) -> Any:
        """记忆存储（转发 MemoryRecall.store/add）。"""
        if self._recall is None:
            from common.L4_0_engines.cognitive.memory_recall import MemoryRecall
            self._recall = MemoryRecall.get_instance()
        store = getattr(self._recall, "store", None) or getattr(self._recall, "add", None)
        if store is None:
            raise AttributeError("MemoryRecall 无 store/add 方法")
        return store(memory, **kw)

    # ── 子智能体编排（SubAgentOrchestrator）──

    def _resolve_orchestrator(self) -> Any:
        if self._orchestrator is not None:
            return self._orchestrator
        from common.L4_0_engines.agents.runtime.executor import SubAgentOrchestrator
        self._orchestrator = SubAgentOrchestrator()
        return self._orchestrator

    def orchestrate(self, task: str, **kw: Any) -> Dict[str, Any]:
        """编排子任务（转发 SubAgentOrchestrator.delegate）。"""
        orch = self._resolve_orchestrator()
        result = orch.delegate(task, **kw)
        return dict(result) if isinstance(result, dict) else {"ok": False, "raw": result}

    def dispatch_sub(self, task: str, **kw: Any) -> Dict[str, Any]:
        """派发子代理任务（= orchestrate，语义别名）。"""
        return self.orchestrate(task, **kw)
