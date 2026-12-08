
from __future__ import annotations

from common.L3_0_base import BaseModule

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


logger = logging.getLogger(__name__)


@dataclass
class TaskPlan:
    plan_id: str = ""
    task: str = ""
    steps: List[Dict[str, Any]] = field(default_factory=list)
    total_steps: int = 0
    estimated_minutes: float = 0.0
    estimated_api_calls: int = 0
    risk_level: str = "low"
    priority: int = 5
    created_at: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "id": self.plan_id[:12],
            "task": self.task[:100],
            "steps": self.total_steps,
            "est_m": round(self.estimated_minutes, 1),
            "api_calls": self.estimated_api_calls,
            "risk": self.risk_level,
        }


@dataclass
class ExecutionTrace:
    trace_id: str = ""
    task_id: str = ""
    plan_id: str = ""
    steps_executed: int = 0
    steps_succeeded: int = 0
    steps_failed: int = 0
    total_tool_calls: int = 0
    vm_ms: float = 0.0
    plan_ms: float = 0.0
    verify_ms: float = 0.0
    total_ms: float = 0.0
    verified: bool = False
    verification_notes: str = ""
    cost_estimate: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: 'Any' = None
    expected_output: 'Any' = None
    input_data: 'Any' = None
    output_data: 'Any' = None
    step_id: 'Any' = None
    timestamp: 'Any' = None

    def to_dict(self) -> Dict:
        return {
            "id": self.trace_id[:12],
            "task": self.task_id[:12],
            "steps": "{}ok/{}total/{}failed".format(
                self.steps_succeeded, self.steps_executed, self.steps_failed,
            ),
            "tools": self.total_tool_calls,
            "ms": round(self.total_ms, 1),
            "verified": self.verified,
            "notes": self.verification_notes[:80],
        }


class ManusTaskExecutor(BaseModule):

    _tiandao_meta = {
        "name": "manus_tiangong_executor",
        "brain_region": "premotor_cortex_exec",
        "brain_function": "前运动皮层执行区 — 任务计划与工具调用",
        "role": "executor",
        "trainable": False,
        "call_method": "execute",
        "description": "任务分解+子任务执行+进度跟踪+验证",
    }

    API_COST_PER_CALL = 0.002
    VM_COST_PER_MINUTE = 0.05
    TOOL_EXEC_COST_FACTOR: Dict[str, float] = {
        "filesystem": 0.1, "terminal": 0.2,
        "code_editor": 0.3, "browser": 0.4,
        "jupyter": 0.3,
    }

    def __init__(self, manus_vm: Any = None,
                   tiangong_system: Any = None,
                   max_plan_steps: int = 20,
                   verification_enabled: bool = True,
                   budget_limit_usd: float = 5.0,
                   task_timeout_minutes: int = 30):
        super().__init__(name="tiangong_manus_executor")
        self._vm = manus_vm
        self._tiangong = tiangong_system
        self.max_plan_steps = max_plan_steps
        self.verification_enabled = verification_enabled
        self.budget_limit_usd = budget_limit_usd
        self.task_timeout_minutes = task_timeout_minutes

        self._traces: List[ExecutionTrace] = []
        self._total_tasks = 0
        self._total_tool_calls = 0
        self._cumulative_cost = 0.0
        self._planner: Any = None  # [Phase 10-补丁 P0-2] 配置化任务模板规划器（懒加载）

        if self._vm is None:
            try:
                from common.L4_0_engines.desktop.manus.cloud.vm.agent import ManusCloudVMAgent
                self._vm = ManusCloudVMAgent()
                self._vm.boot()
            except ImportError as e:
                logger.debug("__init__ 执行失败: %s", e)

    def execute(self, task: str, context: Dict = None,
                force_plan: bool = False) -> Dict[str, Any]:
        """[P494 修复] 对齐 _tiandao_meta.call_method=execute 的激活契约——代理到 plan_and_execute。

        原 ManusTaskExecutor 无 execute 方法但元数据声明 call_method=execute，
        导致 runtime_orchestrator / wiring bootstrap 激活失败"方法不可调用"（写了≠接上）。
        """
        return self.plan_and_execute(task, context or {}, force_plan)

    def plan_and_execute(self, task: str,
                           context: Dict = None,
                           force_plan: bool = False) -> Dict[str, Any]:
        self._total_tasks += 1
        t0 = time.time() * 1000

        plan = self._decompose_task(task, context or {})
        plan_ms = time.time() * 1000 - t0

        if not self._check_budget(plan):
            return {
                "status": "budget_exceeded",
                "budget_limit": self.budget_limit_usd,
                "estimated_cost": plan.estimated_minutes * self.VM_COST_PER_MINUTE + self.API_COST_PER_CALL * plan.estimated_api_calls,
            }

        vm_result = self._vm.execute_task(task, plan_steps=plan.steps)
        vm_ms = vm_result.get("total_ms", 0)

        verified = False
        verify_notes = ""
        verify_ms = 0.0
        if self.verification_enabled:
            v0 = time.time() * 1000
            verified, verify_notes = self._verify_execution(task, vm_result)
            verify_ms = time.time() * 1000 - v0

        total_ms = time.time() * 1000 - t0
        cost = self._estimate_cost(plan, vm_result)

        trace = ExecutionTrace(
            trace_id=hashlib.md5(
                f"trace_{self._total_tasks}_{time.time_ns()}".encode(),
            ).hexdigest()[:16],
            task_id=vm_result.get("task_id", ""),
            plan_id=plan.plan_id,
            steps_executed=len(plan.steps),
            steps_succeeded=sum(
                1 for s in vm_result.get("executed", []) if s.get("success", False)
            ),
            steps_failed=sum(
                1 for s in vm_result.get("executed", []) if not s.get("success", True)
            ),
            total_tool_calls=self._vm._total_calls if self._vm else 0,
            vm_ms=vm_ms, plan_ms=plan_ms, verify_ms=verify_ms,
            total_ms=total_ms,
            verified=verified, verification_notes=verify_notes,
            cost_estimate=cost,
            metadata={"task": task[:200]},
        )
        self._traces.append(trace)
        self._cumulative_cost += cost["total_usd"]
        self._total_tool_calls += trace.total_tool_calls

        return {
            "status": "completed",
            "trace": trace.to_dict(),
            "plan": plan.to_dict(),
            "result": vm_result,
            "verified": verified,
            "cost": cost,
        }

    def _decompose_task(self, task: str, context: Dict) -> TaskPlan:
        # [Phase 10-补丁 P0-2] 配置化任务模板优先（L8：planner 不可用回退原关键词逻辑）
        tpl_plan = self._plan_via_template(task)
        if tpl_plan is not None:
            return tpl_plan
        pid = hashlib.md5(
            f"plan_{self._total_tasks}_{task[:50]}".encode(),
        ).hexdigest()[:12]
        steps: List[Dict] = []
        api_calls = 0

        task_lower = task.lower()

        if any(kw in task_lower for kw in ["research", "调查", "collect", "收集"]):
            steps.append({
                "tool": "browser", "action": "search_and_collect",
                "params": {"query": task[:100]},
            })
            api_calls += 3

        if any(kw in task_lower for kw in ["analyze", "分析", "process", "处理"]):
            steps.append({
                "tool": "terminal", "action": "analyze_data",
                "params": {"source": "collected_data"},
            })
            steps.append({
                "tool": "code_editor", "action": "write_analysis_script",
                "params": {"path": "/home/manus/workspace/analyze.py"},
            })
            steps.append({
                "tool": "terminal", "action": "python /home/manus/workspace/analyze.py",
                "params": {},
            })
            api_calls += 4

        if any(kw in task_lower for kw in ["report", "报告", "write", "写", "generate", "生成"]):
            steps.append({
                "tool": "code_editor", "action": "write_report",
                "params": {"path": "/home/manus/workspace/report.md"},
            })
            steps.append({
                "tool": "filesystem", "action": "save_report",
                "params": {"path": "/home/manus/workspace/output/report.md"},
            })
            api_calls += 2

        if any(kw in task_lower for kw in ["code", "script", "编程", "书写"]):
            steps.append({
                "tool": "code_editor", "action": "write_code",
                "params": {"path": "/home/manus/workspace/main.py"},
            })
            steps.append({
                "tool": "terminal", "action": "test_and_run",
                "params": {},
            })
            api_calls += 3

        if not steps:
            steps.append({
                "tool": "terminal", "action": task[:120],
                "params": {},
            })
            api_calls += 1

        steps = steps[:self.max_plan_steps]
        est_minutes = len(steps) * 1.5 + api_calls * 0.5

        risk = "high" if any(kw in task_lower for kw in ["sudo", "root", "delete", "remove"]) else "low"

        return TaskPlan(
            plan_id=pid, task=task[:200], steps=steps,
            total_steps=len(steps),
            estimated_minutes=est_minutes,
            estimated_api_calls=api_calls,
            risk_level=risk,
            priority=5,
            created_at=time.time(),
        )

    # [Phase 10-补丁 P0-2] 配置化任务模板（逻辑在 task_template_planner.py，本方法仅薄封装）
    def _get_template_planner(self) -> Any:
        if self._planner is None:
            try:
                from common.L4_0_engines.pipelines.execution.task_template_planner import (
                    TaskTemplatePlanner,
                )
                self._planner = TaskTemplatePlanner()
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("天工执行器: 任务模板规划器不可用(回退关键词): %s", e)
                self._planner = False
        return self._planner if self._planner is not False else None

    def _plan_via_template(self, task: str) -> Optional[TaskPlan]:
        planner = self._get_template_planner()
        tpl = planner.plan(task) if planner is not None else None
        if tpl is None:
            return None
        steps = tpl["steps"][:self.max_plan_steps]
        task_lower = task.lower()
        return TaskPlan(
            plan_id=hashlib.md5(
                f"plan_{self._total_tasks}_{task[:50]}".encode(),
            ).hexdigest()[:12],
            task=task[:200], steps=steps, total_steps=len(steps),
            estimated_minutes=len(steps) * 1.5 + tpl["api_calls"] * 0.5,
            estimated_api_calls=tpl["api_calls"],
            risk_level="high" if any(
                kw in task_lower for kw in ["sudo", "root", "delete", "remove"]
            ) else "low",
            priority=5, created_at=time.time(),
        )

    def _check_budget(self, plan: TaskPlan) -> bool:
        est_cost = plan.estimated_minutes * self.VM_COST_PER_MINUTE + self.API_COST_PER_CALL * plan.estimated_api_calls
        return est_cost <= self.budget_limit_usd

    def _estimate_cost(self, plan: TaskPlan, vm_result: Dict) -> Dict[str, float]:
        vm_cost = vm_result.get("total_ms", 0) / 60000.0 * self.VM_COST_PER_MINUTE
        api_cost = plan.estimated_api_calls * self.API_COST_PER_CALL
        total = vm_cost + api_cost

        return {
            "vm_usd": round(vm_cost, 4),
            "api_usd": round(api_cost, 4),
            "total_usd": round(total, 4),
            "budget_remaining": round(self.budget_limit_usd - total, 4),
        }

    def _verify_execution(self, task: str, vm_result: Dict) -> Tuple[bool, str]:
        success = vm_result.get("success", False)
        steps = vm_result.get("executed", [])
        n_steps = len(steps)
        n_failed = sum(1 for s in steps if not s.get("success", True))

        if n_steps == 0:
            return False, "无执行步骤"

        if n_failed > n_steps * 0.3:
            return False, f"{n_failed}/{n_steps} 步骤失败 (超过30%容错)"

        return True, f"所有 {n_steps} 步骤执行完成"

    def get_execution_report(self, n_traces: int = 5) -> Dict[str, Any]:
        recent = self._traces[-n_traces:]
        return {
            "total_tasks": self._total_tasks,
            "total_tool_calls": self._total_tool_calls,
            "cumulative_cost": round(self._cumulative_cost, 4),
            "budget_limit": self.budget_limit_usd,
            "recent_traces": [t.to_dict() for t in recent],
            "success_rate": round(
                sum(1 for t in recent if t.verified) / max(len(recent), 1), 3,
            ),
        }

    def get_statistics(self) -> Dict[str, Any]:
        return self.get_execution_report()


__all__ = [
    "ManusTaskExecutor",
    "TaskPlan",
    "ExecutionTrace",
]

ManusTiangongExecutor = ManusTaskExecutor  # [品牌兼容] 旧名别名指向同一类（新代码请用 ManusTaskExecutor）
