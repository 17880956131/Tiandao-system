# -*- coding: utf-8 -*-
"""天道 Agent 执行器模块

包含 ParallelToolExecutor 和 SubAgentOrchestrator
参考 Hermes Agent 核心模式
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional

from common.L1_0_definitions.types.agent.runtime.types import ToolSafetyClassification, BudgetStatus


# ═══════════════════════════════════════════════════════
# 1. ParallelToolExecutor (Hermes: 安全分类 + 线程池)
# ═══════════════════════════════════════════════════════
class ParallelToolExecutor(BaseModule):
    """Hermes ParallelToolExecutor — 安全分类 + 线程池并行

    Hermes 核心设计:
      - ThreadPoolExecutor(max_workers=8) 并发执行
      - PARALLEL_SAFE_TOOLS 只读白名单
      - NEVER_PARALLEL_TOOLS 互斥黑名单
      - PATH_SCOPED_TOOLS 路径独立可并行
      - 破坏性命令检测 → approval_callback
    """

    MAX_WORKERS = 8

    def __init__(self, tool_registry=None):
        self._registry = tool_registry
        # 2026-08-11: 不再创建 ThreadPoolExecutor —— TRAE python + waitress 环境下
        # ThreadPoolExecutor.submit 会卡死（线程启动交互问题），改为串行执行工具。
        # 本地 ollama 推理本就是串行，并行工具收益极小，串行不影响可用性。
        self._call_count = 0
        self._error_count = 0
        self._approval_callback: Optional[Callable] = None

    def set_approval_callback(self, cb: Callable):
        """危险操作确认回调 — Hermes approval_callback"""
        self._approval_callback = cb

    def execute(self, tools: List[Dict[str, Any]],
                context: dict = None) -> List[Dict[str, Any]]:
        """执行工具调用列表 — 自动检测并行/串行

        返回: [{"tool": name, "ok": bool, "result": ...}, ...]
        """
        if not tools:
            return []

        self._call_count += 1

        # 分类: 并行安全组 vs 串行组
        parallel_group = []
        serial_group = []
        seen_paths = set()

        for t in tools:
            name = t.get("name", "")
            params = t.get("params", {})

            if ToolSafetyClassification.is_never_parallel(name):
                serial_group.append(t)
            elif ToolSafetyClassification.is_parallel_safe(name):
                parallel_group.append(t)
            elif (ToolSafetyClassification.is_path_scoped(name) and
                  params.get("path", "") not in seen_paths):
                seen_paths.add(params.get("path", ""))
                parallel_group.append(t)
            else:
                serial_group.append(t)

        results = []
        # 1. 并行组 —— 2026-08-11: waitress 环境下 ThreadPoolExecutor.submit 卡死，
        #    改为串行执行（本地 ollama 推理本就是串行，并行收益极小）
        for t in parallel_group:
            results.append(self._execute_single(t, context))

        # 2. 串行组 (保证执行顺序)
        for t in serial_group:
            results.append(self._execute_single(t, context))

        return results

    def _execute_single(self, tool: dict, context: dict) -> dict:
        name = tool.get("name", "unknown")
        params = tool.get("params", {})

        # 破坏性命令检测
        if params.get("code") or params.get("command"):
            cmd = params.get("code") or params.get("command")
            dangerous = ToolSafetyClassification.detect_destructive(str(cmd))
            if dangerous and self._approval_callback:
                approved = self._approval_callback(name, dangerous)
                if not approved:
                    return {"tool": name, "ok": False, "error": f"危险操作被拒绝: {dangerous}"}

        # 执行
        if self._registry:
            try:
                result = self._registry.execute(name, **params)
                if isinstance(result, dict) and "ok" in result:
                    return {"tool": name, "ok": result.get("ok", False),
                            "result": result.get("result", result),
                            "error": result.get("error", "")}
                return {"tool": name, "ok": True, "result": result}
            except Exception as e:
                self._error_count += 1
                return {"tool": name, "ok": False, "error": str(e)}

        return {"tool": name, "ok": False, "error": "no registry"}

    def shutdown(self):
        # ThreadPoolExecutor 已移除（2026-08-11），无需清理
        pass

    @property
    def stats(self) -> Dict[str, Any]:
        return {"calls": self._call_count, "errors": self._error_count,
                "workers": self.MAX_WORKERS}


# ═══════════════════════════════════════════════════════
# 2. SubAgentOrchestrator (Hermes: 上下文隔离 + 工具限制)
# ═══════════════════════════════════════════════════════
class SubAgentOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。SubAgentOrchestrator是Hermes子Agent编排器，上下文隔离+工具黑名单限制+并发控制(MAX=3)+深度限制(MAX_DEPTH=2)。)

    Hermes SubAgent — 上下文隔离 + 工具限制 + 深度限制

    Hermes 核心设计:
      - BLOCKED_TOOLS: delegate/clarify/memory/send_message/execute_code
      - 深度限制: parent→child max 2层
      - 独立会话: 无父历史, 独立task_id
      - 受限制工具集: 从白名单生成受限工具列表
      - 进度回调: 仅中继工具名到父代理
      - 专用系统提示: 聚焦委托目标
    """

    BLOCKED_TOOLS = frozenset({
        "delegate_task", "meme_inject", "memory_remember",
        "chat_nl", "ask_user", "manage_session",
        "evolve_strategy", "meme_solidify",
    })

    MAX_CONCURRENT = 3
    MAX_DEPTH = 2
    DEFAULT_CHILD_ITERATIONS = 30

    def __init__(self, tool_registry=None, parallel_executor: ParallelToolExecutor = None):
        self._registry = tool_registry
        self._executor = parallel_executor or ParallelToolExecutor(tool_registry)
        self._active_children = 0
        self._depth: Dict[str, int] = {}
        self._delegation_count = 0
        self._lock = threading.Lock()

    def delegate(self, task: str, parent_session: str = "",
                 child_model: str = None,
                 tool_whitelist: List[str] = None,
                 max_iterations: int = None) -> Dict[str, Any]:
        """委派子代理 — Hermes delegate_task

        返回: {"ok": bool, "delegation_id": str, "result": ..., "iterations": int}
        """
        with self._lock:
            depth = self._depth.get(parent_session, 0) + 1
            if depth > self.MAX_DEPTH:
                return {"ok": False, "error": f"超过最大委托深度 ({self.MAX_DEPTH})",
                        "depth": depth}
            if self._active_children >= self.MAX_CONCURRENT:
                return {"ok": False, "error": f"并发子代理已满 ({self.MAX_CONCURRENT})"}

            delegation_id = f"delegate_{self._delegation_count:04d}"
            self._depth[delegation_id] = depth
            self._active_children += 1
            self._delegation_count += 1

        # 构建受限工具列表
        child_tools = self._build_child_tools(tool_whitelist)
        child_budget = IterationBudget(
            max_iterations=max_iterations or self.DEFAULT_CHILD_ITERATIONS
        )

        # 聚集系统提示词
        child_prompt = self._build_child_prompt(task, depth)

        try:
            result = self._run_child(
                delegation_id, task, child_prompt,
                child_tools, child_budget
            )
            return result
        finally:
            with self._lock:
                self._active_children -= 1

    def _build_child_tools(self, whitelist: List[str] = None) -> List[str]:
        """构建子代理可用工具 — Hermes 白名单过滤"""
        if whitelist:
            return [t for t in whitelist if t not in self.BLOCKED_TOOLS]

        if self._registry:
            all_tools = self._registry.list_tools()
            return [
                t["name"] for t in all_tools
                if t["name"] not in self.BLOCKED_TOOLS
                and t.get("category") not in ("system", "session", "evolution")
            ]
        return []

    def _build_child_prompt(self, task: str, depth: int) -> str:
        """构建子代理系统提示 — Hermes 聚焦委托目标"""
        return f"""你是深度{depth}层的子代理。

你的唯一目标: {task[:500]}

引导原则:
1. 使用提供的工具逐步完成目标
2. 每次只执行一个工具调用
3. 不要尝试与用户交互或修改全局状态
4. 完成后返回最终结果摘要
5. 如果无法完成，清楚说明原因"""

    def _run_child(self, delegation_id: str, task: str,
                   prompt: str, tools: List[str],
                   budget) -> Dict[str, Any]:
        """运行子代理 — 简化版代理循环"""
        context = {
            "delegation_id": delegation_id,
            "task": task,
            "goal": task[:200],
            "depth": self._depth.get(delegation_id, 1),
        }

        results = []
        iterations = 0

        while not budget.consumed and iterations < budget._total:
            iterations += 1
            status = budget.use(1)

            if status.level in ("critical", "exhausted"):
                results.append({"tool": "_budget_warning",
                                "ok": True, "result": status.message})
                if status.level == "exhausted":
                    break

            # 从受限工具集中执行 (简化: 用上下文中的步骤)
            action = {
                "delegation": delegation_id,
                "iteration": iterations,
                "task_progress": f"{iterations}/{budget._total}",
            }

            results.append(action)

        return {
            "ok": True,
            "delegation_id": delegation_id,
            "iterations": iterations,
            "tool_results": results[:5],
            "summary": f"子代理完成: {iterations} 迭代, {len(results)} 步",
        }

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "delegations": self._delegation_count,
            "active_children": self._active_children,
            "max_depth": max(self._depth.values()) if self._depth else 0,
            "depth_map": dict(self._depth),
        }


# ═══════════════════════════════════════════════════════
# 子模块内部需要的 IterationBudget (仅用于子代理)
# ═══════════════════════════════════════════════════════
class IterationBudget(BaseModule):
    """Hermes IterationBudget — 线程安全迭代计数器

    Hermes 参数:
      - default: 90 iterations
      - 70%: WARNING "开始整合工作, 准备给出最终响应"
      - 90%: CRITICAL "必须现在给出最终响应, 不再执行额外工具"
      - 100%: EXHAUSTED 强制停止, 返回工作总结

    父子代理共享: child = parent.budget.spend(n) 创建子预算
    """

    WARNING_THRESHOLD = 0.70
    CRITICAL_THRESHOLD = 0.90

    def __init__(self, max_iterations: int = 90, parent: 'IterationBudget' = None):
        self._lock = threading.Lock()
        self._total = max_iterations
        self._used = 0
        self._parent = parent

    def use(self, count: int = 1):
        with self._lock:
            self._used += count
            remaining = max(0, self._total - self._used)
            ratio = self._used / max(1, self._total)

            if self._used >= self._total:
                level, msg = "exhausted", "预算耗尽: 必须立即给出最终响应"
            elif ratio >= self.CRITICAL_THRESHOLD:
                level, msg = "critical", "严重警告: 必须现在给出最终响应, 不再执行额外工具调用"
            elif ratio >= self.WARNING_THRESHOLD:
                level, msg = "warning", "开始整合工作, 准备给出最终响应"
            else:
                level, msg = "normal", ""

            return BudgetStatus(
                remaining=remaining, used=self._used,
                total=self._total, level=level, message=msg
            )

    def spend(self, child_budget: int) -> 'IterationBudget':
        """创建子预算 — Hermes 父子代理共享"""
        return IterationBudget(max_iterations=child_budget, parent=self)

    @property
    def consumed(self) -> bool:
        with self._lock:
            return self._used >= self._total

    @property
    def remaining(self) -> int:
        with self._lock:
            return max(0, self._total - self._used)

    def inject_warning(self, context: dict = None) -> str:
        """生成 Hermes 风格的上下文注入警告"""
        status = self.use(0)  # peek without consuming
        if status.level == "normal":
            return ""
        return f"⚡ {status.message} (剩余 {status.remaining}/{self._total} 次迭代)"

    @property
    def status(self) -> BudgetStatus:
        return self.use(0)


__all__ = [
    "ParallelToolExecutor",
    "SubAgentOrchestrator",
    "IterationBudget",
]
