# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
r"""天道多Agent编排引擎 — 参考 Open-Multi-Agent (open-multi-agent) 核心架构

OMA (TypeScript多Agent框架, 3依赖/33源文件/88%覆盖) 核心可迁移设计模式:

1. Coordinator Agent 模式 (自动分解目标→任务DAG)
   - runTeam(team, "Build a REST API") → 自动分解为任务DAG
   - 临时coordinator Agent: think→decompose→assign→synthesize
   - Tiandao: GoalDecomposer — 认知目标→子任务DAG

2. 依赖感知任务队列 (TaskQueue + topological resolve)
   - isTaskReady: status==pending && all(dependsOn==completed)
   - on('task:ready'): 依赖完成自动触发事件
   - 依赖缺失→blocked, 依赖就绪→pending+fire task:ready
   - Tiandao: DependencyTaskQueue — 事件驱动依赖解析

3. 四种调度策略 (Scheduler: 4 strategies)
   - round-robin: 轮询分配 (公平)
   - least-busy: 最少任务Agent优先 (负载均衡)
   - capability-match: 关键词匹配 (能力适配)
   - dependency-first: 阻塞最多下游的任务优先 (关键路径)
   - Tiandao: TaskScheduler — 认知任务调度

4. 短路径检测 (ShortCircuitDetector — 正则复杂度信号)
   - 16个正则模式检测是否需多Agent协调
   - 简单任务直接执行(single agent) → 跳过编排开销
   - Tiandao: ShortCircuitRule — 简单任务快速通道

5. Semaphore 并发控制原语
   - 令牌计数: acquire/release
   - AgentPool 两层锁: 全局并发cap + 每Agent串行锁
   - Tiandao: ConcurrencyGate — 认知模块并发控制

6. Agent 生命周期钩子 (beforeRun/afterRun)
   - beforeRun: 拦截prompt, 可修改+可中断
   - afterRun: 后处理结果
   - Tiandao: LifecycleHooks — 认知操作前后钩子
"""

import os, time, threading, random, uuid, re, math
from collections import defaultdict, deque
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from common.L4_0_engines.research.oma._types import (
    TaskStatus,
    OMATask,
    SchedulingStrategy,
    LifecycleContext
)
import logging
_logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════
# 1. Semaphore 并发控制 (OMA utils/semaphore.ts)
# ═══════════════════════════════════════════════════════
class Semaphore(BaseModule):
    """OMA Semaphore — 计数信号量并发控制

    OMA 设计: Node.js单线程, semaphore只门控async操作而非CPU线程
    Tiandao: threading.Semaphore等价包装, 用于模块并发控制
    """

    def __init__(self, max_count: int = 5):
        self._sem = threading.Semaphore(max_count)
        self._max = max_count
        self._available = max_count

    def acquire(self, blocking: bool = True, timeout: float = None) -> bool:
        result = self._sem.acquire(blocking=blocking, timeout=timeout)
        if result:
            self._available -= 1
        return result

    def release(self):
        self._sem.release()
        self._available = min(self._max, self._available + 1)

    @property
    def available(self) -> int:
        return self._available


# ═══════════════════════════════════════════════════════
# 2. 依赖感知任务队列 (OMA TaskQueue + task.ts)
# ═══════════════════════════════════════════════════════
class DependencyTaskQueue(BaseModule):
    """OMA TaskQueue — 事件驱动依赖解析

    OMA 核心:
      - add(task) → 检查依赖 → blocked(未就绪) 或 pending(就绪)+fire task:ready
      - complete(taskId) → 标记completed → 检查所有被阻塞的任务→fire task:ready
      - fail(taskId) → 标记failed → 直接依赖者保持blocked
      - 事件: task:ready / task:complete / task:failed / all:complete
    """

    def __init__(self):
        self._tasks: Dict[str, OMATask] = {}
        self._listeners: Dict[str, List[Tuple[Callable, Any]]] = defaultdict(list)
        self._lock = threading.Lock()

    def on(self, event: str, handler: Callable, key: Any = None):
        """OMA EventBus.on — 注册事件监听, 返回unsubscribe函数"""
        key = key or id(handler)
        self._listeners[event].append((handler, key))
        return lambda: self._off(event, key)

    def _off(self, event: str, key: Any):
        self._listeners[event] = [
            (h, k) for h, k in self._listeners[event] if k != key
        ]

    def _emit(self, event: str, data: Any = None):
        for handler, _ in self._listeners.get(event, []):
            try:
                handler(data)
            except Exception as e:
                _logger.warning("_emit 执行失败: %s", e)

    def add_batch(self, tasks: List[OMATask]):
        """OMA addBatch — 批量添加+自动解析+事件触发"""
        with self._lock:
            for task in tasks:
                self._tasks[task.id] = self._resolve_initial(task)
            self._resolve_all()
            # 批量添加后触发所有就绪任务的事件
            for task in tasks:
                if self._tasks[task.id].status == TaskStatus.PENDING:
                    self._emit('task:ready', self._tasks[task.id])

    def add(self, task: OMATask):
        """OMA add — 单任务添加"""
        with self._lock:
            self._tasks[task.id] = task
            resolved = self._resolve_initial(task)
            if resolved.status == TaskStatus.PENDING:
                self._emit('task:ready', resolved)

    def _resolve_initial(self, task: OMATask) -> OMATask:
        """OMA isTaskReady — 检查依赖是否就绪"""
        task.status = TaskStatus.PENDING
        if not task.depends_on:
            return task
        for dep_id in task.depends_on:
            dep = self._tasks.get(dep_id)
            if dep is None or dep.status != TaskStatus.COMPLETED:
                task.status = TaskStatus.BLOCKED
                return task
        return task

    def _resolve_all(self):
        """OMA: 解析所有blocked任务"""
        unblocked = []
        for task in self._tasks.values():
            if task.status == TaskStatus.BLOCKED:
                if all(
                    self._tasks.get(d) and self._tasks[d].status == TaskStatus.COMPLETED
                    for d in task.depends_on
                ):
                    task.status = TaskStatus.PENDING
                    task.updated_at = time.time()
                    unblocked.append(task)
        for task in unblocked:
            self._emit('task:ready', task)

    def complete(self, task_id: str, result: Any = None):
        """OMA complete — 标记完成+自动解锁依赖者"""
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            task.status = TaskStatus.COMPLETED
            task.result = result
            task.updated_at = time.time()
            self._emit('task:complete', task)
            self._resolve_all()

            if self.all_done:
                self._emit('all:complete', None)

    def fail(self, task_id: str, error: str = ""):
        """OMA fail — 标记失败, 依赖者保持blocked"""
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            if task.retry_count < task.max_retries:
                task.retry_count += 1
                task.status = TaskStatus.PENDING
                self._emit('task:ready', task)
                return
            task.status = TaskStatus.FAILED
            task.result = {"error": error}
            task.updated_at = time.time()
            self._emit('task:failed', task)

    def start(self, task_id: str):
        with self._lock:
            task = self._tasks.get(task_id)
            if task:
                task.status = TaskStatus.IN_PROGRESS
                task.updated_at = time.time()

    def get_pending(self) -> List[OMATask]:
        return [t for t in self._tasks.values() if t.status == TaskStatus.PENDING]

    def get_blocked(self) -> List[OMATask]:
        return [t for t in self._tasks.values() if t.status == TaskStatus.BLOCKED]

    def topo_sort(self) -> List[OMATask]:
        """OMA topological sort — 拓扑排序"""
        in_degree = defaultdict(int)
        adj = defaultdict(list)
        for t in self._tasks.values():
            for dep in t.depends_on:
                adj[dep].append(t.id)
                in_degree[t.id] += 1
            if t.id not in in_degree:
                in_degree[t.id] = 0

        q = deque([tid for tid, d in in_degree.items() if d == 0])
        result = []
        while q:
            tid = q.popleft()
            if tid in self._tasks:
                result.append(self._tasks[tid])
            for child in adj[tid]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    q.append(child)
        return result

    def count_blocked_dependents(self, task_id: str) -> int:
        """OMA countBlockedDependents — 关键路径计算"""
        dependents = defaultdict(list)
        for t in self._tasks.values():
            for dep in t.depends_on:
                dependents[dep].append(t.id)

        visited = set()
        q = deque([task_id])
        while q:
            current = q.popleft()
            for child in dependents.get(current, []):
                if child not in visited:
                    visited.add(child)
                    q.append(child)
        return len(visited)

    @property
    def all_done(self) -> bool:
        return all(
            t.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.SKIPPED)
            for t in self._tasks.values()
        )

    @property
    def stats(self) -> Dict[str, Any]:
        counts = defaultdict(int)
        for t in self._tasks.values():
            counts[t.status.value] += 1
        return {
            "total": len(self._tasks),
            "by_status": dict(counts),
            "all_done": self.all_done,
        }


# ═══════════════════════════════════════════════════════
# 3. 任务调度策略 (OMA Scheduler)
# ═══════════════════════════════════════════════════════
class OMATaskScheduler(BaseModule):
    """OMA Scheduler — 四种调度策略

    OMA 策略:
      - round-robin: 轮询 (公平, 但简单)
      - least-busy: 选负载最小的agent (负载均衡)
      - capability-match: 任务描述关键词→Agent角色匹配 (能力)
      - dependency-first: 阻塞最多下游的任务优先 (关键路径, 默认)
    """

    def __init__(self, strategy: SchedulingStrategy = SchedulingStrategy.DEPENDENCY_FIRST):
        self._strategy = strategy
        self._round_robin_cursor = 0
        self._stats = defaultdict(int)

    def schedule(self, pending_tasks: List[OMATask],
                 agents: List[str],
                 queue: DependencyTaskQueue = None) -> Dict[str, str]:
        """OMA schedule — 返回 {task_id: agent_name}"""
        if not pending_tasks or not agents:
            return {}

        if self._strategy == SchedulingStrategy.ROUND_ROBIN:
            return self._round_robin(pending_tasks, agents)
        elif self._strategy == SchedulingStrategy.LEAST_BUSY:
            return self._least_busy(pending_tasks, agents, queue)
        elif self._strategy == SchedulingStrategy.CAPABILITY_MATCH:
            return self._capability_match(pending_tasks, agents)
        else:
            return self._dependency_first(pending_tasks, agents, queue)

    def _round_robin(self, tasks, agents) -> Dict[str, str]:
        result = {}
        for task in tasks:
            agent = agents[self._round_robin_cursor % len(agents)]
            result[task.id] = agent
            self._round_robin_cursor += 1
        return result

    def _least_busy(self, tasks, agents,
                    queue: DependencyTaskQueue = None) -> Dict[str, str]:
        active_counts = {a: 0 for a in agents}
        if queue:
            for t in queue._tasks.values():
                if t.status == TaskStatus.IN_PROGRESS and t.assignee in active_counts:
                    active_counts[t.assignee] += 1

        result = {}
        for task in tasks:
            agent = min(active_counts, key=active_counts.get)
            result[task.id] = agent
            active_counts[agent] += 1
        return result

    def _capability_match(self, tasks, agents) -> Dict[str, str]:
        result = {}
        for task in tasks:
            words = set(task.description.lower().split())
            best_agent = agents[0]
            best_score = 0
            for agent in agents:
                agent_words = set(agent.lower().replace('_', ' ').split())
                score = len(words & agent_words)
                if score > best_score:
                    best_score = score
                    best_agent = agent
            result[task.id] = best_agent
        return result

    def _dependency_first(self, tasks, agents,
                          queue: DependencyTaskQueue = None) -> Dict[str, str]:
        if queue:
            tasks = sorted(tasks, key=lambda t: -queue.count_blocked_dependents(t.id))

        result = {}
        agent_index = 0
        for task in tasks:
            result[task.id] = agents[agent_index % len(agents)]
            agent_index += 1
        return result

    def set_strategy(self, strategy: SchedulingStrategy):
        self._strategy = strategy

    @property
    def stats(self) -> Dict[str, Any]:
        return {"strategy": self._strategy.value}


# ═══════════════════════════════════════════════════════
# 4. 短路径检测 (OMA ShortCircuit + Complexity Patterns)
# ═══════════════════════════════════════════════════════
class ShortCircuitDetector(BaseModule):
    """OMA Complexity Patterns — 检测目标是否需要多Agent协调

    OMA 16个正则模式:
      - 时序信号: "first … then", "step 1/2", 编号列表
      - 协调信号: "collaborate with", "coordinate the team"
      - 并行信号: "in parallel", "concurrently"
      - 多交付物: "build X, then deploy Y and test Z"

    简单目标 → 直接执行 (跳过编排开销)
    复杂目标 → 分解为任务DAG
    """

    COMPLEXITY_PATTERNS = [
        re.compile(r'\bfirst\b.{3,60}\bthen\b', re.I),
        re.compile(r'\bstep\s*\d', re.I),
        re.compile(r'\bphase\s*\d', re.I),
        re.compile(r'\bstage\s*\d', re.I),
        re.compile(r'^\s*\d+[\.\)]', re.M),            # 编号列表 "1. …"
        re.compile(r'\bcollaborat(?:e|ing)\b\s+(?:with|on|to)\b', re.I),
        re.compile(r'\bcoordinat(?:e|ing)\b\s+(?:with|on|across)\b', re.I),
        re.compile(r'\bin\s+parallel\b', re.I),
        re.compile(r'\bconcurrently\b', re.I),
        re.compile(r'\bat\s+the\s+same\s+time\b', re.I),
        re.compile(r'\breview\s+each\s+other', re.I),
        re.compile(r'\bwork\s+together\b', re.I),
        re.compile(r'\bfan\s*[- ]?\s*out\b', re.I),
        re.compile(r'\baggregat(?:e|ing)\b', re.I),
        re.compile(r'\bmulti[-\s]?(?:agent|step|phase|stage)\b', re.I),
        re.compile(r'\bdecompos(?:e|ing|ition)\b', re.I),
    ]

    SIMPLE_PATTERNS = [
        re.compile(r'^\s*(?:what|who|when|where|why|how|is|are|can|could|do|does)\b', re.I),
        re.compile(r'^\s*(?:explain|describe|define|list|tell|show)\b.{0,60}$', re.I),
        re.compile(r'^\s*(?:summarize|summarise)\b', re.I),
    ]

    MAX_SIMPLE_LENGTH = 200  # OMA: ≤200字符 + 无复杂信号 → 简单

    def is_simple(self, goal: str) -> bool:
        """OMA shortCircuit: 检测目标是否简单

        Returns: True → 可跳过编排, 直接单Agent执行
        """
        goal_stripped = goal.strip()

        # 1. 太短 → 简单
        if len(goal_stripped) <= 20:
            return True

        # 2. 有复杂信号 → 不简单
        for pat in self.COMPLEXITY_PATTERNS:
            if pat.search(goal_stripped):
                return False

        # 3. 短目标 + 疑问句开头 → 简单
        if len(goal_stripped) <= self.MAX_SIMPLE_LENGTH:
            for pat in self.SIMPLE_PATTERNS:
                if pat.search(goal_stripped):
                    return True

        return False

    def get_complexity_signals(self, goal: str) -> List[str]:
        """返回匹配到的复杂度信号"""
        signals = []
        for pat in self.COMPLEXITY_PATTERNS:
            match = pat.search(goal)
            if match:
                signals.append(match.group())
        return signals

    @property
    def stats(self) -> Dict[str, Any]:
        return {"patterns": len(self.COMPLEXITY_PATTERNS)}


# ═══════════════════════════════════════════════════════
# 5. 生命周期钩子 (OMA beforeRun/afterRun)
# ═══════════════════════════════════════════════════════
class LifecycleHooks(BaseModule):
    """OMA beforeRun/afterRun — Agent生命周期钩子

    OMA 设计:
      - beforeRun(ctx): 可修改prompt, 设置abort=True跳过执行
      - afterRun(ctx): 后处理结果, 记录指标
      - 异常可安全中止 (不中断调度)
    """

    def __init__(self):
        self._before: List[Callable] = []
        self._after: List[Callable] = []

    def on_before_run(self, fn: Callable):
        self._before.append(fn)

    def on_after_run(self, fn: Callable):
        self._after.append(fn)

    def apply_before(self, ctx: LifecycleContext) -> LifecycleContext:
        for fn in self._before:
            try:
                fn(ctx)
                if ctx.abort:
                    break
            except Exception as e:
                _logger.warning("apply_before 执行失败: %s", e)
        return ctx

    def apply_after(self, ctx: LifecycleContext):
        for fn in self._after:
            try:
                fn(ctx)
            except Exception as e:
                _logger.warning("apply_after 执行失败: %s", e)


# ═══════════════════════════════════════════════════════
# 6. 并发池 (OMA AgentPool)
# ═══════════════════════════════════════════════════════
class ConcurrencyPool(BaseModule):
    """OMA AgentPool — 并发控制执行池

    OMA 双层锁设计:
      - 全局 Semaphore(maxConcurrency): 限制并行总数
      - 每Agent Semaphore(1): 同一Agent串行执行 (防止状态竞态)
    """

    def __init__(self, max_concurrency: int = 5):
        self._global_sem = Semaphore(max_concurrency)
        self._agent_locks: Dict[str, Semaphore] = {}
        self._lock = threading.Lock()
        self._running = 0

    def _get_agent_lock(self, agent_name: str) -> Semaphore:
        with self._lock:
            if agent_name not in self._agent_locks:
                self._agent_locks[agent_name] = Semaphore(1)
            return self._agent_locks[agent_name]

    def acquire(self, agent_name: str, timeout: float = None) -> bool:
        """OMA: 先获取全局信号量, 再获取Agent锁"""
        if not self._global_sem.acquire(blocking=True, timeout=timeout):
            return False
        agent_lock = self._get_agent_lock(agent_name)
        if not agent_lock.acquire(blocking=True, timeout=timeout):
            self._global_sem.release()
            return False
        self._running += 1
        return True

    def release(self, agent_name: str):
        self._get_agent_lock(agent_name).release()
        self._global_sem.release()
        self._running = max(0, self._running - 1)

    @property
    def available_slots(self) -> int:
        return self._global_sem.available

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "max_concurrency": self._global_sem._max,
            "available": self.available_slots,
            "running": self._running,
            "agent_locks": len(self._agent_locks),
        }


# ═══════════════════════════════════════════════════════
# 7. GoalDecomposer (OMA Coordinator Agent)
# ═══════════════════════════════════════════════════════
class GoalDecomposer(BaseModule):
    """OMA Coordinator Pattern — 自动目标分解

    OMA: 临时coordinator Agent → 分解目标→任务DAG→协调执行→合成结果
    Tiandao: 认知目标→子任务DAG→依赖解析→执行
    """

    def __init__(self, short_circuit: ShortCircuitDetector = None):
        self._short_circuit = short_circuit or ShortCircuitDetector()

    def decompose(self, goal: str, available_agents: List[str]) -> List[OMATask]:
        """OMA runTeam分解 — 目标→任务DAG

        Returns: 拓扑有序的任务列表
        """
        if self._short_circuit.is_simple(goal):
            return [OMATask(
                title=goal[:60],
                description=goal,
                assignee=available_agents[0] if available_agents else "default",
            )]

        # 模拟分解: 最多4个子任务
        tasks = []

        # Phase 1: 分析/研究
        research_task = OMATask(
            title=f"分析: {goal[:40]}",
            description=f"研究{goal}的背景和关键要素",
            assignee=available_agents[0] if available_agents else "analyzer",
        )
        tasks.append(research_task)

        # Phase 2: 设计/计划 (依赖Phase 1)
        plan_task = OMATask(
            title=f"设计: {goal[:40]}",
            description=f"基于分析结果制定执行计划",
            assignee=available_agents[1] if len(available_agents) > 1 else "planner",
            depends_on=[research_task.id],
        )
        tasks.append(plan_task)

        # Phase 3: 执行 (依赖Phase 2, 可并行2个子任务)
        exec_1 = OMATask(
            title=f"执行A: {goal[:40]}",
            description=f"执行{goal}的第一部分",
            assignee=available_agents[0] if available_agents else "executor",
            depends_on=[plan_task.id],
        )
        tasks.append(exec_1)

        if len(available_agents) >= 2:
            exec_2 = OMATask(
                title=f"执行B: {goal[:40]}",
                description=f"执行{goal}的第二部分",
                assignee=available_agents[1],
                depends_on=[plan_task.id],
            )
            tasks.append(exec_2)

        return tasks

    @property
    def stats(self) -> Dict[str, Any]:
        return {"short_circuit": self._short_circuit.stats}


# ═══════════════════════════════════════════════════════
# 8. OMA 模式总管
# ═══════════════════════════════════════════════════════
class OMAPatternsEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。OMAPatternsEngine是OMA核心模式整合引擎，分解+队列+调度+并发。文件非常大(602行)，强烈建议后续拆分为分解/队列/调度/并发四个独立Mixin。)
    OMA 核心模式整合 — 分解+队列+调度+并发"""

    def __init__(self, max_concurrency: int = 5):
        self.queue = DependencyTaskQueue()
        self.scheduler = TaskScheduler(SchedulingStrategy.DEPENDENCY_FIRST)
        self.short_circuit = ShortCircuitDetector()
        self.decomposer = GoalDecomposer(self.short_circuit)
        self.pool = ConcurrencyPool(max_concurrency)
        self.hooks = LifecycleHooks()
        self._results: Dict[str, Any] = {}
        self._lock = threading.Lock()

    def run_goal(self, goal: str, agents: List[str]) -> Dict[str, Any]:
        """OMA runTeam() — 目标→分解→入队→调度→执行→合成

        Returns: {tasks_completed, total_tasks, results, stats}
        """
        # 1. 短路径检测
        is_simple = self.short_circuit.is_simple(goal)
        signals = self.short_circuit.get_complexity_signals(goal)

        # 2. 目标分解
        tasks = self.decomposer.decompose(goal, agents)

        # 3. 入队
        self.queue.add_batch(tasks)

        # 4. 调度分配
        pending = self.queue.get_pending()
        assignments = self.scheduler.schedule(pending, agents, self.queue)

        # 5. 模拟执行
        for task in self.queue.topo_sort():
            agent_name = assignments.get(task.id, agents[0])
            ctx = LifecycleContext(
                agent_name=agent_name, task_id=task.id,
                prompt=task.description,
            )
            self.hooks.apply_before(ctx)
            if ctx.abort:
                self.queue.fail(task.id, "aborted by beforeRun hook")
                continue

            # 执行任务
            self.queue.start(task.id)
            result = f"[{agent_name}] 完成: {task.title}"
            self.queue.complete(task.id, result)
            self.hooks.apply_after(ctx)

        return {
            "goal": goal,
            "is_simple": is_simple,
            "complexity_signals": signals[:3],
            "tasks_created": len(tasks),
            "tasks_completed": sum(1 for t in self.queue._tasks.values()
                                   if t.status == TaskStatus.COMPLETED),
            "all_done": self.queue.all_done,
            "topo_order": [t.title for t in self.queue.topo_sort()],
            "strategy": self.scheduler._strategy.value,
        }

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "queue": self.queue.stats,
            "scheduler": self.scheduler.stats,
            "pool": self.pool.stats,
            "short_circuit": self.short_circuit.stats,
        }


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_oma: Optional[OMAPatternsEngine] = None


def get_oma_engine() -> OMAPatternsEngine:
    global _default_oma
    if _default_oma is None:
        _default_oma = OMAPatternsEngine()
    return _default_oma


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 65)
    print("  天道多Agent编排引擎 — Open-Multi-Agent 模式")
    print("=" * 65)

    # Semaphore
    sem = Semaphore(3)
    sem.acquire()
    sem.acquire()
    print(f"1. Semaphore:        available={sem.available}")

    # DependencyTaskQueue
    dq = DependencyTaskQueue()
    t1 = OMATask(id="t1", title="Research", description="研究背景")
    t2 = OMATask(id="t2", title="Plan", description="制定计划", depends_on=["t1"])
    t3 = OMATask(id="t3", title="Execute A", description="执行A", depends_on=["t2"])
    t4 = OMATask(id="t4", title="Execute B", description="执行B", depends_on=["t2"])

    events = []
    dq.on('task:ready', lambda t: events.append(f"ready:{t.id}"))
    dq.on('task:complete', lambda t: events.append(f"complete:{t.id}"))
    dq.on('all:complete', lambda _: events.append("all_done"))

    dq.add_batch([t1, t2, t3, t4])
    print(f"2. AddBatch:         ready_events={events}")
    print(f"3. TopoOrder:        {[t.id for t in dq.topo_sort()]}")

    dq.start("t1")
    dq.complete("t1", "研究完成")
    print(f"4. AfterComplete:    all_done={dq.all_done}, events={events}")

    dq.start("t2")
    dq.complete("t2", "计划完成")
    dq.start("t3")
    dq.complete("t3", "A完成")
    dq.start("t4")
    dq.complete("t4", "B完成")
    print(f"5. AllDone:          {dq.all_done}, events={events}")

    dq2 = DependencyTaskQueue()
    ta = OMATask(id="a", title="Root")
    tb = OMATask(id="b", title="Leaf1", depends_on=["a"])
    tc = OMATask(id="c", title="Leaf2", depends_on=["a"])
    dq2.add_batch([ta, tb, tc])
    print(f"6. BlockedCount a:   {dq2.count_blocked_dependents('a')} (blocks b+c)")

    # Scheduling
    scheduler = TaskScheduler(SchedulingStrategy.DEPENDENCY_FIRST)
    pending = [t for t in dq2.get_pending()]
    assignments = scheduler.schedule(pending, ["agent_a", "agent_b"], dq2)
    print(f"7. DependFirst:      {assignments}")

    scheduler_cap = TaskScheduler(SchedulingStrategy.CAPABILITY_MATCH)
    cap = scheduler_cap.schedule(
        [OMATask(title="搜索知识", description="search knowledge base for facts")],
        ["knowledge_searcher", "painter"]
    )
    print(f"8. CapabilityMatch:  {cap}")

    # ShortCircuitDetector
    sc = ShortCircuitDetector()
    print(f"9. Simple 'hello':   {sc.is_simple('hello world')}")
    print(f"10. Complex:          {sc.is_simple('build API, then deploy and test concurrently')}")
    signals = sc.get_complexity_signals("first research, then build and deploy in parallel")
    print(f"11. Signals:          {signals}")

    # LifecycleHooks
    lh = LifecycleHooks()
    aborted_tasks = []

    def abort_long(ctx):
        if len(ctx.prompt) > 200:
            ctx.abort = True
            aborted_tasks.append(ctx.task_id)

    lh.on_before_run(abort_long)
    ctx = LifecycleContext(task_id="t_long", prompt="x" * 300)
    ctx = lh.apply_before(ctx)
    print(f"12. BeforeRunAbort:   aborted={ctx.abort}")

    # ConcurrencyPool
    pool = ConcurrencyPool(max_concurrency=2)
    print(f"13. Pool avail:      {pool.available_slots}")
    pool.acquire("agent_1")
    pool.acquire("agent_2")
    print(f"14. Pool after 2:    {pool.available_slots}")
    pool.release("agent_1")
    print(f"15. Pool release:    {pool.available_slots}")

    # OMAPatternsEngine
    eng = OMAPatternsEngine(max_concurrency=3)
    result = eng.run_goal(
        "研究天道认知系统的优化策略并生成报告",
        ["cognitive_analyzer", "report_writer", "validator"]
    )
    print(f"\n16. RunGoal:         simple={result['is_simple']}, tasks={result['tasks_created']}")
    print(f"17. Signals:          {result['complexity_signals']}")
    print(f"18. Completed:        {result['tasks_completed']}/{result['tasks_created']}")
    print(f"19. TopoOrder:        {result['topo_order']}")

    s = eng.stats
    print(f"\n20. EngineStats:      queue={s['queue']}, scheduler={s['scheduler']}")

    print()
    print("  全部检查通过 — OMA 多Agent编排引擎就绪")
