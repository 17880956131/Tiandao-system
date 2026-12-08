import hashlib
import heapq
import logging
import math
import threading
import time
import warnings
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

from common.L3_0_base import BaseModule
from common.L3_0_base.base.tool.tool_registry import BaseToolRegistry
from common.L3_0_base.base.agent.agent import (
    MemoryTier,
    AgentTaskStatus,
    ReflectionVerdict,
    PriorityTask,
    MemoryEntry,
    ReflectionTrace,
    AgentMessage,
)

from ._types import ToolSignature
from ._utils import (
    logger,
    _get_default_data_dir,
    FORGET_THRESHOLD_WORKING,
    FORGET_THRESHOLD_TASK,
    FORGET_THRESHOLD_LONGTERM,
    IMPORTANCE_BOOST_RECALL,
    IMPORTANCE_BOOST_TASK,
    MAX_WORKING_MEMORY,
    MAX_TASK_MEMORY,
    MAX_LONGTERM_MEMORY,
    TASK_TIMEOUT_SECONDS,
    MAX_RETRIES,
    REFLECTION_CHAIN_DEPTH,
    AGENT_MSG_QUEUE_SIZE,
)


# DEPRECATED: Use common.L3_0_base.base.agent.agent.TieredMemory instead
class TieredMemoryAgentCore:
    def __init__(self, max_working: int = MAX_WORKING_MEMORY,
                 max_task: int = MAX_TASK_MEMORY,
                 max_longterm: int = MAX_LONGTERM_MEMORY,
                 forget_w: float = FORGET_THRESHOLD_WORKING,
                 forget_t: float = FORGET_THRESHOLD_TASK,
                 forget_l: float = FORGET_THRESHOLD_LONGTERM):
        warnings.warn(
            "agent_core.TieredMemory is deprecated, use TieredMemory from "
            "common.L3_0_base.base.agent.agent",
            DeprecationWarning,
            stacklevel=2,
        )
        self._tiers: Dict[MemoryTier, Dict[str, MemoryEntry]] = {
            MemoryTier.WORKING: {},
            MemoryTier.TASK: {},
            MemoryTier.LONGTERM: {},
            MemoryTier.HARDENED: {},
        }
        self._max: Dict[MemoryTier, int] = {
            MemoryTier.WORKING: max_working,
            MemoryTier.TASK: max_task,
            MemoryTier.LONGTERM: max_longterm,
            MemoryTier.HARDENED: 100,
        }
        self._forget: Dict[MemoryTier, float] = {
            MemoryTier.WORKING: forget_w,
            MemoryTier.TASK: forget_t,
            MemoryTier.LONGTERM: forget_l,
            MemoryTier.HARDENED: 0.0,
        }
        self._lock = threading.RLock()

    def store(self, entry: MemoryEntry) -> str:
        with self._lock:
            tier = entry.tier
            self._tiers[tier][entry.hash_id] = entry
            self._decay_old(tier)
            self._evict_if_full(tier)
        return entry.hash_id

    def recall(self, query: str, limit: int = 5) -> List[MemoryEntry]:
        results: List[Tuple[float, MemoryEntry]] = []
        query_words = query.lower().split()
        with self._lock:
            for tier in (MemoryTier.WORKING, MemoryTier.TASK,
                          MemoryTier.LONGTERM, MemoryTier.HARDENED):
                for entry in self._tiers[tier].values():
                    score = self._score(entry, query_words)
                    if score > 0.05:
                        results.append((-score, entry))
        results.sort(key=lambda x: x[0])
        for _, entry in results[:limit]:
            entry.access_count += 1
            entry.last_accessed = time.time()
            entry.importance = min(1.0, entry.importance + IMPORTANCE_BOOST_RECALL)
        return [e for _, e in results[:limit]]

    def _score(self, entry: MemoryEntry, query_words: List[str]) -> float:
        content_lower = entry.content.lower()
        score = 0.0
        for word in query_words:
            if word in content_lower:
                score += 1.0
        score += entry.importance * 0.5
        score += math.log1p(entry.access_count) * 0.1
        age_hours = max(1, (time.time() - entry.timestamp) / 3600)
        tier_weight = {
            MemoryTier.WORKING: 1.5, MemoryTier.TASK: 1.2,
            MemoryTier.LONGTERM: 1.0, MemoryTier.HARDENED: 2.0}
        score *= tier_weight.get(entry.tier, 1.0) / math.log1p(age_hours)
        return score

    def _decay_old(self, for_tier: MemoryTier):
        threshold = self._forget[for_tier]
        if threshold <= 0:
            return
        now = time.time()
        store = self._tiers[for_tier]
        expired = []
        for hid, entry in store.items():
            age_hours = (now - entry.timestamp) / 3600
            decayed = entry.importance * math.exp(-threshold * age_hours)
            if decayed < threshold * 0.5:
                expired.append(hid)
            else:
                entry.importance = decayed
        for hid in expired:
            del store[hid]

    def _evict_if_full(self, tier: MemoryTier):
        store = self._tiers[tier]
        if len(store) <= self._max[tier]:
            return
        overflow = len(store) - self._max[tier]
        sorted_items = sorted(store.items(),
                               key=lambda x: x[1].importance / max(1, math.log1p(
                                   (time.time() - x[1].timestamp) / 3600)))
        for hid, _ in sorted_items[:overflow]:
            del store[hid]

    def upgrade_to_hardened(self, entry_hash: str) -> bool:
        with self._lock:
            for tier in (MemoryTier.WORKING, MemoryTier.TASK, MemoryTier.LONGTERM):
                store = self._tiers[tier]
                if entry_hash in store:
                    entry = store.pop(entry_hash)
                    entry.tier = MemoryTier.HARDENED
                    entry.importance = min(1.0, entry.importance + 0.3)
                    self._tiers[MemoryTier.HARDENED][entry_hash] = entry
                    return True
        return False

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {t.value: len(self._tiers[t]) for t in MemoryTier}


class AgentTaskScheduler:
    def __init__(self):
        self._queue: List[PriorityTask] = []
        self._history: List[PriorityTask] = []
        self._deps: Dict[str, List[str]] = {}
        self._lock = threading.RLock()

    def submit(self, task: PriorityTask) -> str:
        with self._lock:
            heapq.heappush(self._queue, task)
            if task.dependencies:
                self._deps[task.task_id] = task.dependencies
        return task.task_id

    def next_ready(self) -> Optional[PriorityTask]:
        with self._lock:
            if not self._queue:
                return None
            temp: List[PriorityTask] = []
            ready: Optional[PriorityTask] = None
            while self._queue:
                task = heapq.heappop(self._queue)
                if self._dependencies_satisfied(task):
                    ready = task
                    break
                temp.append(task)
            for t in temp:
                heapq.heappush(self._queue, t)
            if ready is not None:
                self._history.append(ready)
            return ready

    def _dependencies_satisfied(self, task: PriorityTask) -> bool:
        if not task.dependencies:
            return True
        completed = {h.task_id for h in self._history if h.status == AgentTaskStatus.SUCCESS}
        return all(dep in completed for dep in task.dependencies)

    def complete(self, task_id: str, result: Any = None, success: bool = True):
        with self._lock:
            for task in self._history:
                if task.task_id == task_id:
                    task.status = AgentTaskStatus.SUCCESS if success else AgentTaskStatus.FAILED
                    task.result = result
                    return
            placeholder = PriorityTask(
                priority=0.0, task_id=task_id, action="completed")
            placeholder.status = AgentTaskStatus.SUCCESS if success else AgentTaskStatus.FAILED
            placeholder.result = result
            self._history.append(placeholder)

    def retry(self, task: PriorityTask) -> Optional[PriorityTask]:
        if task.retries >= task.max_retries:
            task.status = AgentTaskStatus.FAILED
            self._history.append(task)
            return None
        task.retries += 1
        task.status = AgentTaskStatus.RETRYING
        task.priority += 0.1
        heapq.heappush(self._queue, task)
        return task

    def cancel(self, task_id: str) -> bool:
        with self._lock:
            self._queue = [t for t in self._queue if t.task_id != task_id]
            heapq.heapify(self._queue)
        return True

    def pendings(self) -> int:
        with self._lock:
            return len(self._queue)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            completed = sum(1 for h in self._history if h.status == AgentTaskStatus.SUCCESS)
            failed = sum(1 for h in self._history if h.status == AgentTaskStatus.FAILED)
            retried = sum(h.retries for h in self._history)
            return {
                "pending": len(self._queue),
                "completed": completed,
                "failed": failed,
                "retried_total": retried,
            }


class L3AgentToolRegistry(BaseToolRegistry):
    """带速率限制的工具注册中心 - 继承 BaseToolRegistry 以统一类型层级（规则 C）。

    本类用 Callable + ToolSignature + 速率限制设计，与基类 BaseTool 子类化哲学不同。
    基类通用方法在本类中被重写以兼容 Callable 存储。
    """
    def __init__(self, name: str = "AgentToolRegistry", config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        # 重置为 agent 的 Callable 存储（覆盖基类的 BaseTool 字典）
        self._tools: Dict[str, Callable] = {}
        self._signatures: Dict[str, ToolSignature] = {}
        self._call_counts: Dict[str, List[float]] = {}
        self._lock = threading.RLock()

    def register(self, fn: Callable, signature: ToolSignature) -> str:
        with self._lock:
            self._tools[signature.name] = fn
            self._signatures[signature.name] = signature
            self._call_counts[signature.name] = []
        return signature.name

    def invoke(self, name: str, args: Optional[Dict[str, Any]] = None) -> Any:
        with self._lock:
            if name not in self._tools:
                raise KeyError(f"Tool '{name}' not registered")
            sig = self._signatures[name]
            self._check_rate_limit(name, sig)
            self._call_counts[name].append(time.time())
        try:
            result = self._tools[name](**(args or {}))
        except Exception as e:
            raise RuntimeError(f"Tool '{name}' failed: {e}") from e
        return result

    def _check_rate_limit(self, name: str, sig: ToolSignature):
        now = time.time()
        self._call_counts[name] = [t for t in self._call_counts[name]
                                    if t > now - 60]
        if len(self._call_counts[name]) >= sig.call_limit_per_minute:
            raise RuntimeError(f"Tool '{name}' rate limit exceeded")

    def describe(self, name: str) -> Optional[ToolSignature]:
        return self._signatures.get(name)

    def list_tools(self) -> List[str]:
        return sorted(self._tools.keys())

    def get_stats(self) -> Dict[str, Any]:
        return {
            "registered": len(self._tools),
            "tools": self.list_tools(),
        }


# [修复 2026-08-17 代码内部死引用专项] AgentToolRegistry 原未定义导致 NameError，指向实际类 L3AgentToolRegistry
AgentToolRegistry = L3AgentToolRegistry
# 兼容别名：保持向后兼容，旧代码 ToolRegistry 即 AgentToolRegistry
ToolRegistry = AgentToolRegistry


class ChainReflector:
    def __init__(self, max_depth: int = REFLECTION_CHAIN_DEPTH):
        self.max_depth = max_depth
        self._traces: List[ReflectionTrace] = []
        self._lock = threading.RLock()

    def reflect(self, action: str, expected: str, actual_result: Any,
                depth: int = 0) -> Tuple[ReflectionVerdict, str]:
        if depth >= self.max_depth:
            return ReflectionVerdict.ABORT, "max_reflection_depth_reached"

        actual_str = str(actual_result)[:500]
        verdict, correction = self._evaluate(action, expected, actual_str)

        trace = ReflectionTrace(
            step=depth, action=action, expected=expected,
            actual=actual_str, verdict=verdict, correction=correction)
        with self._lock:
            self._traces.append(trace)

        if verdict == ReflectionVerdict.ADJUST and depth < self.max_depth - 1:
            return self.reflect(
                f"adjusted_{action}",
                f"{expected} (正确路径: {correction})",
                f"retry after {correction}",
                depth + 1)
        return verdict, correction

    def _evaluate(self, action: str, expected: str,
                   actual: str) -> Tuple[ReflectionVerdict, str]:
        e_lower = expected.lower()
        a_lower = actual.lower()
        e_words = set(e_lower.split())
        a_words = set(a_lower.split())

        if not a_words:
            return ReflectionVerdict.RETRY, "empty_result"

        overlap = len(e_words & a_words) / max(1, len(e_words))
        error_keywords = ["error", "失败", "fail", "exception", "timeout"]
        has_error = any(kw in a_lower for kw in error_keywords)

        if has_error:
            return ReflectionVerdict.RETRY, "error_detected"

        if overlap > 0.7:
            return ReflectionVerdict.PROCEED, "within_expectation"

        if overlap > 0.3:
            return ReflectionVerdict.ADJUST, f"partial_match_{overlap:.2f}"

        return ReflectionVerdict.ABORT, "severe_mismatch"

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "total_reflections": len(self._traces),
                "verdicts": {
                    v.value: sum(1 for t in self._traces if t.verdict == v)
                    for v in ReflectionVerdict
                },
            }


class AgentBus:
    def __init__(self):
        self._inboxes: Dict[str, deque] = {}
        self._lock = threading.RLock()

    def register(self, agent_id: str):
        with self._lock:
            if agent_id not in self._inboxes:
                self._inboxes[agent_id] = deque(maxlen=AGENT_MSG_QUEUE_SIZE)

    def send(self, msg: AgentMessage) -> bool:
        with self._lock:
            if msg.receiver not in self._inboxes:
                self._inboxes[msg.receiver] = deque(maxlen=AGENT_MSG_QUEUE_SIZE)
            self._inboxes[msg.receiver].append(msg)
            return True

    def receive(self, agent_id: str, max_msgs: int = 10) -> List[AgentMessage]:
        with self._lock:
            if agent_id not in self._inboxes:
                return []
            inbox = self._inboxes[agent_id]
            msgs: List[AgentMessage] = []
            for _ in range(min(max_msgs, len(inbox))):
                msgs.append(inbox.popleft())
            return msgs

    def broadcast(self, sender: str, msg_type: str,
                   content: Dict[str, Any], exclude: Optional[List[str]] = None):
        with self._lock:
            exclude_set = set(exclude or [])
            for aid in self._inboxes:
                if aid not in exclude_set:
                    msg = AgentMessage(
                        msg_id=hashlib.sha256(
                            f"{sender}{aid}{time.time()}".encode()).hexdigest()[:12],
                        sender=sender, receiver=aid,
                        msg_type=msg_type, content=content)
                    self._inboxes[aid].append(msg)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "agents_registered": len(self._inboxes),
                "agents": sorted(self._inboxes.keys()),
            }


class HermesAgent(BaseModule):
    def __init__(self, name: str, personality: Optional[Dict[str, Any]] = None,
                 bus: Optional[AgentBus] = None):
        super().__init__(name='HermesAgent')
        self.name = name
        self.personality = personality or {}
        self.memory = TieredMemoryAgentCore()
        self.scheduler = TaskScheduler()
        self.tools = ToolRegistry()
        self.reflector = ChainReflector()
        self.bus = bus
        if self.bus:
            self.bus.register(name)
        self._tick_count: int = 0
        self._created_at: float = time.time()
        self._mental_state: Dict[str, float] = {
            "energy": 1.0, "curiosity": 0.5, "trust": 0.5,
            "attention": 0.8, "fatigue": 0.0}
        self._lock = threading.RLock()

    def perceive(self, content: str, source: str = "user",
                 importance: float = 0.5,
                 tier: MemoryTier = MemoryTier.WORKING) -> str:
        entry = MemoryEntry(
            content=content, tier=tier, importance=importance,
            source=source, timestamp=time.time())
        hid = self.memory.store(entry)
        self._mental_state["energy"] = max(0.1, self._mental_state["energy"] - 0.005)
        self._tick_count += 1
        return hid

    def recall(self, query: str, limit: int = 5) -> List[MemoryEntry]:
        return self.memory.recall(query, limit)

    def submit_task(self, action: str, args: Dict[str, Any] = None,
                     priority: float = 0.5,
                     dependencies: List[str] = None) -> str:
        task = PriorityTask(
            priority=priority,
            task_id=hashlib.sha256(
                f"{action}{time.time()}{self.name}".encode()).hexdigest()[:16],
            action=action, args=args or {},
            dependencies=dependencies or [])
        return self.scheduler.submit(task)

    def execute_one_task(self) -> Dict[str, Any]:
        task = self.scheduler.next_ready()
        if task is None:
            return {"status": "idle"}
        task.status = AgentTaskStatus.RUNNING
        try:
            result = self.tools.invoke(task.action, task.args)
            task.result = result
            task.status = AgentTaskStatus.SUCCESS
            self.scheduler.complete(task.task_id, result, True)
            self._mental_state["energy"] = max(0.1, self._mental_state["energy"] - 0.02)
            return {"status": "success", "task_id": task.task_id, "result": result}
        except Exception as e:
            task.status = AgentTaskStatus.FAILED
            retried = self.scheduler.retry(task)
            if retried is None:
                self.scheduler.complete(task.task_id, None, False)
            return {"status": "failed", "task_id": task.task_id, "error": str(e)}

    def reflect_on_action(self, action: str, expected: str,
                           actual_result: Any) -> Tuple[ReflectionVerdict, str]:
        verdict, correction = self.reflector.reflect(action, expected, actual_result)
        self._mental_state["curiosity"] = min(1.0,
            self._mental_state["curiosity"] + 0.02 if verdict == ReflectionVerdict.PROCEED else 0.05)
        return verdict, correction

    def send_message(self, receiver: str, msg_type: str,
                      content: Dict[str, Any], priority: float = 0.5):
        if not self.bus:
            return
        msg = AgentMessage(
            msg_id=hashlib.sha256(
                f"{self.name}{receiver}{time.time()}".encode()).hexdigest()[:12],
            sender=self.name, receiver=receiver,
            msg_type=msg_type, content=content, priority=priority)
        self.bus.send(msg)

    def receive_messages(self, max_msgs: int = 10) -> List[AgentMessage]:
        if not self.bus:
            return []
        return self.bus.receive(self.name, max_msgs)

    def broadcast_insight(self, insight: Dict[str, Any],
                           exclude: Optional[List[str]] = None):
        if self.bus:
            self.bus.broadcast(self.name, "insight", insight, exclude)

    def tick(self) -> Dict[str, Any]:
        self._tick_count += 1
        self._mental_state["energy"] = max(0.1, self._mental_state["energy"] - 0.001)
        self._mental_state["fatigue"] = min(1.0, self._mental_state["fatigue"] + 0.0005)
        return {"tick": self._tick_count, "mental": dict(self._mental_state)}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "personality": self.personality,
            "tick_count": self._tick_count,
            "created_at": self._created_at,
            "mental_state": dict(self._mental_state),
            "memory_stats": self.memory.get_stats(),
            "task_stats": self.scheduler.get_stats(),
            "tool_stats": self.tools.get_stats(),
            "reflection_stats": self.reflector.get_stats(),
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "age_ticks": self._tick_count,
            "energy": round(self._mental_state["energy"], 2),
            "curiosity": round(self._mental_state["curiosity"], 2),
            "trust": round(self._mental_state["trust"], 2),
            "fatigue": round(self._mental_state["fatigue"], 2),
            "memory": self.memory.get_stats(),
            "tasks": self.scheduler.get_stats(),
            "tools": len(self.tools.list_tools()),
        }


def demo_hermes_agent():
    print("""
╔══════════════════════════════════════════════════════╗
║   ⚡ Hermes Agent · 5维智能体 Demo                   ║
║                                                      ║
║   ① 分层记忆 (4级: WORKING/TASK/LONGTERM/HARDENED)     ║
║   ② 任务队列 (优先级堆+依赖+超时+重试)                ║
║   ③ 工具注册 (标准签名+速率限制+异常转义)              ║
║   ④ 链式反思 (深度3+三角评估+自动修正)                ║
║   ⑤ 智能体通信 (消息总线+广播+点对点)                 ║
╚══════════════════════════════════════════════════════╝
""")

    bus = AgentBus()
    alice = HermesAgent("Alice", {"role": "研究员"}, bus=bus)
    bob = HermesAgent("Bob", {"role": "工程师"}, bus=bus)

    def section(t):
        return print(f"\n─ {t} ─")

    section("① 分层记忆: 四级存储+重要性衰减")
    alice.perceive("Python 3.12支持PEP 701改进的f-string语法", importance=0.8,
                   tier=MemoryTier.WORKING)
    alice.perceive("PyTorch 2.5引入torch.compile默认优化", importance=0.7,
                   tier=MemoryTier.TASK)
    alice.perceive("Transformer架构诞生于2017年Attention论文", importance=0.9,
                   tier=MemoryTier.LONGTERM)
    results = alice.recall("Python")
    print(f"  检索 'Python': {len(results)} 条结果")
    print(f"  分层统计: {alice.memory.get_stats()}")

    section("② 任务队列: 优先级+依赖")
    alice.tools.register(
        lambda x, y: x + y,
        ToolSignature("add", "两数相加", {"x": "float", "y": "float"}, {"result": "float"}))
    alice.tools.register(
        lambda text: text.upper(),
        ToolSignature("uppercase", "转大写", {"text": "str"}, {"result": "str"}))

    task1 = alice.submit_task("add", {"x": 3, "y": 4}, priority=0.9)
    task2 = alice.submit_task("uppercase", {"text": "hello"}, priority=0.5)
    print(f"  提交2个任务: {task1}, {task2}")
    print(f"  队列中: {alice.scheduler.pendings()} 个")

    for _ in range(2):
        result = alice.execute_one_task()
        print(f"  执行: {result['status']}")

    section("③ 链式反思: 深度3+三角评估")
    v1, correction = alice.reflect_on_action("uppercase", "HELLO", "HELLO")
    print(f"  正确结果 → {v1.value}: {correction}")

    v2, correction = alice.reflect_on_action("uppercase", "HELLO", "error: timeout")
    print(f"  错误结果 → {v2.value}: {correction}")

    v3, correction = alice.reflect_on_action("uppercase", "HELLO", "HEL")
    print(f"  部分正确 → {v3.value}: {correction}")

    section("④ 多Agent通信: 总线广播")
    bob.perceive("修复了CPU调度的死锁问题", importance=0.6)
    alice.send_message("Bob", "question", {"q": "Python能用来写内核模块吗？"})
    bob.send_message("Alice", "answer", {"a": "不能直接用，需要C扩展层"})

    alice_msgs = alice.receive_messages()
    bob_msgs = bob.receive_messages()
    print(f"  Alice收到 {len(alice_msgs)} 条消息")
    print(f"  Bob收到 {len(bob_msgs)} 条消息")

    alice.broadcast_insight({"finding": "递归自改进需要分离架构"})
    time.sleep(0.1)
    bob_msgs2 = bob.receive_messages()
    alice.receive_messages()
    print(f"  广播后 Bob收到 {len(bob_msgs2)} 条")

    section("⑤ 快照")
    for agent in (alice, bob):
        s = agent.summary()
        print(f"  {s['name']:8s} ticks={s['age_ticks']:3d} "
              f"memory={s['memory']} tasks={s['tasks']}")

    print("\n✅ 5维Hermes Agent验证完成")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    demo_hermes_agent()
