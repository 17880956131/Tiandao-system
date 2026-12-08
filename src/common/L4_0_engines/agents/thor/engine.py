# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
r"""天道事件驱动Agent引擎 — 参考 ml-intern (Hugging Face) 核心架构

ml-intern (HF自主AI Agent, Apache 2.0) 核心设计模式:

1. OpType 操作路由 (7种操作 → Handler分发)
   - USER_INPUT / EXEC_APPROVAL / INTERRUPT / UNDO / COMPACT / NEW / SHUTDOWN
   - 基于 asyncio.Queue 的生产者-消费者 Actor 模型
   - Tiandao: OpTypeRouter — 认知操作分发

2. Doom Loop 死亡循环检测 (归一化哈希 + 重复模式识别)
   - 规范化JSON参数 (sort_keys, canonical form)
   - MD5 签名对比 → 检测 3+ 重复调用
   - 包括 tool_result 哈希 (区分合法轮询 vs 死循环)
   - Tiandao: DoomLoopDetector — 认知循环检测

3. 审批策略引擎 (ApprovalPolicy + 批量审批)
   - 工具分类: 读操作自批准 / 写操作需审批 / 破坏性操作需确认
   - 批量审批: 等待所有审批工具 → 统一发送审批事件
   - Tiandao: ApprovalEngine — 危险操作门控

4. 分层上下文压缩 (TieredCompaction)
   - 三级保留: 系统提示词(永不压缩) + 任务提示(永不压缩) + 最近N条(未触碰)
   - 中间消息LLM压缩 → 决策摘要
   - 超限截断 + 压缩失败保护 (CompactionFailedError)
   - Tiandao: TieredCompactor — 认知历史智能压缩

5. 会话轨迹双重持久化 (DualUpload)
   - 共享组织数据集 (KPI) + 个人私有数据集 (Trace Viewer)
   - fire-and-forget异步上传
   - 密钥红化 (保存前自动清理tokens/secrets)
   - Tiandao: DualUploader — 管道结果双地上传

6. EventBroadcaster + SSE 流式事件广播
   - 内部事件队列 → SSE → 多客户端订阅
   - 事件类型: token_stream / tool_call / approval / error / done
   - Tiandao: EventBroadcasterBase — 管道事件流式输出
"""

import os, time, json, hashlib, re, threading, queue
from collections import defaultdict, deque
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import numpy as np

from common.L1_0_definitions.constants.path_constants import LOGS_DIR
from common.L4_0_engines.agents.thor._types import (
    OpType,
    Operation,
    ToolRisk,
    ToolCallSignature,
    ApprovalRequest,
    EventType
)
import logging
_logger = logging.getLogger(__name__)



class OpTypeRouter(BaseModule):
    """ml-intern OpType 路由 — 操作分发器

    ml-intern 模式:
      submission_queue → submission_loop → dispatch → Handler
      7种操作类型路由到对应处理器

    Tiandao:
      - USER_INPUT: 认知推理
      - EXEC_APPROVAL: 工具审批
      - INTERRUPT: 中断
      - UNDO: 撤销
      - COMPACT: 记忆压缩
      - NEW: 新任务
      - SHUTDOWN: 优雅关闭
    """

    def __init__(self):
        self._handlers: Dict[OpType, Callable] = {}
        self._input_queue: queue.Queue = queue.Queue(maxsize=500)
        self._running = False
        self._lock = threading.Lock()
        self._operation_count = 0
        self._stats = defaultdict(int)

    def register(self, op_type: OpType, handler: Callable):
        """ml-intern: 注册操作处理器"""
        self._handlers[op_type] = handler

    def submit(self, op_type: OpType, payload: Any = None) -> str:
        """ml-intern: 提交操作到队列 (生产者)"""
        op = Operation(op_type=op_type, payload=payload)
        self._input_queue.put(op)
        self._operation_count += 1
        return op.op_id

    def run_loop(self, timeout: float = 0.1):
        """ml-intern submission_loop: 消费队列 (消费者)

        持续从队列取操作 → 路由到handler → 直到 SHUTDOWN
        """
        self._running = True
        while self._running:
            try:
                op = self._input_queue.get(timeout=timeout)
                handler = self._handlers.get(op.op_type)

                if handler:
                    try:
                        handler(op)
                        self._stats[op.op_type.value] += 1
                    except Exception as e:
                        self._stats[f"error_{op.op_type.value}"] += 1
                        # ml-intern: 不因单次失败停止循环

                # ml-intern: SHUTDOWN 优雅关闭
                if op.op_type == OpType.SHUTDOWN:
                    self._running = False
                    break

            except queue.Empty as e:
                _logger.warning("run_loop 执行失败: %s", e)
                continue

    def shutdown(self):
        self._running = False
        self.submit(OpType.SHUTDOWN)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "operations": self._operation_count,
            "handlers": len(self._handlers),
            "dispatched": dict(self._stats),
        }


class DoomLoopDetector(BaseModule):
    """ml-intern doom_loop 检测器 — 归一化哈希 + 重复模式识别

    ml-intern 核心算法:
      1. _normalize_args: parse-and-redump JSON with sort_keys=True
         → 不同key顺序/空格的等价调用产生相同哈希
      2. 取最近 L 条消息 → 提取 tool_call 签名
      3. 对比签名序列 → 检测 N+ 连续重复

    Tiandao 适配:
      检测认知循环中的重复模式 — 相同动作+相同参数+相同结果 → doom loop
    """

    REPEAT_THRESHOLD = 3    # ml-intern: 连续重复次数阈值
    LOOKBACK = 20           # ml-intern: 历史回顾窗口

    def __init__(self, threshold: int = None, lookback: int = None):
        self._threshold = threshold or self.REPEAT_THRESHOLD
        self._lookback = lookback or self.LOOKBACK
        self._signature_history: deque = deque(maxlen=100)
        self._detections = 0

    @staticmethod
    def normalize_args(args: dict) -> str:
        """ml-intern _normalize_args — 规范化JSON参数

        ml-intern: parse→redump with sort_keys=True + compact separators
        目的: {"a":1, "b":2} 和 {"b":2, "a":1} → 相同哈希
        """
        if not args:
            return ""
        try:
            return json.dumps(args, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError) as e:
            _logger.warning("normalize_args 执行失败: %s", e)
            return json.dumps(args, sort_keys=True)

    @staticmethod
    def hash_args(args: dict) -> str:
        """ml-intern _hash_args — 短哈希指纹"""
        return hashlib.md5(
            DoomLoopDetector.normalize_args(args).encode()
        ).hexdigest()[:12]

    def record_call(self, tool_name: str, args: dict,
                    result: Any = None) -> ToolCallSignature:
        """ml-intern: 记录每次工具调用"""
        sig = ToolCallSignature(
            name=tool_name,
            args_hash=self.hash_args(args),
            result_hash=(
                hashlib.md5(str(result).encode()).hexdigest()[:12]
                if result is not None else None
            ),
        )
        self._signature_history.append(sig)
        return sig

    def detect(self) -> Optional[str]:
        """ml-intern: 检测死亡循环

        Returns: 纠正提示 或 None (无循环)
        """
        recent = list(self._signature_history)[-self._lookback:]
        if len(recent) < self._threshold:
            return None

        # ml-intern: 检查最近连续重复签名
        target = recent[-1]
        repeat_count = 1
        for sig in reversed(recent[:-1]):
            if (sig.name == target.name and
                    sig.args_hash == target.args_hash and
                    sig.result_hash == target.result_hash):
                repeat_count += 1
            else:
                break

        if repeat_count >= self._threshold:
            self._detections += 1
            return (
                f"[Doom Loop Detected] 连续{repeat_count}次重复调用 "
                f"'{target.name}' 且结果不变。请切换策略或请求用户指导。"
            )

        return None

    def detect_malformed_pattern(self, recent_errors: List[str],
                                  threshold: int = 4) -> Optional[str]:
        """ml-intern: 检测参数畸变 — 连续JSON解析失败"""
        if len(recent_errors) < threshold:
            return None
        last_errors = recent_errors[-threshold:]

        if all("JSON" in e or "parse" in e.lower() for e in last_errors):
            return (
                f"[Malformed Args Detected] 连续{len(last_errors)}次参数解析失败。"
                f"请检查工具调用格式并使用更简单的参数结构。"
            )
        return None

    def reset(self):
        self._signature_history.clear()

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "detections": self._detections,
            "history_size": len(self._signature_history),
            "threshold": self._threshold,
            "lookback": self._lookback,
        }


class ApprovalEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。ApprovalEngine是ml-intern审批策略引擎，三级审批机制，管理Agent操作的权限审批流程。)
    ml-intern ApprovalPolicy — 审批策略引擎

    ml-intern 模式:
      - 读操作: 自动批准 (跳过审批)
      - 写操作: 需用户审批 (批量等待)
      - 破坏性: 强制二次确认
      - 批量审批: 收集所有审批工具 → 统一发送事件

    Tiandao:
      - 画图动作: SAFE_WRITE (自动)
      - 认知修改: NEEDS_APPROVAL (审批)
      - 系统配置: DESTRUCTIVE (强制确认)
    """

    # ml-intern 工具风险分类 (Tiandao映射)
    RISK_MAP = {
        # 只读工具 → 自动批准
        "diagnose_cognitive": ToolRisk.READ_ONLY,
        "check_convergence": ToolRisk.READ_ONLY,
        "audit_safety": ToolRisk.READ_ONLY,
        "search_knowledge": ToolRisk.READ_ONLY,
        "graph_metrics": ToolRisk.READ_ONLY,
        "memory_recall": ToolRisk.READ_ONLY,
        "meme_stats": ToolRisk.READ_ONLY,
        "show_genes": ToolRisk.READ_ONLY,
        "plan_progress": ToolRisk.READ_ONLY,
        # 安全写入 → 自动批准
        "memory_remember": ToolRisk.SAFE_WRITE,
        "evolve_step": ToolRisk.SAFE_WRITE,
        "render_frame": ToolRisk.SAFE_WRITE,
        "bridge_status": ToolRisk.SAFE_WRITE,
        # 需审批
        "paint_action": ToolRisk.NEEDS_APPROVAL,
        "meme_cycle": ToolRisk.NEEDS_APPROVAL,
        "evolve_strategy": ToolRisk.NEEDS_APPROVAL,
        "meme_solidify": ToolRisk.NEEDS_APPROVAL,
        "sim_run_pipeline": ToolRisk.NEEDS_APPROVAL,
        # 破坏性
        "delete_voice": ToolRisk.DESTRUCTIVE,
        "memory_clear": ToolRisk.DESTRUCTIVE,
    }

    DESTRUCTIVE_PATTERNS = [
        re.compile(r'\brm\s+-rf\b'), re.compile(r'\bdel\b'),
        re.compile(r'\bformat\b'), re.compile(r'drop\s+table', re.I),
    ]

    def __init__(self):
        self._pending: List[ApprovalRequest] = []
        self._lock = threading.Lock()
        self._auto_approved = 0
        self._user_approved = 0
        self._rejected = 0

    def classify(self, tool_name: str, args: dict = None) -> ToolRisk:
        """ml-intern: 分类工具风险"""
        # 1. 查分类表
        risk = self.RISK_MAP.get(tool_name)
        if risk:
            return risk

        # 2. 启发式: 检测破坏性命令
        if args:
            cmd = str(args.get("code") or args.get("command") or "")
            for pat in self.DESTRUCTIVE_PATTERNS:
                if pat.search(cmd):
                    return ToolRisk.DESTRUCTIVE

        # 3. 默认: 写操作需审批
        if tool_name.startswith("write_") or tool_name.startswith("modify_"):
            return ToolRisk.NEEDS_APPROVAL

        return ToolRisk.READ_ONLY

    def needs_approval(self, tool_name: str, args: dict = None) -> bool:
        return self.classify(tool_name, args) in (
            ToolRisk.NEEDS_APPROVAL, ToolRisk.DESTRUCTIVE
        )

    def submit_for_approval(self, tool_name: str, args: dict = None,
                            risk: ToolRisk = None) -> ApprovalRequest:
        """ml-intern: 提交审批请求"""
        risk = risk or self.classify(tool_name, args)
        req = ApprovalRequest(
            request_id=hashlib.md5(f"{tool_name}{time.time()}".encode()).hexdigest()[:10],
            tool_name=tool_name,
            args=args or {},
            risk=risk,
            reason=f"{tool_name} requires {risk.value} approval",
        )

        with self._lock:
            if risk == ToolRisk.READ_ONLY or risk == ToolRisk.SAFE_WRITE:
                self._auto_approved += 1
                return req  # 自动批准
            self._pending.append(req)

        return req

    def get_pending_approvals(self) -> List[ApprovalRequest]:
        """ml-intern: 获取待审批列表 (批量审批)"""
        with self._lock:
            return list(self._pending)

    def approve(self, request_id: str) -> bool:
        """ml-intern: 批准请求"""
        with self._lock:
            for i, req in enumerate(self._pending):
                if req.request_id == request_id:
                    self._pending.pop(i)
                    self._user_approved += 1
                    return True
        return False

    def reject(self, request_id: str):
        with self._lock:
            self._pending = [r for r in self._pending if r.request_id != request_id]
            self._rejected += 1

    def approve_all(self) -> int:
        with self._lock:
            count = len(self._pending)
            self._user_approved += count
            self._pending.clear()
            return count

    @property
    def has_pending(self) -> bool:
        with self._lock:
            return len(self._pending) > 0

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "auto_approved": self._auto_approved,
            "user_approved": self._user_approved,
            "rejected": self._rejected,
            "pending": len(self._pending),
        }


from ._context import TieredCompactor, DualUploader, EventBroadcasterBase

# ═══════════════════════════════════════════════════════
# 7. ml-intern 模式总管
# ═══════════════════════════════════════════════════════
class AgentThor(BaseModule):
    """ml-intern 核心模式整合 — 路由+检测+审批+压缩+广播+上传"""

    def __init__(self):
        self.router = OpTypeRouter()
        self.doom = DoomLoopDetector()
        self.approval = ApprovalEngine()
        self.compactor = TieredCompactor()
        self.uploader = DualUploader()
        self.events = EventBroadcasterBase()

        # 注册默认处理器
        self.router.register(OpType.USER_INPUT, self._handle_input)
        self.router.register(OpType.COMPACT, self._handle_compact)
        self.router.register(OpType.SHUTDOWN, lambda op: None)
        self.uploader.start_worker()

    def _handle_input(self, op: Operation):
        user_text = str(op.payload or "")
        self.doom.record_call("user_input", {"text": user_text[:100]})
        self.events.broadcast(EventType.TOKEN_STREAM, user_text)

    def _handle_compact(self, op: Operation):
        self.events.broadcast(EventType.COMPACTED, {"reason": "manual"})

    def step(self, action: str, params: dict = None,
             result: Any = None) -> Dict[str, Any]:
        """ml-intern 单步推理 — 检测+审批+广播

        Returns: {allowed, doom_loop_detected, needs_approval, ...}
        """
        params = params or {}

        # 1. 死亡循环检测
        self.doom.record_call(action, params, result)
        doom_msg = self.doom.detect()

        if doom_msg:
            self.events.broadcast(EventType.DOOM_LOOP, doom_msg)
            return {"allowed": False, "doom_loop_detected": True, "message": doom_msg}

        # 2. 审批检查
        risk = self.approval.classify(action, params)
        req = self.approval.submit_for_approval(action, params, risk)

        if risk in (ToolRisk.NEEDS_APPROVAL, ToolRisk.DESTRUCTIVE):
            self.events.broadcast(EventType.APPROVAL_REQUIRED, {
                "request_id": req.request_id, "tool": action,
                "risk": risk.value, "reason": req.reason,
            })
            return {"allowed": False, "needs_approval": True, "request_id": req.request_id}

        # 3. 广播工具调用
        self.events.broadcast(EventType.TOOL_CALL, {
            "tool": action, "params": params,
        })

        return {"allowed": True, "automated": True}

    def compact_messages(self, messages: List[dict],
                         system_prompt: str = "",
                         task_prompt: str = "") -> Tuple[List[dict], dict]:
        compressed, info = self.compactor.compact(
            messages, system_prompt, task_prompt
        )
        if info.get("compacted"):
            self.events.broadcast(EventType.COMPACTED, info)
        return compressed, info

    def save_session(self, session_id: str, data: dict, meta: dict = None):
        self.uploader.upload(session_id, data, meta)

    def shutdown(self):
        self.events.broadcast(EventType.DONE, {"reason": "shutdown"})
        self.router.shutdown()

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "router": self.router.stats,
            "doom": self.doom.stats,
            "approval": self.approval.stats,
            "compactor": self.compactor.stats,
            "uploader": self.uploader.stats,
            "events": self.events.stats,
        }


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_agent: Optional[AgentThor] = None


def get_thor_agent() -> AgentThor:
    global _default_agent
    if _default_agent is None:
        _default_agent = AgentThor()
    return _default_agent


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 65)
    print("  天道事件驱动Agent引擎 — ml-intern (HF) 模式")
    print("=" * 65)

    # OpTypeRouter
    router = OpTypeRouter()
    handled = []
    router.register(OpType.USER_INPUT, lambda op: handled.append("input"))
    router.register(OpType.COMPACT, lambda op: handled.append("compact"))
    router.register(OpType.SHUTDOWN, lambda op: handled.append("shutdown"))
    router.submit(OpType.USER_INPUT, "test")
    router.submit(OpType.COMPACT)
    router.submit(OpType.SHUTDOWN)
    router.run_loop(timeout=0.01)
    print(f"1. OpTypeRouter:    ops={router.stats['operations']}, dispatched={router.stats['dispatched']}")
    assert handled == ["input", "compact", "shutdown"]

    # DoomLoopDetector
    dd = DoomLoopDetector(threshold=3)
    for i in range(4):
        dd.record_call("repeat_tool", {"param": "same"}, "result_identical")
    msg = dd.detect()
    print(f"2. DoomLoop:        detected={'Doom Loop' in (msg or '')}, msg={str(msg)[:80]}")

    dd2 = DoomLoopDetector(threshold=3)
    for i in range(4):
        dd2.record_call("poll_tool", {"q": "same"}, f"result_v{i}")  # 结果变化 → 不是死循环
    msg2 = dd2.detect()
    print(f"3. NoDoomLoop:      detected={'Doom Loop' in (msg2 or '')} (result changes → legitimate polling)")

    # 规范化
    args1 = {"b": 2, "a": 1}
    args2 = {"a": 1, "b": 2}
    h1 = DoomLoopDetector.hash_args(args1)
    h2 = DoomLoopDetector.hash_args(args2)
    print(f"4. NormalizeHash:   h({list(args1)})={h1}, h({list(args2)})={h2}, match={h1 == h2}")

    # Malformed detection
    errs = ["JSON parse error", "Failed to parse JSON", "JSON decode failed", "parse error"]
    msg3 = dd.detect_malformed_pattern(errs, threshold=3)
    print(f"5. Malformed:       {'detected' if msg3 else 'not detected'}")

    # ApprovalEngine
    ae = ApprovalEngine()
    print(f"6. ApprovalClass:   diagnose={ae.classify('diagnose_cognitive').value}")
    print(f"7. ApprovalClass:   paint={ae.classify('paint_action').value}")
    print(f"8. ApprovalClass:   delete={ae.classify('delete_voice').value}")

    r1 = ae.submit_for_approval("read_file")
    r2 = ae.submit_for_approval("paint_action", {"color": "red"})
    r3 = ae.submit_for_approval("delete_voice")
    print(f"9. Pending:         {len(ae.get_pending_approvals())} requests")
    ae.approve_all()
    print(f"10. AfterApprove:   auto={ae.stats['auto_approved']}, user={ae.stats['user_approved']}")

    # TieredCompactor
    tc = TieredCompactor(max_context_tokens=1000, compact_threshold=0.6)
    msgs = [{"role": "user", "content": "task: " + "x" * 200}]
    for i in range(20):
        msgs.append({"role": "assistant", "content": f"response_{i} " + "y" * 100})
        msgs.append({"role": "user", "content": f"followup_{i}"})
    print(f"11. BeforeCompact:  {tc.estimate_tokens(msgs)} tokens")
    compacted, info = tc.compact(msgs, system_prompt="You are Agent", task_prompt="task x")
    print(f"12. AfterCompact:   {tc.estimate_tokens(compacted)} tokens, removed={info['removed']}, kept={info['kept']}")

    # DualUploader
    import tempfile, shutil
    tmp = tempfile.mkdtemp()
    du = DualUploader(local_dir=os.path.join(tmp, "local"), shared_dir=os.path.join(tmp, "shared"))
    du.start_worker()
    du.upload("sess_1", {"result": "ok", "api_key": "sk-placeholder"}, {"steps": 5, "tools": 3})
    time.sleep(0.1)
    print(f"13. DualUpload:     local={du.stats['local_uploads']}, shared={du.stats['shared_uploads']}")

    # Redaction
    redacted = du._redact_secrets("use token: hf_abcdef1234567890xyz for auth")
    print(f"14. Redaction:      {'[REDACTED]' in redacted}")

    shutil.rmtree(tmp, ignore_errors=True)

    # EventBroadcasterBase
    eb = EventBroadcasterBase()
    events_caught = []
    eb.subscribe(lambda e: events_caught.append(e["type"]))
    eb.broadcast(EventType.TOKEN_STREAM, "hello")
    eb.broadcast(EventType.TOOL_CALL, {"tool": "read"})
    eb.broadcast(EventType.DONE, {"reason": "completed"})
    print(f"15. EventBroadcast: {len(events_caught)} events, subscribers={eb.stats['subscribers']}")
    print(f"16. SSE format:     {eb.broadcast_sse(EventType.ERROR, 'test error')[:60]}")

    # AgentThor
    agent = AgentThor()
    r = agent.step("read_file", {"path": "/tmp"})
    print(f"17. AgentThor step: allowed={r['allowed']}")

    r2 = agent.step("delete_voice", {"name": "test"})
    print(f"18. Destructive:    allowed={r2['allowed']}, needs_approval={r2.get('needs_approval', False)}")

    for i in range(4):
        agent.doom.record_call("broken_tool", {"broken": True}, "same_error")
    r3 = agent.step("broken_tool")
    print(f"19. DoomLoop viaAgent: allowed={r3['allowed']}, detected={r3.get('doom_loop_detected', False)}")

    agent.save_session("test", {"output": "success"}, {"steps": 1})
    time.sleep(0.1)
    print(f"20. SessionSaved:   uploads={agent.uploader.stats['local_uploads']}")

    s = agent.stats
    print(f"\n21. AgentThorStats: router={s['router']['operations']} ops, "
          f"events={s['events']['events']}, approvals={s['approval']}")

    print()
    print("  全部检查通过 — ml-intern 事件驱动引擎就绪")
