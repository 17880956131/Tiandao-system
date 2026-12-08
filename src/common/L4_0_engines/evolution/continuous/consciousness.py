"""
持续意识引擎 — 系统不再"处理完就没了"

解决三个问题:
1. 跨请求失忆 → SessionStateManager 持久化认知状态
2. 被动响应 → ConsciousnessLoop 常驻认知循环 + 主动发言
3. 短连接 → InternalMessageBus 长连接消息推送

核心理念: 像活体一样持续运行，而非"计算器"式请求-响应。
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L2_0_tools.path.canon import path_canon

import hashlib
import logging
import os
import pickle
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional

from ._types import ProactiveThought, SessionState

logger = logging.getLogger(__name__)

_SESSION_DIR: Optional[str] = None

def _get_session_dir() -> str:
    global _SESSION_DIR
    if _SESSION_DIR is None:
        _SESSION_DIR = str(path_canon.get_data_dir("sessions"))
        os.makedirs(_SESSION_DIR, exist_ok=True)
    return _SESSION_DIR

def __getattr__(name: str):
    if name == "SESSION_DIR":
        return _get_session_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ══════════════════════════════════════════════════════════════════
# 方案一: SessionStateManager — 跨请求认知状态持久化
# ══════════════════════════════════════════════════════════════════

class SessionStateManager(BaseModule):
    def __init__(self, storage_dir: Optional[str] = None):
        if storage_dir is None:
            storage_dir = SESSION_DIR
        self._storage_dir = storage_dir
        self._sessions: Dict[str, SessionState] = {}
        self._lock = threading.RLock()
        os.makedirs(storage_dir, exist_ok=True)

    def get_or_create(self, user_id: str,
                       session_id: Optional[str] = None) -> SessionState:
        with self._lock:
            sid = session_id or f"{user_id}_{int(time.time())}"
            filepath = self._filepath(user_id)

            if os.path.exists(filepath):
                try:
                    with open(filepath, "rb") as f:
                        state = pickle.load(f)
                    state.last_active = time.time()
                    self._sessions[user_id] = state
                    logger.info("session loaded for '%s': %d turns",
                                 user_id, len(state.dialog_history) // 2)
                    return state
                except (EOFError, pickle.UnpicklingError, KeyError) as e:
                    logger.warning("get_or_create 执行失败: %s", e)
                    logger.warning("corrupted session for '%s', creating new", user_id)

            state = SessionState(
                session_id=sid, user_id=user_id,
                created_at=time.time(), last_active=time.time())
            self._sessions[user_id] = state
            self._save(state)
            logger.info("new session created for '%s': %s", user_id, sid)
            return state

    def save(self, user_id: str) -> bool:
        with self._lock:
            state = self._sessions.get(user_id)
            if state is None:
                return False
            return self._save(state)

    def _save(self, state: SessionState) -> bool:
        try:
            with open(self._filepath(state.user_id), "wb") as f:
                pickle.dump(state, f)
            return True
        except Exception as e:
            logger.error("failed to save session '%s': %s", state.user_id, e)
            return False

    def sync_cognitive_signal(self, user_id: str,
                                energy: float, entropy: float, attention: float
                                ) -> None:
        with self._lock:
            state = self._sessions.get(user_id)
            if state is None:
                return
            state.cognitive_energy = energy
            state.cognitive_entropy = entropy
            state.cognitive_attention = attention
            state.cycle_count += 1

    def get_context_for(self, user_id: str) -> Dict[str, Any]:
        with self._lock:
            state = self._sessions.get(user_id)
            if state is None:
                return {"status": "no_session", "user_id": user_id}
            return state.to_dict()

    def list_active_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [s.to_dict() for s in self._sessions.values()]

    def cleanup_idle_sessions(self, max_idle_s: float = 3600.0) -> int:
        with self._lock:
            now = time.time()
            removed = []
            for uid, s in list(self._sessions.items()):
                if now - s.last_active > max_idle_s:
                    removed.append(uid)
            for uid in removed:
                try:
                    os.remove(self._filepath(uid))
                except OSError as e:
                    logger.debug("cleanup_idle_sessions 执行失败: %s", e)
                self._sessions.pop(uid, None)
            if removed:
                logger.info("cleaned up %d idle sessions", len(removed))
            return len(removed)

    def _filepath(self, user_id: str) -> str:
        safe = hashlib.md5(user_id.encode()).hexdigest()[:12]
        return os.path.join(self._storage_dir, f"session_{safe}.pkl")

    def get_state(self, user_id: str) -> Optional[SessionState]:
        return self._sessions.get(user_id)

    def process_message(self, user_id: str, message: str,
                         reply_fn: Optional[Callable[[str, str], str]] = None,
                         nlg: Any = None,
                         cognitive_signal: Optional[Dict[str, float]] = None
                         ) -> Dict[str, Any]:
        state = self.get_or_create(user_id)

        if nlg is not None and cognitive_signal is not None:
            result = nlg.generate(
                user_message=message,
                cognitive_signal=cognitive_signal,
                dialog_context=state.get_context_window(10),
            )
            reply = result.reply
        elif reply_fn is not None:
            reply = reply_fn(message, state.get_context_window(10))
        else:
            reply = f"收到: {message[:40]}。我还不会说话，需要接入CognitiveNLG。"

        state.add_dialog_turn(message, reply)
        state.cognitive_attention = min(1.0, state.cognitive_attention + 0.05)
        self._save(state)

        return {
            "reply": reply,
            "session": state.to_dict(),
            "proactive": state.proactive_queue[-1] if state.proactive_queue else None,
        }


# ══════════════════════════════════════════════════════════════════
# 方案二+三: ConsciousnessLoop — 持续认知主循环 + 消息总线
# ══════════════════════════════════════════════════════════════════

class InternalMessageBus(BaseModule):
    def __init__(self, max_queue: int = 200):
        self._queues: Dict[str, deque] = {}
        self._broadcast: deque = deque(maxlen=max_queue)
        self._lock = threading.RLock()
        self._subscribers: Dict[str, List[Callable]] = {}
        self._thought_counter = 0

    def publish(self, topic: str, message: Dict[str, Any]) -> None:
        with self._lock:
            queue = self._queues.setdefault(topic, deque(maxlen=100))
            queue.append(message)
            self._broadcast.append({"topic": topic, **message})

            for cb in self._subscribers.get(topic, []):
                try:
                    cb(message)
                except Exception as e:
                    logger.warning("publish 执行失败: %s", e)

    def poll(self, topic: str, consume: bool = True) -> Optional[Dict[str, Any]]:
        with self._lock:
            queue = self._queues.get(topic)
            if not queue:
                return None
            return queue.popleft() if consume else queue[0]

    def poll_all(self, topic: str, consume: bool = True) -> List[Dict[str, Any]]:
        with self._lock:
            queue = self._queues.get(topic)
            if not queue:
                return []
            items = list(queue)
            if consume:
                queue.clear()
            return items

    def subscribe(self, topic: str, callback: Callable) -> None:
        with self._lock:
            self._subscribers.setdefault(topic, []).append(callback)

    def queue_proactive_thought(self, user_id: str, thought: ProactiveThought) -> None:
        self._thought_counter += 1
        self.publish(f"proactive:{user_id}", thought.to_dict())


class L4EvolutionConsciousnessLoop(BaseModule):
    def __init__(self):
        self._bus = InternalMessageBus()
        self._session_mgr = SessionStateManager()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._paused = threading.Event()
        self._paused.set()
        self._stop = threading.Event()
        self._cycle_count = 0
        self._pipeline = None
        self._introspector = None
        self._anomaly_detector = None

        self._curiosity_threshold = 0.55
        self._boredom_threshold_s = 120.0
        self._loop_interval_s = 2.0
        self._thought_templates = [
            ("curiosity", "我刚才在思考{context}……这个问题让我好奇。"),
            ("insight", "回顾我们的对话，我意识到{context}。"),
            ("reflection", "自我检查: 我的能量水平是{energy:.2f}，{energy_feel}。"),
            ("question", "关于你之前提到的{context}，你是怎么看{aspect}的？"),
            ("observation", "有趣的是，我注意到{context}似乎存在某种规律。"),
        ]
        self._proactive_history: List[ProactiveThought] = []
        self._max_proactive_history = 100

    def bind(self, pipeline: Any = None, introspector: Any = None,
              anomaly_detector: Any = None) -> None:
        if pipeline is not None:
            self._pipeline = pipeline
        if introspector is not None:
            self._introspector = introspector
        if anomaly_detector is not None:
            self._anomaly_detector = anomaly_detector

    def start(self, interval_s: float = 2.0) -> None:
        if self._running:
            return
        self._loop_interval_s = interval_s
        self._running = True
        self._stop.clear()
        self._paused.set()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="consciousness_loop")
        self._thread.start()
        logger.info("consciousness loop started (interval=%.1fs)", interval_s)

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        self._paused.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._running = False
        logger.info("consciousness loop stopped: %d cycles", self._cycle_count)

    def pause(self) -> None:
        self._paused.clear()

    def resume(self) -> None:
        self._paused.set()

    @property
    def is_running(self) -> bool:
        return self._running and (self._thread.is_alive() if self._thread else False)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._paused.wait()

            try:
                self._cycle_count += 1

                if self._cycle_count % 5 == 0:
                    self._session_mgr.cleanup_idle_sessions(max_idle_s=1800.0)

                if self._pipeline and self._introspector:
                    cog = self._pipeline.cognitive.get_consciousness_signal()
                    energy = float(cog.get("energy", 0.5))
                    entropy = float(cog.get("entropy", 0.3))
                    attention = float(cog.get("attention", 0.5))

                    # ── 涌现三元: 每周期显式调用 ──
                    emg_status = None
                    try:
                        if hasattr(self._pipeline, 'learn_orchestrator') and \
                           hasattr(self._pipeline.learn_orchestrator, '_emergence_middleware'):
                            mw = self._pipeline.learn_orchestrator._emergence_middleware
                            if mw is not None and mw.is_enabled():
                                emg_status = mw.loop_step()
                    except Exception as e:
                        logger.warning("_loop 执行失败: %s", e)
                    if emg_status:
                        energy = (energy + emg_status.get("energy", energy)) / 2
                        if "_hilbert_coherence" not in cog:
                            cog["_lyapunov"] = emg_status.get("lyapunov", 0.0)

                    for uid, state in list(self._session_mgr._sessions.items()):
                        self._session_mgr.sync_cognitive_signal(
                            uid, energy, entropy, attention)

                    for uid, state in list(self._session_mgr._sessions.items()):
                        self._maybe_generate_proactive(state)

            except Exception as e:
                logger.warning("_loop 执行失败: %s", e)

            self._stop.wait(self._loop_interval_s)

    def _maybe_generate_proactive(self, state: SessionState) -> None:
        idle = state.get_idle_seconds()

        if state.cognitive_energy < self._curiosity_threshold:
            return

        if idle < self._boredom_threshold_s and len(state.working_memory) < 5:
            return

        context = ""
        if state.dialog_history:
            recent = state.dialog_history[-4:]
            for entry in recent:
                if entry["role"] == "user":
                    context = entry["content"][:80]
                    break

        energy_feel = (
            "精力旺盛" if state.cognitive_energy > 0.8 else
            "精力正常" if state.cognitive_energy > 0.5 else
            "有些疲惫")

        template_idx = hash(f"{state.session_id}_{int(time.time()/30)}") % len(
            self._thought_templates)
        cat, template = self._thought_templates[template_idx]

        content = template.format(
            context=context or "我们的对话",
            energy=state.cognitive_energy,
            energy_feel=energy_feel,
            aspect=["原因", "规律", "影响", "解决方法"]
                   [hash(state.session_id) % 4],
        )

        for existing in state.working_memory[-10:]:
            if existing.get("content", "") == content:
                return

        thought = ProactiveThought(
            thought_id=f"thought_{self._cycle_count}_{hash(content) % 10000:04d}",
            target_user_id=state.user_id,
            category=cat,
            content=content,
            urgency=state.cognitive_energy * (1 - state.cognitive_entropy),
            energy_at_generation=state.cognitive_energy,
        )

        state.add_thought(content, cat)
        state.proactive_queue.append(thought.to_dict())
        if len(state.proactive_queue) > 20:
            state.proactive_queue = state.proactive_queue[-10:]

        self._proactive_history.append(thought)
        if len(self._proactive_history) > self._max_proactive_history:
            self._proactive_history = self._proactive_history[-50:]

        self._bus.queue_proactive_thought(state.user_id, thought)

        logger.info("proactive thought for '%s': [%s] %s",
                     state.user_id, cat, content[:60])

    def get_proactive_for(self, user_id: str) -> List[Dict[str, Any]]:
        return self._bus.poll_all(f"proactive:{user_id}", consume=True)

    def get_bus(self) -> InternalMessageBus:
        return self._bus

    def get_session_mgr(self) -> SessionStateManager:
        return self._session_mgr

    def get_loop_status(self) -> Dict[str, Any]:
        return {
            "running": self._running,
            "cycles": self._cycle_count,
            "active_sessions": len(self._session_mgr._sessions),
            "sessions": self._session_mgr.list_active_sessions(),
            "proactive_count": len(self._proactive_history),
            "recent_proactive": [
                p.to_dict() for p in self._proactive_history[-5:]
            ],
            "paused": not self._paused.is_set(),
        }


# ══════════════════════════════════════════════════════════════════
# 便捷入口: 一键启动持续意识
# ══════════════════════════════════════════════════════════════════

def process_with_memory(user_id: str, message: str,
                         reply_fn: Optional[Callable[[str, str], str]] = None,
                         storage_dir: Optional[str] = None,
                         nlg_engine: Any = None
                         ) -> Dict[str, Any]:
    """处理用户消息并生成回复

    P0修复: 支持 nlg_engine 注入, 优先使用意识守护进程的 reply 方法
    生成可读中文, 替代旧的模板文本回复。

    Args:
        user_id: 用户ID
        message: 用户消息
        reply_fn: 自定义回复函数 (msg, ctx) -> str
        storage_dir: 会话存储目录
        nlg_engine: 意识守护进程实例 (ConsciousnessDaemon),
                    若提供则调用其 reply() 方法生成中文回复

    Returns:
        包含 reply/session/proactive 的字典
    """
    if storage_dir is None:
        storage_dir = SESSION_DIR
    mgr = SessionStateManager(storage_dir=storage_dir)

    # P0修复: 优先使用意识守护进程的 reply 方法
    if reply_fn is None:
        if nlg_engine is not None and hasattr(nlg_engine, 'reply'):
            def reply_fn(msg: str, ctx: str) -> str:
                try:
                    return nlg_engine.reply(msg)
                except Exception as e:
                    logger.warning("nlg_engine.reply 失败, 回退到模板: %s", e)
                    words = msg.replace("?", "").replace("!", "").replace("。", "")
                    return f"收到你的消息：{words[:20]}…… 我还在学习中。"
        else:
            def reply_fn(msg: str, ctx: str) -> str:
                words = msg.replace("?", "").replace("!", "").replace("。", "")
                return f"收到你的消息：{words[:20]}…… 我还在学习中，需要更多对话来理解你。"

    return mgr.process_message(user_id, message, reply_fn)


def start_conscious_system(pipeline, introspector,
                            interval_s: float = 2.0
                            ) -> ConsciousnessLoop:
    loop = ConsciousnessLoop()
    loop.bind(
        pipeline=pipeline,
        introspector=introspector,
        anomaly_detector=(
            pipeline.ai_defense.anomaly_detector
            if hasattr(pipeline, 'ai_defense') else None))
    loop.start(interval_s=interval_s)

    session = loop._session_mgr.get_or_create("default_user")
    session.add_thought("我醒来了。", "system")

    ir = introspector.who_am_i()
    session.add_thought(f"我是{ir.identity.get('name', '?')}，运行在{ir.running_on.get('os', '?')}上。", "identity")

    return loop
