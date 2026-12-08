# -*- coding: utf-8 -*-
"""Claw-Code 工具系统 — 工具函数

从 system.py 提取的无状态模块级函数，与引擎类分离。
"""
from __future__ import annotations

import os
import json
import socket
from common.L3_0_base.os_abstraction import get_os_adapter
from pathlib import Path
from typing import Any, Dict, List

from common.L4_0_engines.research.claw.tool._types import PermissionLevel, ToolSpec
import logging
_logger = logging.getLogger(__name__)


_CLAW_KG_TRIPLES: list = []
_SAFETY_BASE = None
_COG_OPTIMIZER = None
_CONV_MONITOR = None
_THINK_ENGINE = None
_INTENT_ROUTER = None


def _workspace_root() -> Path:
    from pathlib import Path
    try:
        from common.L2_0_tools.path.canon import PathCanon
        return PathCanon().project_root
    except Exception as e:
        _logger.debug("_workspace_root 执行失败: %s", e)
        from pathlib import Path as _P
        return _P(".").resolve()


def _safe_resolve(path: str) -> Path:
    from pathlib import Path
    root = _workspace_root()
    p = Path(path)
    if not p.is_absolute():
        p = root / p
    p = p.resolve()
    if root not in p.parents and p != root:
        raise ValueError(f"\u8def\u5f84\u8d8a\u754c(\u5de5\u4f5c\u533a\u5916): {path}")
    return p


def _ensure_kg_loaded() -> bool:
    global _CLAW_KG_TRIPLES
    if _CLAW_KG_TRIPLES:
        return True
    try:
        from common.L4_0_engines.knowledge.graph.kg.verify.bridge import (
            load_ownthink_triples,
        )
        triples = load_ownthink_triples()
        if triples:
            _CLAW_KG_TRIPLES = triples
            return True
        return False
    except Exception as e:
        _logger.warning("_ensure_kg_loaded 执行失败: %s", e)
        return False


def _tool_search_knowledge(query: str = "", limit: int = 10, **kw) -> dict:
    if not query:
        return {"ok": False, "error": "empty query", "hits": 0}
    if not _ensure_kg_loaded():
        return {"ok": False, "error": "kg unavailable", "hits": 0, "query": query}
    try:
        results = []
        facts: dict = {}
        for t in _CLAW_KG_TRIPLES:
            s = (t.get("subject") or "").split("[")[0].strip()
            p = str(t.get("predicate") or "")
            o = str(t.get("object") or "")
            if query in s or query in o:
                results.append(t)
                if p:
                    facts.setdefault(p, [])
                    if o and o not in facts[p]:
                        facts[p].append(o)
            if len(results) >= limit:
                break
        return {
            "ok": True, "hits": len(results), "query": query,
            "facts": {k: v[:5] for k, v in facts.items()},
            "triples": results,
        }
    except Exception as e:
        return {"ok": False, "error": str(e), "hits": 0, "query": query}


class _SessionStore:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._init()
        return cls._instance

    def _init(self):
        self.sessions: dict = {}
        self.current: str = "default"
        self.sessions[self.current] = {"todos": [], "history": []}

    def _persist_dir(self):
        d = _workspace_root() / "data" / "sessions"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def set_todos(self, todos, session_id=None):
        sid = session_id or self.current
        self.sessions.setdefault(sid, {"todos": [], "history": []})
        self.sessions[sid]["todos"] = list(todos or [])
        self._save(sid)
        return len(self.sessions[sid]["todos"])

    def get_todos(self, session_id=None):
        sid = session_id or self.current
        return self.sessions.get(sid, {}).get("todos", [])

    def _save(self, sid):
        import json
        try:
            with open(self._persist_dir() / f"{sid}.json", "w", encoding="utf-8") as f:
                json.dump(self.sessions[sid], f, ensure_ascii=False)
        except Exception as e:
            _logger.warning("_save 执行失败: %s", e)

    def manage(self, action="list", session_id=None, **kw):
        if action == "list":
            return {"ok": True, "sessions": list(self.sessions.keys()),
                    "current": self.current}
        if action == "create":
            sid = session_id or f"session_{len(self.sessions)}"
            self.sessions[sid] = {"todos": [], "history": []}
            self.current = sid
            return {"ok": True, "created": sid, "current": self.current}
        if action == "switch":
            if session_id in self.sessions:
                self.current = session_id
                return {"ok": True, "current": self.current}
            return {"ok": False, "error": "session not found", "session_id": session_id}
        if action == "clear":
            sid = session_id or self.current
            if sid in self.sessions:
                self.sessions[sid] = {"todos": [], "history": []}
                self._save(sid)
            return {"ok": True, "cleared": sid}
        if action == "export":
            sid = session_id or self.current
            return {"ok": True, "session_id": sid, "data": self.sessions.get(sid, {})}
        return {"ok": False, "error": f"unknown action: {action}"}


def _tool_todo_write(todos=None, session_id=None, **kw) -> dict:
    store = _SessionStore()
    count = store.set_todos(todos, session_id)
    return {"ok": True, "updated": True, "count": count,
            "todos": store.get_todos(session_id)}


def _tool_manage_session(action="list", session_id=None, **kw) -> dict:
    return _SessionStore().manage(action=action, session_id=session_id, **kw)


def _tool_chat_nl(text: str = "", **kw) -> dict:
    global _INTENT_ROUTER
    if not text:
        return {"ok": False, "error": "empty text"}

    intent, confidence, meta = "general", 0.0, {}
    try:
        from common.L4_1_models.cognitive.codegraph.context import (
            IntentRouter,
        )
        if _INTENT_ROUTER is None:
            _INTENT_ROUTER = IntentRouter()
        routed = _INTENT_ROUTER.route(text)
        if isinstance(routed, tuple) and len(routed) >= 2:
            intent, confidence = routed[0], routed[1]
            meta = routed[2] if len(routed) > 2 else {}
    except Exception as e:
        _logger.warning("_tool_chat_nl 执行失败: %s", e)

    reply, backend = "", "none"
    try:
        from common.L4_0_engines.agents.reasoners import get_reasoner
        from common.L3_0_base import ReasonRequest
        reasoner = get_reasoner()
        resp = reasoner.reason(ReasonRequest(
            prompt=text,
            system="\u4f60\u662f\u5929\u9053\u7cfb\u7edf\u7684\u52a9\u624b, \u7b80\u6d01\u6e05\u6670\u5730\u56de\u7b54\u7528\u6237\u3002",
            metadata={"intent": intent},
        ))
        if resp.ok and resp.text:
            reply, backend = resp.text, resp.backend
    except Exception as e:
        _logger.warning("_tool_chat_nl 执行失败: %s", e)

    if not reply:
        reply = f"[\u610f\u56fe:{intent}] \u6536\u5230: {text[:60]}"
        backend = "fallback"

    return {"ok": True, "reply": reply, "intent": intent,
            "confidence": round(float(confidence), 3), "backend": backend}


def _tool_check_convergence(total_gap: float = 1.0, kg_gap: float = 0.0,
                            tf_gap: float = 0.0, nn_gap: float = 0.0,
                            round_idx: int = 0, **kw) -> dict:
    global _CONV_MONITOR
    try:
        from common.L4_1_models.cognitive.painting.convergence.monitor import (
            ConvergenceMonitor,
        )
        if _CONV_MONITOR is None:
            _CONV_MONITOR = ConvergenceMonitor()
        rep = _CONV_MONITOR.track(total_gap, kg_gap, tf_gap, nn_gap, round_idx)
        return {"ok": True, **rep.to_dict()}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _tool_diagnose_cognitive(cognitive_state=None, task: str = "", **kw) -> dict:
    global _COG_OPTIMIZER
    try:
        from common.L4_1_models.cognitive.state.optimizer import (
            CognitiveStateOptimizer,
        )
        if _COG_OPTIMIZER is None:
            _COG_OPTIMIZER = CognitiveStateOptimizer()
        cs = cognitive_state or {"energy": 0.65, "attention": 0.55, "entropy": 0.25}
        rep = _COG_OPTIMIZER.diagnose(cs, task=task)
        return {"ok": True, **rep.to_dict()}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _tool_think_deep(goal: str = "", task_type: str = "control",
                     max_steps: int = 8, **kw) -> dict:
    global _THINK_ENGINE
    if not goal:
        return {"ok": False, "error": "empty goal"}
    try:
        if _THINK_ENGINE is None:
            # [Phase 2-路径C-补丁31] LLM 增强思考优先（L8 回退规则引擎）
            from common.L4_0_engines.cognitive.deep_thinking_patch import (
                get_think_engine,
            )
            _THINK_ENGINE = get_think_engine()
        chain = _THINK_ENGINE.chain_of_thought(goal, task_type, max_steps=max_steps)
        return {"ok": True, **chain.summary()}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _tool_paint_action(description: str = "", rounds: int = 1, **kw) -> dict:
    try:
        from common.L4_1_models.cognitive.painting.loop import (
            PaintingClosedLoop,
        )
        loop = PaintingClosedLoop(target_description=description)
        loop.initialize()
        result = None
        for _ in range(max(1, rounds)):
            result = loop.step()
        out = {"ok": True}
        if result is not None and hasattr(result, "to_dict"):
            out.update(result.to_dict())
        state = getattr(loop, "_state", None)
        if state is not None:
            out["total_strokes"] = getattr(state, "total_strokes", None)
        return out
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _tool_evaluate_painting(canvas=None, target_description: str = "",
                            round_idx: int = 0, **kw) -> dict:
    try:
        import numpy as np
        from common.L4_1_models.cognitive.triple.evaluator import (
            TripleLinePaintingEvaluator,
        )
        if canvas is None:
            return {"ok": False, "error": "canvas required"}
        ev = TripleLinePaintingEvaluator(target_description or "blank")
        result = ev.evaluate(np.asarray(canvas, dtype="float32"), round_idx)
        out = result.to_dict()
        # 补充三线差距字段（EvaluationResult.to_dict 仅含 mAP 指标）
        out["total_gap"] = round(float(result.gap_total), 4) \
            if result.gap_total is not None else None
        out["nn"] = result.gap_nn
        out["kg"] = result.gap_kg
        out["tf"] = result.gap_tf
        return {"ok": True, **out}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _tool_audit_safety(**kw) -> dict:
    global _SAFETY_BASE
    try:
        from common.L3_0_base.immutable.safety.base import ImmutableSafetyBase
        if _SAFETY_BASE is None:
            _SAFETY_BASE = ImmutableSafetyBase()
            try:
                _SAFETY_BASE.finalize()
            except Exception as e:
                _logger.warning("_tool_audit_safety 执行失败: %s", e)
        rep = _SAFETY_BASE.audit_report()
        axioms = rep.get("axioms", {})
        return {
            "ok": True,
            "integrity": rep.get("integrity_valid", False),
            "axioms_ok": all(a.get("passed") for a in axioms.values()) if axioms else False,
            "rules": rep.get("rules_total_count", 0),
            "axioms": axioms,
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _tool_optimize_cognitive(cognitive_state=None, task: str = "", **kw) -> dict:
    global _COG_OPTIMIZER
    try:
        from common.L4_1_models.cognitive.state.optimizer import (
            CognitiveStateOptimizer,
        )
        if _COG_OPTIMIZER is None:
            _COG_OPTIMIZER = CognitiveStateOptimizer()
        cs = cognitive_state or {"energy": 0.65, "attention": 0.55, "entropy": 0.25}
        r = _COG_OPTIMIZER.optimize(cs, task=task)
        return {
            "ok": True,
            "clarity_delta": r.clarity_delta,
            "before": r.before_state,
            "after": r.optimized_state,
            "steps": r.steps_taken,
            "summary": r.summary,
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _tool_physics_simulate(bodies=None, steps: int = 10, dt: float = 1 / 60,
                           **kw) -> dict:
    try:
        from common.L4_1_models.cognitive.pure.physics.engine import (
            PurePhysicsEngine,
        )
        eng = PurePhysicsEngine()
        for b in (bodies or [{"pos": (0, 3, 0)}]):
            eng.add_sphere(**b)
        st = None
        for _ in range(max(1, steps)):
            st = eng.step(dt)
        return {
            "ok": True, "steps": steps,
            "sim_time": getattr(st, "simulation_time", None),
            "collisions": getattr(st, "collision_count", None),
            "energy": getattr(st, "total_energy", None),
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _tool_write_file(path: str = "", content: str = "", **kw) -> dict:
    if not path:
        return {"ok": False, "error": "empty path"}
    try:
        target = _safe_resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "written": True, "path": str(target),
                "bytes": len(content.encode("utf-8"))}
    except Exception as e:
        return {"ok": False, "error": str(e), "path": path}


def _tool_read_file(path: str = "", max_bytes: int = 100000, **kw) -> dict:
    if not path:
        return {"ok": False, "error": "empty path"}
    try:
        target = _safe_resolve(path)
        if not target.exists():
            return {"ok": False, "error": "not found", "path": str(target)}
        data = target.read_text(encoding="utf-8", errors="replace")[:max_bytes]
        return {"ok": True, "content": data, "path": str(target),
                "bytes": len(data.encode("utf-8"))}
    except Exception as e:
        return {"ok": False, "error": str(e), "path": path}


def _tool_list_files(path: str = "", pattern: str = "*", max_depth: int = 2, **kw) -> dict:
    import os
    from pathlib import Path
    root = _workspace_root()
    target = _safe_resolve(path) if path else root
    if not target.exists():
        return {"ok": False, "error": "path not found", "path": str(target)}
    if not target.is_dir():
        return {"ok": False, "error": "not a directory", "path": str(target)}
    try:
        entries = []
        for dirpath, dirnames, filenames in os.walk(target):
            depth = Path(dirpath).relative_to(target).parts
            if len(depth) >= max_depth:
                dirnames.clear()
                continue
            for fn in filenames[:100]:
                if _fnmatch(fn, pattern):
                    full = Path(dirpath) / fn
                    try:
                        size = full.stat().st_size
                    except Exception as e:
                        _logger.warning("_tool_list_files 执行失败: %s", e)
                        size = 0
                    entries.append({
                        "name": fn,
                        "path": str(full.relative_to(root)),
                        "size": size,
                        "depth": len(depth),
                    })
            if len(entries) >= 200:
                break
        return {"ok": True, "path": str(target.relative_to(root)),
                "count": len(entries), "entries": entries[:200]}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _fnmatch(name: str, pattern: str) -> bool:
    if pattern == "*":
        return True
    import fnmatch as _fm
    return _fm.fnmatch(name, pattern)


def _tool_perceive_environment(detail: str = "", **kw) -> dict:
    import platform
    import psutil
    root = _workspace_root()
    py_files = sum(1 for _ in root.rglob("*.py")) if root.exists() else 0
    yaml_files = sum(1 for _ in root.rglob("*.yaml")) if root.exists() else 0
    try:
        mem = psutil.virtual_memory()
        mem_info = {"total_gb": round(mem.total / 1e9, 1),
                    "used_pct": round(mem.percent, 1)}
    except Exception as e:
        _logger.warning("_tool_perceive_environment 执行失败: %s", e)
        mem_info = {"total_gb": 0, "used_pct": 0}
    return {
        "ok": True,
        "objects": [
            {"type": "workspace", "path": str(root), "py_files": py_files, "yaml_files": yaml_files},
            {"type": "system", "os": get_os_adapter().get_platform_info().os_type, "python": platform.python_version()},
        ],
        "scene": f"workspace({py_files} py, {yaml_files} yaml), {get_os_adapter().get_platform_info().os_type}, mem {mem_info.get('used_pct', '?')}%",
        "memory": mem_info,
    }


def _tool_sync_devices(action: str = "status", **kw) -> dict:
    import socket
    hostname = socket.gethostname()
    local_ips = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ips.append(s.getsockname()[0])
        s.close()
    except Exception as e:
        _logger.warning("_tool_sync_devices 执行失败: %s", e)
    return {
        "ok": True,
        "paired": len(local_ips),
        "devices": [{"name": hostname, "ip": ip, "role": "local"} for ip in local_ips],
        "action": action,
    }

