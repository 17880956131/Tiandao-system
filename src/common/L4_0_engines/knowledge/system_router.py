"""统一系统交互路由 — A类接线型（配置驱动降解后）

接线模式: 管道路由
保留原因: 统一JSON协议路由器，含20+个action handler的运行时分发，无法配置化

A类降解记录：
  - 2026-07-15: 标记为接线型保留
  - 2026-07-16: A4降解 — action分类与参数元数据下沉至 integration_metadata.yaml
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, Optional

from common.L3_0_base.base.config_loader import BaseConfigLoader

_logger = logging.getLogger("systems.tiandao.L5_1_system_router")


def _resolve_config_path(name: str, fallback: str) -> str:
    """P327 路由优先：配置路径优先经配置路由解析，失败回退 L8 旧路径"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(name, required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:
        _logger.debug("_resolve_config_path 执行失败: %s", e)
    return fallback


def _load_system_router_config() -> Dict[str, Any]:
    """从 integration_metadata.yaml 加载 SystemRouter 配置"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # src/common/L4_0_engines/knowledge → 项目根目录 = 4 层
    project_root = os.path.abspath(os.path.join(current_dir, "../../../.."))
    config_path = _resolve_config_path(
        "model_wiring_integration_metadata",
        os.path.join(project_root, "configs", "model", "wiring", "integration_metadata.yaml"),
    )
    loader = BaseConfigLoader(config_path)
    return loader.get_section("system_router")


class SystemRouter:
    """将所有 TiandaoSystem 能力暴露为统一 JSON 协议"""

    def __init__(self):
        self._system: Any = None
        self._ready = False

    def bind(self, system: Any) -> bool:
        self._system = system
        self._ready = system is not None
        return self._ready

    def is_ready(self) -> bool:
        return self._ready and self._system is not None

    def dispatch(self, action: str, params: Optional[Dict] = None) -> Dict[str, Any]:
        params = params or {}
        t0 = time.time()
        try:
            handler = _HANDLERS.get(action)
            if handler is None:
                return {
                    "status": "error",
                    "error": f"未知 action: {action}",
                    "available": list(_HANDLERS.keys()),
                }
            data = handler(self, params)
            return {
                "status": "ok",
                "data": data,
                "elapsed_ms": round((time.time() - t0) * 1000, 1),
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "elapsed_ms": round((time.time() - t0) * 1000, 1),
            }

    def get_capabilities(self) -> Dict[str, Any]:
        caps = {}
        for action in _HANDLERS:
            doc = _HANDLERS.__doc__ or ""
            caps[action] = {
                "category": _ACTION_CATEGORIES.get(action, "general"),
                "params": _ACTION_PARAMS.get(action, {}),
            }
        return caps

    # ═══════════════════════════════════════════════════════
    #  具体 Handler 实现
    # ═══════════════════════════════════════════════════════

    def _h_system_status(self, params: Dict) -> Dict:
        s = self._system
        status = s.get_status() if hasattr(s, "get_status") else {}
        return {
            "cognitive": status.get("cognitive_system", False),
            "knowledge_graph": status.get("knowledge_graph", False),
            "learn_orchestrator": status.get("learn_orchestrator", False),
            "embodied_learn_loop": status.get("embodied_learn_loop", {}),
            "unified_model": status.get("unified_model", False),
            "hardware": status.get("hardware_adapter", False),
        }

    def _h_web_search(self, params: Dict) -> Dict:
        q = params.get("query", "")
        if not q:
            return {"summary": "", "error": "请提供 query 参数"}
        orch = getattr(self._system, "learn_orchestrator", None)
        if orch is None:
            return {"summary": "", "error": "学习编排器未就绪"}
        result = orch.search_web(q)
        return {
            "summary": result.get("summary", "")[:500],
            "urls": result.get("urls", [])[:5],
            "source": result.get("source", "unknown"),
        }

    def _h_learn(self, params: Dict) -> Dict:
        goal = params.get("goal", "")
        if not goal:
            return {"error": "请提供 goal 参数"}
        orch = getattr(self._system, "learn_orchestrator", None)
        if orch is None:
            return {"error": "学习编排器未就绪"}
        trace = orch.run_learn_cycle(goal, source_type=params.get("source", "explore"))
        return trace.to_dict()

    def _h_learn_batch(self, params: Dict) -> Dict:
        goals = params.get("goals", [])
        if not goals:
            return {"error": "请提供 goals 列表"}
        orch = getattr(self._system, "learn_orchestrator", None)
        if orch is None:
            return {"error": "学习编排器未就绪"}
        traces = orch.run_batch(goals, cycles_per_goal=1)
        return {"count": len(traces), "traces": [t.to_dict() for t in traces]}

    def _h_cognitive_state(self, params: Dict) -> Dict:
        orch = getattr(self._system, "learn_orchestrator", None)
        if orch is None:
            return {"error": "学习编排器未就绪"}
        return orch.get_consciousness_state()

    def _h_kg_stats(self, params: Dict) -> Dict:
        orch = getattr(self._system, "learn_orchestrator", None)
        if orch is None:
            return {"error": "学习编排器未就绪"}
        return orch.get_kg_stats()

    def _h_kg_query(self, params: Dict) -> Dict:
        kg = getattr(self._system, "knowledge_graph", None)
        if kg is None:
            return {"error": "知识图谱未就绪"}
        entity = params.get("entity", "")
        if not entity:
            return {"error": "请提供 entity 参数"}
        node = kg.query_node(entity) if hasattr(kg, "query_node") else None
        edges = kg.query_edges(entity) if hasattr(kg, "query_edges") else []
        return {"entity": entity, "node": node, "edges": edges}

    def _h_embody_once(self, params: Dict) -> Dict:
        loop = getattr(self._system, "embodied_learn_loop", None)
        if loop is None:
            return {"error": "具身学习闭环未就绪"}
        threshold = params.get("threshold", 0.4)
        trace = loop.run_once(novel_threshold=threshold)
        return trace.to_dict()

    def _h_embody_continuous(self, params: Dict) -> Dict:
        loop = getattr(self._system, "embodied_learn_loop", None)
        if loop is None:
            return {"error": "具身学习闭环未就绪"}
        frames = min(params.get("frames", 5), 30)
        interval = params.get("interval", 2.0)
        traces = loop.run_continuous(max_frames=frames, interval_s=interval)
        return {
            "frames": len(traces),
            "results": [t.to_dict() for t in traces],
        }

    def _h_memory_narrative(self, params: Dict) -> Dict:
        orch = getattr(self._system, "learn_orchestrator", None)
        if orch is None:
            return {"error": "学习编排器未就绪"}
        if orch._integrated_consciousness:
            return {"narrative": orch._integrated_consciousness.get_memory_narrative()}
        return {"narrative": ""}

    def _h_capabilities(self, params: Dict) -> Dict:
        return self.get_capabilities()

    def _h_bridge_stats(self, params: Dict) -> Dict:
        try:
            import importlib
            _perception_mod = importlib.import_module(
                "common.L4_0_engines.cognitive.integrations.variants.perception"
            )
            PERCEPTION_BRIDGE = getattr(_perception_mod, "PERCEPTION_BRIDGE", None)
            return PERCEPTION_BRIDGE._stats if PERCEPTION_BRIDGE else {}
        except Exception as e:
            return {"error": str(e)}

    def _h_desktop_run(self, params: Dict) -> Dict:
        instruction = params.get("instruction", "")
        if not instruction:
            return {"error": "请提供 instruction 参数"}
        try:
            from common.L4_0_engines.infra.desktop.loop import DESKTOP_LOOP
            orch = getattr(self._system, "learn_orchestrator", None)
            result = DESKTOP_LOOP.run_cycle(instruction, None, orch)
            return result
        except Exception as e:
            return {"error": str(e)}

    def _h_desktop_screenshot(self, params: Dict) -> Dict:
        try:
            from common.L4_0_engines.infra.desktop.loop import DESKTOP_LOOP
            b64 = DESKTOP_LOOP.screenshot_to_base64(scale=0.5)
            return {"base64": b64[:100] + "..." if len(b64) > 100 else b64}
        except Exception as e:
            return {"error": str(e)}

    def _h_agent_start(self, params: Dict) -> Dict:
        try:
            from common.L4_0_engines.agents.auto.agent import AUTO_AGENT
            from common.L4_0_engines.infra.desktop.loop import DESKTOP_LOOP
            orch = getattr(self._system, "learn_orchestrator", None)
            AUTO_AGENT.bind(DESKTOP_LOOP, orch)
            AUTO_AGENT.start()
            return AUTO_AGENT.get_status()
        except Exception as e:
            return {"error": str(e)}

    def _h_agent_status(self, params: Dict) -> Dict:
        try:
            from common.L4_0_engines.agents.auto.agent import AUTO_AGENT
            return AUTO_AGENT.get_status()
        except Exception as e:
            return {"error": str(e)}

    def _h_agent_stop(self, params: Dict) -> Dict:
        try:
            from common.L4_0_engines.agents.auto.agent import AUTO_AGENT
            AUTO_AGENT.stop()
            return {"message": "自主代理已停止"}
        except Exception as e:
            return {"error": str(e)}

    def _h_task_start(self, params: Dict) -> Dict:
        try:
            from common.L4_0_engines.pipelines.tasks.task_engine import TASK_ENGINE
            from common.L4_0_engines.agents.auto.agent import AUTO_AGENT
            from common.L4_0_engines.infra.desktop.loop import DESKTOP_LOOP
            TASK_ENGINE.bind(system=self._system, desktop_loop=DESKTOP_LOOP,
                             auto_agent=AUTO_AGENT)
            TASK_ENGINE.start(interval_s=8.0)
            return TASK_ENGINE.get_stats()
        except Exception as e:
            return {"error": str(e)}

    def _h_task_stats(self, params: Dict) -> Dict:
        try:
            from common.L4_0_engines.pipelines.tasks.task_engine import TASK_ENGINE
            return TASK_ENGINE.get_stats()
        except Exception as e:
            return {"error": str(e)}

    def _h_task_stop(self, params: Dict) -> Dict:
        try:
            from common.L4_0_engines.pipelines.tasks.task_engine import TASK_ENGINE
            TASK_ENGINE.stop()
            return {"message": "任务管道已停止"}
        except Exception as e:
            return {"error": str(e)}

    def _h_task_config(self, params: Dict) -> Dict:
        try:
            from common.L4_0_engines.pipelines.tasks.task_engine import CONFIG_PATH
            import yaml
            if not os.path.exists(CONFIG_PATH):
                return {"error": "配置文件不存在"}
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return {"config": yaml.safe_load(f)}
        except Exception as e:
            return {"error": str(e)}

    def _h_control_status(self, params: Dict) -> Dict:
        try:
            from common.L4_0_engines.infra.control.arbiter import CONTROL_ARBITER
            return CONTROL_ARBITER.get_status()
        except Exception as e:
            return {"error": str(e)}

    def _h_control_mode(self, params: Dict) -> Dict:
        try:
            from common.L4_0_engines.infra.control.arbiter import CONTROL_ARBITER
            return CONTROL_ARBITER.set_mode(params.get("mode", "user_priority"))
        except Exception as e:
            return {"error": str(e)}

    def _h_control_resources(self, params: Dict) -> Dict:
        try:
            from common.L4_0_engines.infra.resources.system.resource.scanner import RESOURCE_SCANNER
            return RESOURCE_SCANNER.scan(force=True)
        except Exception as e:
            return {"error": str(e)}


# ── Handler 注册表 ──
_HANDLERS: Dict[str, Any] = {}

_cfg = _load_system_router_config()
_ACTION_CATEGORIES: Dict[str, str] = _cfg.get("categories", {})
_ACTION_PARAMS: Dict[str, Dict] = _cfg.get("params", {})


def _register_handlers(router_cls):
    for name in dir(router_cls):
        if name.startswith("_h_"):
            action = name[3:]
            method = getattr(router_cls, name)
            _HANDLERS[action] = method


_register_handlers(SystemRouter)
_HANDLERS["capabilities"] = SystemRouter._h_capabilities
_ACTION_CATEGORIES["capabilities"] = "系统"
