# -*- coding: utf-8 -*-
"""
APIRegistry — 统一 API 端点注册表

从 configs/common/registries/api_registry.yaml 动态注册/分配/注销/发现 HTTP 端点,
支持自动生成 Flask 路由, 彻底消除硬编码。

核心功能:
  load      — 加载 YAML 注册表 → 端点索引
  register  — 运行时动态注册新端点 (不修改YAML)
  unregister — 运行时注销端点 (暂停或下线)
  get_endpoint — 按路径+方法查询
  list_endpoints — 按分组列出
  build_flask_routes — 自动注册所有已启用端点到 Flask app
  get_status — 统计信息

用法:
  registry = APIRegistry()
  registry.load()
  registry.build_flask_routes(app, loop=perception_loop)
"""


from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from common.L1_0_definitions.constants.path_constants import resolve
from common.L1_0_definitions.types.knowledge.endpoint_registry_types import EndpointEntry

logger = logging.getLogger("APIRegistry")


class APIRegistry:

    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = str(resolve('config_root', 'configs') / 'api_registry.yaml')
        self._path = config_path
        self._config: Dict[str, Any] = {}
        self._endpoints: Dict[str, EndpointEntry] = {}  # key = "GET /path"
        self._groups: Dict[str, List[str]] = {}          # group → [endpoint keys]
        self._loaded: bool = False

    # ── 加载 ──────────────────────────────────────────────────

    def load(self) -> Dict[str, Any]:
        try:
            import yaml
            with open(self._path, "r", encoding="utf-8") as f:
                self._config = yaml.safe_load(f)
        except Exception as e:
            logger.warning("api_registry.yaml 加载失败: %s", str(e)[:60])
            self._config = {}
            return self._config

        self._endpoints.clear()
        self._groups.clear()
        count = 0

        for group in self._config.get("groups", []):
            if not group.get("enabled", True):
                continue
            gname = group["name"]
            self._groups[gname] = []
            for ep_cfg in group.get("endpoints", []):
                if not ep_cfg.get("enabled", True):
                    continue
                entry = EndpointEntry(
                    path=ep_cfg["path"],
                    methods=ep_cfg.get("methods", ["GET"]),
                    handler_name=ep_cfg["handler"],
                    description=ep_cfg.get("description", ""),
                    group=gname,
                    config=ep_cfg.get("config", {}),
                    auth=ep_cfg.get("auth", False),
                    rate_limit=ep_cfg.get("rate_limit", False),
                    rate_limit_rps=ep_cfg.get("rate_limit_rps", 0),
                    enabled=True,
                )
                for method in entry.methods:
                    key = "%s %s" % (method.upper(), entry.path)
                    self._endpoints[key] = entry
                self._groups[gname].append(entry.path)
                count += 1

        self._loaded = True
        logger.info("API注册表加载: %d 端点, %d 分组", count,
                      len(self._groups))
        return self._config

    # ── 注册/注销 ─────────────────────────────────────────────

    def register(self, path: str, methods: List[str],
                  handler: Callable, description: str = "",
                  group: str = "dynamic",
                  auth: bool = False, enabled: bool = True,
                  config: Dict[str, Any] = None) -> EndpointEntry:
        entry = EndpointEntry(
            path=path, methods=methods,
            handler_name="dynamic:%s" % path.replace("/", "_"),
            handler_fn=handler, description=description,
            group=group, config=config or {},
            auth=auth, enabled=enabled,
            registered_at=time.time(),
        )
        for method in methods:
            key = "%s %s" % (method.upper(), path)
            self._endpoints[key] = entry
        if group not in self._groups:
            self._groups[group] = []
        if path not in self._groups[group]:
            self._groups[group].append(path)
        logger.info("API注册: %s %s (%s)", methods[0], path, group)
        return entry

    def unregister(self, path: str, method: str = None):
        removed = 0
        keys_to_del = []
        for key, entry in list(self._endpoints.items()):
            if entry.path == path:
                if method and not key.startswith(method.upper()):
                    continue
                keys_to_del.append(key)
                removed += 1
        for key in keys_to_del:
            del self._endpoints[key]
        for gname, paths in self._groups.items():
            if path in paths:
                paths.remove(path)
        if removed > 0:
            logger.info("API注销: %s (%d 方法)", path, removed)
        return removed > 0

    # ── 查询 ──────────────────────────────────────────────────

    def get_endpoint(self, path: str, method: str = "GET"
                      ) -> Optional[EndpointEntry]:
        return self._endpoints.get("%s %s" % (method.upper(), path))

    def list_endpoints(self, group: str = None) -> List[EndpointEntry]:
        result = list(self._endpoints.values())
        seen = set()
        unique = []
        for e in result:
            if e.path not in seen:
                seen.add(e.path)
                if group is None or e.group == group:
                    unique.append(e)
        return sorted(unique, key=lambda x: x.path)

    def get_status(self) -> Dict[str, Any]:
        return {
            "loaded": self._loaded,
            "config_path": self._path,
            "total_endpoints": len(set(
                e.path for e in self._endpoints.values())),
            "total_method_entries": len(self._endpoints),
            "groups": {
                g: len(paths) for g, paths in self._groups.items()
            },
            "global": self._config.get("global", {}),
        }

    # ── Flask 路由构建 ────────────────────────────────────────

    def build_flask_routes(self, app: Any,
                            loop: Any = None,
                            kg_ref: Any = None,
                            override_handlers: Dict[str, Callable] = None):
        """从注册表自动注册所有已启用端点到 Flask app

        Args:
          app: Flask 实例
          loop: UnifiedPerceptionLoop 实例 (提供给处理器)
          kg_ref: KnowledgeGraph 实例
          override_handlers: 自定义处理器映射 {handler_name: fn}
        """
        overrides = override_handlers or {}
        builtin = self._default_handlers(loop, kg_ref)

        count = 0
        for key, entry in self._endpoints.items():
            if not entry.enabled:
                continue
            method, path = key.split(" ", 1)

            handler_fn = entry.handler_fn
            if handler_fn is None:
                handler_fn = overrides.get(
                    entry.handler_name,
                    builtin.get(entry.handler_name))

            if handler_fn is None:
                logger.debug("处理器未注册: %s → 跳过 %s", entry.handler_name, key)
                continue

            try:
                endpoint_name = entry.handler_name.replace(":", "_")[:50]
                app.add_url_rule(
                    path, endpoint_name,
                    view_func=handler_fn,
                    methods=[method])
                count += 1
                logger.debug("路由: %s %s → %s", method, path, entry.handler_name)
            except Exception as e:
                logger.warning("路由注册失败 %s %s: %s", method, path, str(e)[:60])

        logger.info("Flask路由注册: %d 端点", count)
        return count

    # ── 默认处理器 ────────────────────────────────────────────

    def _default_handlers(self, loop: Any, kg_ref: Any
                           ) -> Dict[str, Callable]:
        reg = self
        return {
            "handle_health": lambda: _health_handler(reg),
            "handle_metrics": lambda: _metrics_handler(loop),
            "handle_perceive": lambda: _perceive_handler(loop),
            "handle_perceive_status": lambda: _perceive_status_handler(loop),
            "handle_learn": lambda: _learn_handler(loop),
            "handle_export": lambda: _export_handler(loop),
            "handle_kg_pending": lambda: _kg_pending_handler(loop),
            "handle_kg_confirm": lambda: _kg_confirm_handler(loop),
            "handle_system_info": lambda: _system_info_handler(loop, reg),
            "handle_system_status": lambda: _system_status_handler(loop),
            "handle_modules_list": lambda: _modules_list_handler(),
            "handle_bridge_status": lambda: _bridge_status_handler(loop),
        }


# ═══════════════════════════════════════════════════════════════
# 默认处理器实现
# ═══════════════════════════════════════════════════════════════

def _need_request(f):
    """装饰器: 标记处理器需要 Flask request 对象"""
    f._need_request = True
    return f


def _json_resp(data: Dict[str, Any], status: int = 200):
    try:
        from flask import jsonify
        return jsonify(data), status
    except ImportError as e:
        logger.debug("_json_resp 执行失败: %s", e)
        import json
        return json.dumps(data, ensure_ascii=False), status, {
            "Content-Type": "application/json"}


# ── core ──────────────────────────────────────────────────────

def _health_handler(reg: APIRegistry):
    status = reg.get_status()
    return _json_resp({
        "status": "ok",
        "service": "Tiandao Cognitive System",
        "version": "1.9.0",
        "endpoints": status["total_endpoints"],
    })


def _metrics_handler(loop):
    if loop is None:
        return "tiandao_loop_tick 0\n", 200, {"Content-Type": "text/plain"}
    return loop.get_metrics(), 200, {"Content-Type": "text/plain"}


# ── perception ────────────────────────────────────────────────

@_need_request
def _perceive_handler(loop):
    from flask import request
    import base64
    import numpy as np

    data = request.get_json(silent=True) or {}
    query = data.get("query", "")
    concept = data.get("concept", "")
    image_b64 = data.get("image_b64", "")

    frame = None
    if image_b64:
        try:
            import cv2
            img_bytes = base64.b64decode(image_b64)
            nparr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        except Exception as e:
            logger.debug("_perceive_handler 执行失败: %s", e)
            import traceback; import logging
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])
    try:
        result = loop.run_one_cycle(query=query, concept=concept, frame=frame)
        return _json_resp({
            "success": True,
            "status": result.status,
            "tick": loop._tick,
            "concepts": result.cognitive.active_concepts[:5],
            "verification_score": result.verification.score,
            "action": result.action.speech[:100] if result.action.speech else "",
            "elapsed_ms": result.elapsed_ms,
        })
    except Exception as e:
        return _json_resp({"success": False, "error": str(e)[:200]}, 500)


def _perceive_status_handler(loop):
    if loop is None:
        return _json_resp({"error": "no loop"}, 503)
    status = loop.get_status()
    try:
        cs = loop.cognitive.get_consciousness_state()
        status["cognitive_energy"] = cs.get("energy", 0)
    except Exception as e:
        logger.warning("_perceive_status_handler 执行失败: %s", e)
        status["cognitive_energy"] = 0
    try:
        status["bridge"] = loop.bridge.get_status()
    except Exception as e:
        logger.warning("_perceive_status_handler 执行失败: %s", e)
        status["bridge"] = {}
    return _json_resp(status)


# ── learning ──────────────────────────────────────────────────

@_need_request
def _learn_handler(loop):
    from flask import request
    data = request.get_json(silent=True) or {}
    concept = data.get("concept", "unknown")
    feedback = data.get("feedback", 0)
    try:
        loop.run_one_cycle(query=concept, concept=concept)
        if feedback < 0.5:
            loop.weight_learner.collect_sample(
                score=feedback, stage="manual", label=concept)
            if loop.weight_learner.should_update():
                loop.weight_learner.update_weights(name="manual")
        return _json_resp({
            "success": True, "concept": concept, "feedback": feedback})
    except Exception as e:
        return _json_resp({"success": False, "error": str(e)[:200]}, 500)


def _export_handler(loop):
    try:
        data = {
            "experience": loop.experience.get_stats(),
            "weights": loop.weight_learner.get_stats(),
            "kg": loop.kg_learner.get_stats(),
            "exported_at": time.time(),
        }
        loop.storage.save_json("export", "knowledge_snapshot", data)
        return _json_resp({"success": True, "data": data})
    except Exception as e:
        return _json_resp({"success": False, "error": str(e)[:200]}, 500)


def _kg_pending_handler(loop):
    try:
        stats = loop.kg_learner.get_stats()
        return _json_resp({"pending": stats.get("pending_items", []),
                            "count": stats.get("pending_count", 0)})
    except Exception as e:
        return _json_resp({"error": str(e)[:200]}, 500)


@_need_request
def _kg_confirm_handler(loop):
    from flask import request
    data = request.get_json(silent=True) or {}
    entity = data.get("entity", "")
    attribute = data.get("attribute", "")
    try:
        loop.kg_learner.confirm_candidate(entity, attribute)
        loop.kg_learner.create_snapshot()
        return _json_resp({"success": True, "entity": entity,
                            "attribute": attribute})
    except Exception as e:
        return _json_resp({"success": False, "error": str(e)[:200]}, 500)


# ── admin ─────────────────────────────────────────────────────

def _system_info_handler(loop, reg: APIRegistry):
    info = {
        "system": "Tiandao Cognitive System",
        "version": "1.9.0",
        "mode": os.environ.get("COGNITIVE_ENV", "production"),
        "api": reg.get_status(),
    }
    if loop:
        info["loop"] = loop.get_status()
    return _json_resp(info)


def _system_status_handler(loop):
    if loop is None:
        return _json_resp({"error": "no loop"}, 503)
    subsystems = {}
    for name, method in [
        ("loop", lambda: loop.get_status()),
        ("experience", lambda: loop.experience.get_stats()),
        ("kg_learner", lambda: loop.kg_learner.get_stats()),
        ("weight_learner", lambda: loop.weight_learner.get_stats()),
        ("bridge", lambda: loop.bridge.get_status()),
    ]:
        try:
            subsystems[name] = method()
        except Exception as e:
            logger.debug("_system_status_handler 执行失败: %s", e)
            subsystems[name] = {"error": "unavailable"}
    return _json_resp({"subsystems": subsystems})


def _modules_list_handler():
    try:
        import yaml
        path = str(resolve('config_root', 'configs') / 'module_integration.yaml')
        # P327: 路由优先，路由不可用则保留原路径（降级）
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _routed = get_config_path("module_integration", required=False)
            if _routed:
                path = str(_routed)
        except Exception as e:
            logger.warning("_modules_list_handler 执行失败: %s", e)
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        modules = {}
        for k, v in cfg.get("modules", {}).items():
            if v.get("enabled", True):
                modules[k] = {
                    "id": v.get("module_id", ""),
                    "layer": v.get("layer", "unknown"),
                }
        return _json_resp({"modules": modules, "count": len(modules)})
    except Exception as e:
        return _json_resp({"error": str(e)[:200]}, 500)


def _bridge_status_handler(loop):
    if loop is None:
        return _json_resp({"error": "no loop"}, 503)
    try:
        return _json_resp({"bridge": loop.bridge.get_status()})
    except Exception as e:
        return _json_resp({"error": str(e)[:200]}, 500)


__all__ = ["APIRegistry", "EndpointEntry"]
