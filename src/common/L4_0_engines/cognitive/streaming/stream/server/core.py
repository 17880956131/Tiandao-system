# -*- coding: utf-8 -*-

from __future__ import annotations

r"""stream_server_core — Flask应用基础设施、全局状态、SSE工具、单例获取器

L4 引擎层：流式服务的核心基础设施（Flask app / STATE / SSE / 单例）
从 L5_2_services/api/stream/server_core.py 下沉而来，
以消除 L4→L5 反向依赖（handlers/routes/pipelines 均在 L4）。

原 3053 行 stream_server.py 拆分后本文件 ~280 行。
"""
import os
import time
import json
import threading
import logging
from common.L1_0_definitions.brand import get_logger
import traceback
import numpy as np
from flask import Flask, jsonify

from common.L4_0_engines.infra.output.unified.output.pipeline import UnifiedOutputPipeline
from common.L4_1_models.cognitive.intent.parser import IntentParser
from common.L4_1_models.cognitive.language.encoder import LanguageEncoderLanguage
from common.L1_0_definitions.constants.path_constants import config_get as configuration_get
from common.L5_1_system.registry import (
    get_system,
    get_orchestrator,
    set_orchestrator,
    set_stream_server
)
_logger = logging.getLogger(__name__)

_server_logger = get_logger("stream_server")


def _log_exc(tag, e=None):
    try:
        _server_logger.warning("[%s] %s: %s", tag, e or '', traceback.format_exc()[-300:])
    except Exception as e:
        _logger.warning("_log_exc 执行失败: %s", e)


try:
    from flask_cors import CORS
except ImportError as e:
    _logger.debug("core 执行失败: %s", e)
    _server_logger.debug("[可选依赖] flask_cors 不可用")
    CORS = None
try:
    from flask_sock import Sock
except ImportError as e:
    _logger.debug("core 执行失败: %s", e)
    _server_logger.debug("[可选依赖] flask_sock 不可用")
    Sock = None

app = Flask(__name__, static_folder=None)
if CORS:
    CORS(app)
sock = Sock(app) if Sock else None

# [P562-契约校验] 统一错误 JSON：404/500 不再返回空 body/HTML
# （前端 .json() 拿空 body 抛 "Unexpected end of JSON input" 的根因面之一）
from flask import jsonify as _jsonify


@app.errorhandler(404)
def _not_found(_e):
    try:
        return _jsonify({"status": "error", "code": 404,
                         "message": "endpoint not found", "ok": False}), 404
    except Exception as _ex:  # noqa: BLE001
        _server_logger.error("[404 handler] 异常: %s", _ex)
        return "", 404


@app.errorhandler(500)
def _server_error(_e):
    _server_logger.error("[500] %s", _e)
    return _jsonify({"status": "error", "code": 500,
                     "message": "internal server error", "ok": False}), 500

STATE = {
    "sessions": {},
    "lock": threading.Lock(),
    "active_streams": 0,
    "total_requests": 0,
    "virtual_screen": None,
    "cognitive_loop": None,
    "screen_broadcast": [],
    "screen_lock": threading.Lock(),
    "screen_subscribers": [],
    "touch_state": {
        "active_touches": 0,
        "points": [],
        "gesture": "none",
        "trail": [],
        "pressure_grid": [],
        "cycles": 0,
        "source": "simulated",
    },
    "touch_lock": threading.Lock(),
}


class _StreamStatusSource:
    """流式服务状态访问器 — 供 ToolIntegrationLoader 配置驱动使用"""
    @property
    def stats(self):
        return {
            "active_streams": STATE["active_streams"],
            "total_requests": STATE["total_requests"],
            "sessions": len(STATE["sessions"]),
        }


def get_stream_status_source():
    """工厂函数 — 返回状态访问器实例"""
    return _StreamStatusSource()


def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream_event(etype: str, content=None, **kw) -> str:
    d = {"type": etype}
    if content is not None:
        d["content"] = content
    d.update(kw)
    return sse(d)


def _chunk_text(text: str, delay_ms: int = 10):
    if '<' in text:
        yield text
    else:
        for i, char in enumerate(text):
            yield char
            if i % 3 == 0:
                time.sleep(delay_ms / 1000.0)


def _get_client_web_dir() -> str:
    from common.L2_0_tools.path.canon import path_canon
    return str(path_canon.project_root / "client" / "web")


def _get_system_singleton():
    return get_system()


def _get_orchestrator():
    orch = STATE.get("_orchestrator")
    if orch is not None:
        return orch
    orch = get_orchestrator()
    if orch is not None:
        STATE["_orchestrator"] = orch
    return orch


def _set_orchestrator(orch):
    set_orchestrator(orch)
    STATE["_orchestrator"] = orch
    system = get_system()
    if system:
        system._orchestrator = orch


_language_encoder = None
_intent_parser = None
_output_pipeline = None


def _get_language_encoder():
    global _language_encoder
    if _language_encoder is None:
        _language_encoder = LanguageEncoderLanguage(embedding_dim=256)
    return _language_encoder


def _get_intent_parser():
    global _intent_parser
    if _intent_parser is None:
        _intent_parser = IntentParser()
    return _intent_parser


def _get_output_pipeline():
    global _output_pipeline
    if _output_pipeline is None:
        _output_pipeline = UnifiedOutputPipeline()
    return _output_pipeline


_start_time = time.time()

try:
    from typing import List
except ImportError as e:
    _logger.debug("core 执行失败: %s", e)
    List = list

_log_subscribers = []


class _LogHandler(logging.Handler):
    def emit(self, record):
        msg = self.format(record)
        for q in _log_subscribers:
            try:
                q.put_nowait(msg)
            except Exception as e:
                _logger.warning("emit 执行失败: %s", e)


_log_handler = _LogHandler()
_log_handler.setFormatter(logging.Formatter(
    "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S"))
_log_handler.setLevel(logging.INFO)
logging.getLogger().addHandler(_log_handler)


def _system_dispatch_internal(action, params=None):
    params = params or {}
    try:
        from common.L4_0_engines.knowledge.system_router import SystemRouter
        _system = _get_system_singleton()
        if _system is None:
            return jsonify({"status": "error", "error": "TiandaoSystem not initialized"}), 503
        _router = SystemRouter()
        _router.bind(_system)
        result = _router.dispatch(action, params)
        return jsonify(result)
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


def config_get(section: str, key: str, default=None):
    try:
        cfg = configuration_get(section)
        if isinstance(cfg, dict):
            if section in cfg and isinstance(cfg[section], dict):
                return cfg[section].get(key, default)
            return cfg.get(key, default)
        return default
    except Exception as e:
        _logger.warning("config_get 执行失败: %s", e)
        return default


# ═══════════════════════════════════════════════════════════════
# [P557] 统一 API 网关 — 挂载具身终端 Blueprint 到 7860 主进程
# ---------------------------------------------------------------
# 目标：所有操作窗口（web/mobile/desktop/具身终端）只连 7860 一个后端。
# 能力来源：5050 chat app 的 pet/worker/file/voice Blueprint（22 条路由），
# 经 unified_gateway.yaml 配置驱动挂载到本 app，5050 退役后能力不丢。
# 导入/注册失败不阻断启动（L8：中间件失败不阻断服务）。
# ═══════════════════════════════════════════════════════════════

def _register_unified_gateway_blueprints() -> None:
    """读取 unified_gateway.yaml 的 blueprints 清单，注册 enabled 的 Blueprint 到本 app。

    依赖链（core → pet_routes → chat_helpers → chat）不反向触碰本模块，
    无循环导入；配置缺失时静默跳过（keep 7860 现有路由不受影响）。
    """
    try:
        from common.L2_0_tools.config.config_router import (
            load_yaml_config, add_config_route)
        # 注册短名路由：configs/services/api/unified_gateway.yaml
        # （自动扫描按路径转下划线为 services_api_unified_gateway，这里补短名）
        add_config_route("unified_gateway", "configs/services/api/unified_gateway.yaml")
        cfg = load_yaml_config("unified_gateway", required=False) or {}
        blueprints = (cfg.get("unified_gateway") or {}).get("blueprints") or {}
        registered: list = []
        for name, spec in blueprints.items():
            spec = spec or {}
            if not spec.get("enabled", True):
                continue
            module_name = spec.get("module", "")
            attr_name = spec.get("attr", "")
            if not module_name or not attr_name:
                continue
            module = __import__(module_name, fromlist=[attr_name])
            bp = getattr(module, attr_name)
            app.register_blueprint(bp)
            registered.append(name)
        if registered:
            _server_logger.info(
                "[P557] 统一 API 网关：7860 已挂载具身终端 Blueprint %s", registered)
    except Exception as e:  # noqa: BLE001 — 装配失败不阻断启动
        _server_logger.warning("[P557] 统一 API 网关 Blueprint 挂载失败（不阻断启动）: %s", e)


_register_unified_gateway_blueprints()
