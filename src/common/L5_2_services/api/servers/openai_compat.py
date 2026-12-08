# -*- coding: utf-8 -*-
"""[P1037] OpenAI 兼容入站端点 — 方向二「大脑 → 任意系统」的路由层

把自研全脑模型的推理入口对外暴露成标准 completion 语义，外部 agent / 任意系统
可像调 OpenAI 一样调它（base_url = http://<host>:<port>/v1）：

  - POST /v1/chat/completions   标准对话补全（OpenAI 规范字段名）
  - GET  /v1/models             标准模型清单 {"object":"list","data":[...]}
  - GET  /health                服务健康（目标 app 已有同名规则时保留既有的）

本文件只做 Flask 路由注册与 HTTP 层，校验/后端分发/响应组装在
`brain_serving.py`（无 Flask 依赖，可离线直测）—— 与 `brain.py` / `hot_reload.py`
同为「register_xxx_routes(app)」函数式挂载模式（AGENTS.md 路由注册机制 2）。

铁律遵循：
  · P145 / 规则O(P484)：不新建 Flask 实例、不新建监听端口、不写独立启动脚本，
    端点挂到既有 app（5050 chat / 7860 dashboard）上复用其监听。
  · 层级：HTTP 只在 L5_2_services，绝不写进 L5_1_system/whole_brain_system.py。
  · 训练孤岛禁令：只调推理入口，零 optimizer / 零 backward / 零训练循环。
  · 配置化优先：全部参数走 configs/services/brain_serving.yaml（经 config_router）。

装配点（必须真实调用，否则 architecture_audit INFRA-ASM 门禁拦截）：
  · src/common/L5_2_services/orchestrators/system_orchestrator.py（dashboard app）
  · scripts/start.py _start_flask（stream 壳 app）

联动配置：configs/services/brain_serving.yaml、configs/services/server_ports.yaml
          （openai_compat_server 段，mode=mounted_on_existing）
联动文档：docs/design/P1037_对外标准服务接口OpenAI兼容入站端点专项.md
"""

from __future__ import annotations

import logging
import time
import uuid

from common.L5_2_services.api.servers.brain_serving import (
    _get_serving_cfg,
    build_payload,
    check_auth,
    completion_response,
    dispatch,
    err_body,
    health_response,
    models_response,
    validate_body,
)

logger = logging.getLogger(__name__)

# 幂等守卫哨兵（与 brain.py:340 同构：查 app.view_functions，不用模块级全局变量）
_SENTINEL_ENDPOINT = "handle_openai_chat_completions"


def register_openai_compat_routes(app):
    """把 OpenAI 兼容入站端点注册到既有 Flask app（不新建实例/端口/进程）。

    用法（装配点）：
        from common.L5_2_services.api.servers.openai_compat import (
            register_openai_compat_routes)
        register_openai_compat_routes(app)

    幂等守卫：同一 app 重复调用直接返回原 app，不重复注册、不抛
    Flask "overwriting an existing endpoint function" 异常。
    """
    if _SENTINEL_ENDPOINT in getattr(app, "view_functions", {}):
        logger.debug("[P1037] openai_compat 路由已注册，跳过重复注册")
        return app

    from flask import jsonify, request

    def _completion():
        cfg = _get_serving_cfg()
        auth_err = check_auth(request.headers.get)
        if auth_err is not None:
            return jsonify(auth_err[0]), auth_err[1]
        if not cfg.get("enabled", True):
            body, status = err_body("对外服务已在配置中关闭"
                                    "（brain_serving.openai_compat.enabled=false）",
                                    "server_error", None, "service_disabled", 503)
            return jsonify(body), status

        data = request.get_json(silent=True, force=True)
        err, messages, model_id = validate_body(data)
        if err is not None:
            return jsonify(err[0]), err[1]

        session_id = str(request.headers.get("X-Session-Id")
                         or (data.get("user") if isinstance(data, dict) else "")
                         or "openai_compat")
        t0 = time.time()
        try:
            out = dispatch(build_payload(messages, model_id, session_id))
        except Exception as e:  # noqa: BLE001 — L8 兜底：绝不裸 500
            logger.error("[P1037] /v1/chat/completions 异常: %s", e, exc_info=True)
            body, status = err_body(f"内部错误: {type(e).__name__}: {str(e)[:120]}",
                                    "server_error", None, "internal_error", 500)
            return jsonify(body), status

        if not out.get("ok"):
            body, status = err_body(out.get("message") or "推理后端不可用", "server_error",
                                    None, out.get("code") or "backend_unavailable",
                                    int(out.get("status") or 503))
            return jsonify(body), status

        if not str(out.get("content") or "").strip():
            # 诚实降级：入口通了但没产出文本（训练中/权重未就绪）→ 不伪造回复
            body, status = err_body("全脑模型未产出回复（训练中或权重未就绪）",
                                    "server_error", None, "empty_completion", 503)
            return jsonify(body), status

        body = completion_response(
            out, model_id, f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time()))
        logger.info("[P1037] completion ok model=%s backend=%s tokens=%s/%s %.0fms",
                    body.get("model"), (out.get("extra") or {}).get("backend"),
                    body["usage"]["prompt_tokens"], body["usage"]["completion_tokens"],
                    (time.time() - t0) * 1000)
        return jsonify(body), 200

    def _models():
        try:
            return jsonify(models_response()), 200
        except Exception as e:  # noqa: BLE001 — L8：结构化降级不裸 500
            logger.error("[P1037] /v1/models 异常: %s", e, exc_info=True)
            body, status = err_body(f"模型清单读取失败: {str(e)[:120]}",
                                    "server_error", None, "internal_error", 500)
            return jsonify(body), status

    def _health():
        try:
            return jsonify(health_response()), 200
        except Exception as e:  # noqa: BLE001 — L8
            logger.error("[P1037] /health 异常: %s", e, exc_info=True)
            return jsonify({"status": "degraded", "service": "tiandao-openai-compat",
                            "error": str(e)[:120]}), 200

    app.add_url_rule("/v1/chat/completions", _SENTINEL_ENDPOINT, _completion,
                     methods=["POST"])
    app.add_url_rule("/v1/models", "handle_openai_models", _models, methods=["GET"])

    # /health：目标 app 已有同名路径 → 保留既有端点不覆盖（L8 降级）
    existing = {r.rule for r in app.url_map.iter_rules()}
    if "/health" in existing:
        logger.info("[P1037] /health 已存在于目标 app，保留既有端点不覆盖")
    elif bool((_get_serving_cfg().get("health") or {}).get("register_if_absent", True)):
        app.add_url_rule("/health", "handle_openai_health", _health, methods=["GET"])

    logger.info("[P1037] OpenAI 兼容入站端点已注册: "
                "POST /v1/chat/completions, GET /v1/models, GET /health(若缺)")
    return app


__all__ = ["register_openai_compat_routes"]
