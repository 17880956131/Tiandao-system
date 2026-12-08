# -*- coding: utf-8 -*-
from __future__ import annotations
"""bookmark_routes — 收藏/剪藏投递路由（P573续 P3）

定位：用户收藏/剪藏资料 → 训练语料池的 API 投递入口。
遵循本项目既有路由多模块模式（dashboard_extended / console_routes）：
  本模块自身从 stream_server_core import app 并在 import 时注册 @app.route，
  dashboard.py 在顶部 import 本模块完成路由装载；本模块 import console_routes
  复用 _require_admin（单向依赖，无循环）。
L2 单循环：无独立监听线程——收藏为用户手动投递（POST），剪贴板感知能力由
  L3 os_abstraction ClipboardManager 提供，本通道只接收显式投递文本。
"""
import logging

from flask import jsonify, request

from common.L4_0_engines.api.core_modules.stream_server_core import app
from common.L4_0_engines.desktop.services.data.fetcher_corpus_patch import (
    get_data_pipeline,
)
from common.L5_2_services.api.stream.server.console_routes import _require_admin

logger = logging.getLogger("bookmark_routes")


@app.route("/api/bookmark/ingest", methods=["POST"])
def bookmark_ingest():
    """[P573续 P3] 收藏/剪藏投递：用户资料经同一语料门控入训练池。

    body: {"text": "...", "source_type": "bookmark"|"clip", "ref": "可选标注"}
      → {"status": "ok", "bookmark_kept": n, "bookmark_note": "..."}
    门控复用 network_corpus_gate.yaml（bookmark_* 段）：DataPurifier 清洗切句
    → 固定高置信（用户主动收藏=高质量信号）→ sha256 去重 →
    RealtimeTrainingData.add_corpus_lines 实时入训 + 按日落盘（落盘即入训）。
    """
    auth = _require_admin()
    if auth is not None:
        return auth
    body = request.get_json(silent=True) or {}
    text = str(body.get("text") or "")
    if not text.strip():
        return jsonify({"status": "error", "error": "text 不能为空"}), 400
    source_type = str(body.get("source_type") or "bookmark")
    ref = str(body.get("ref") or "")
    try:
        result = get_data_pipeline().ingest_bookmark(
            text, source_type=source_type, ref=ref or None)
    except Exception as e:  # noqa: BLE001 — L8 管道装配异常显式上报
        logger.warning("bookmark ingest pipeline error: %s", e)
        return jsonify({"status": "error", "error": str(e)}), 500
    return jsonify({"status": "ok", **result})
