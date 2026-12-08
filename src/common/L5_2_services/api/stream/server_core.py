# -*- coding: utf-8 -*-
from __future__ import annotations
r"""stream_server_core — re-export 桥接壳（向后兼容）

原实现已下沉到 L4：
  common.L4_0_engines.cognitive.streaming.stream.server.core

保留本文件仅为向下兼容，避免破坏已有 L5 层的引用。
新代码请直接 import L4 路径。
"""

from common.L4_0_engines.cognitive.streaming.stream.server.core import (  # noqa: F401 — re-export
    app,
    sock,
    STATE,
    sse,
    stream_event,
    _server_logger,
    _log_exc,
    _start_time,
    _chunk_text,
    _get_client_web_dir,
    _get_system_singleton,
    _get_orchestrator,
    _set_orchestrator,
    _get_language_encoder,
    _get_intent_parser,
    _get_output_pipeline,
    _system_dispatch_internal,
    _log_subscribers,
    _log_handler,
    _LogHandler,
    config_get,
)
