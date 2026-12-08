# -*- coding: utf-8 -*-
from __future__ import annotations
r"""天道流式交互服务 — Flask+SSE+WebSocket（re-export 壳）

原始 3053 行已拆分到 6 个文件：
  - stream_server_core.py        核心基础设施（Flask app、STATE、SSE工具、单例）
  - stream_server_handlers.py    NLG推理、虚拟屏、认知辅助
  - stream_server_routes.py      SSE聊天、WebSocket、状态诊断、认知闭环
  - stream_server_routes_api.py  摄像头、感知、音频、语音、需求、学习、隧道
  - stream_server_routes_misc.py KG、验证、大脑、训练、蒸馏、触觉
  - stream_server_dashboard.py   组件配置、预热、API管理器、启动入口

本文件保留为 re-export 壳，确保向后兼容：
  from common.L5_0_core.stream_server import app, STATE  # 仍然有效
"""

from common.L5_2_services.api.stream.server_core import (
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
)

from common.L4_0_engines.cognitive.streaming.stream.server.handlers import (
    _ensure_virtual_screen,
    _canvas_to_base64_png,
    _push_screen_update,
    _execute_cognitive_and_get_canvas,
    _generate_nlg_response,
    _call_trunk_model_response,
    _text_to_semantic_vector,
    _latent_to_response,
    _call_teacher_correction,
    _generate_template_response,
    _inject_chat_to_training,
    _run_model_inference,
    _parse_command_to_action,
    _feed_cognitive_result_to_learning,
)

try:
    from common.L4_0_engines.api.core_modules.stream_server_routes import (  # noqa: F401 — routes auto-register
        stream_chat,
        realtime,
        get_status,
        get_sessions,
        hud_monitor,
        index,
        system_call_stub,
        workstation,
        diag_inference,
        logs_stream,
        static_files,
        stream_status,
        stream_training,
        system_capabilities,
        system_status,
        system_ping,
        ui_config,
        system_dispatch,
        ws_screen,
        cognitive_execute,
    )
except ImportError:
    stream_chat = None
    realtime = None
    get_status = None
    get_sessions = None
    hud_monitor = None
    index = None
    system_call_stub = None
    workstation = None
    diag_inference = None
    logs_stream = None
    static_files = None
    stream_status = None
    stream_training = None
    system_capabilities = None
    system_status = None
    system_ping = None
    ui_config = None
    system_dispatch = None
    ws_screen = None
    cognitive_execute = None

try:
    from common.L4_0_engines.api.core_modules.stream_server_routes_api import (  # noqa: F401
        model_desktop_screenshot,
        camera_frame,
        camera_stream,
        camera_stream_mjpeg,
        _empty_jpeg_response,
        camera_status,
        perception_status,
        demand_state,
        demand_goals,
        learn_clarify,
        learn_search,
        speech_latest,
        speech_upload,
        _recognize_speech,
        audio_perception_start,
        audio_perception,
        audio_acoustic,
        tunnel_status,
        tunnel_start,
        tunnel_stop,
        tunnel_config,
        brain_infer,
        trainer_status,
        trainer_auto,
    )
except ImportError:
    model_desktop_screenshot = None
    camera_frame = None
    camera_stream = None
    camera_stream_mjpeg = None
    _empty_jpeg_response = None
    camera_status = None
    perception_status = None
    demand_state = None
    demand_goals = None
    learn_clarify = None
    learn_search = None
    speech_latest = None
    speech_upload = None
    _recognize_speech = None
    audio_perception_start = None
    audio_perception = None
    audio_acoustic = None
    tunnel_status = None
    tunnel_start = None
    tunnel_stop = None
    tunnel_config = None
    brain_infer = None
    trainer_status = None
    trainer_auto = None

from common.L4_0_engines.knowledge.stream.server.routes.misc import (  # noqa: F401
    kg_load,
    kg_query,
    ollama_models,
    verify_ollama,
    kg_demand,
    verify_fact,
    verify_three_lines,
    brain_status,
    train_distill,
    train_distill_status,
    teacher_models,
    touch_perception,
    _run_touch_cognitive_bridge,
    _generate_simulated_touch,
    _make_trail,
    _detect_gesture,
    _build_pressure_grid,
    desktop_execute,
    desktop_screenshot,
    desktop_stats,
    agent_start,
    agent_stop,
    agent_status,
    task_start,
    task_stop,
    task_stats,
    task_config,
    control_status,
    control_mode,
    control_resources,
)

from common.L5_2_services.api.stream.server.dashboard import (  # noqa: F401
    _load_component_config,
    frontend_config,
    parameter_spec,
    hud_config,
    workstation_config,
    desktop_config,
    mobile_config,
    chat_route,
    mobile_redirect,
    download_page,
    mobile_install_guide,
    api_manager_list,
    api_manager_add,
    api_manager_update,
    api_manager_delete,
    api_manager_test,
    api_manager_history,
    _warmup_system,
)

# 终端念头协议 + 设备授权（一核多念·阶段1）—— L8 动态激活：enabled=false 时端点返回 disabled，不注册副作用
from common.L5_2_services.api.stream.server.thoughts import (  # noqa: F401 — routes auto-register
    device_register,
    device_revoke,
    thought_derive,
    thought_heartbeat,
    thought_archive,
    thought_resurrect,
)

# 用户账号体系（注册/登录/注销/me）—— 手机端账号密码接入，无配对码
from common.L5_2_services.api.stream.server.user_api import (  # noqa: F401 — routes auto-register
    user_register,
    user_login,
    user_logout,
    user_me,
)

# 移动端 WebSocket 通道 + REST 兜底（/ws/realtime、/api/health、/api/system/status）
# 2026-08-14 补接线：原 mobile_ws 未在 stream 壳 import 链，导致
# start.py 启动的服务器缺 /ws/realtime 与 /api/health（手机端主界面连不上）
from common.L5_2_services.api.stream.server.mobile_ws import (  # noqa: F401 — routes + WS auto-register
    ws_realtime,
)

# 2026-08-24 补接线：阶段2 MVP。原 chat/status/upload/stream_chat 路由在 servers/chat.py，
# 从未在 stream 壳导入，且 chat.py 自建有独立 Flask app（孤儿路由），导致 start.py
# 启动的 Flask 7860 实例缺对话/状态/上传端点。此处 import chat 后反向桥接其路由至
# server_core 共享 app，冲突时以 stream 壳已有路由为准（L8 优雅降级）。
try:
    import common.L5_2_services.api.servers.chat as _chat_mod  # noqa: F401 — 触发孤儿 Flask 路由注册
    from common.L5_2_services.api.servers.chat_bridge import _bridge_chat_routes_to
    from common.L5_2_services.api.stream.server_core import app as _shared_app
    _added, _skipped = _bridge_chat_routes_to(_shared_app)
except Exception as _chat_err:  # noqa: BLE001 — L8 优雅降级
    import logging as _lcl_lg
    _lcl_lg.getLogger(__name__).warning(
        "chat.py 路由接入失败(可忽略非对话功能): %s", str(_chat_err)[:160])
    _added = _skipped = 0
    del _lcl_lg

# [P515] 自动分配标签：stream 共享 app 全部 HTTP 路由自动打标为任务（任务存在 → 活动层降频）。
# 安装于 L5 服务层（不改 L4 引擎层）；WS 通道（/ws/realtime）打标在 mobile_ws 消息处理处。
try:
    from common.L4_0_engines.infra.activity_task_scheduler import install_user_task_scope
    install_user_task_scope(app)
except Exception as e:
    _logger.debug("模块操作失败: %s", e)
import logging
_logger = logging.getLogger(__name__)
