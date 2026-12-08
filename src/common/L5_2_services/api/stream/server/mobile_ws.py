# -*- coding: utf-8 -*-
r"""移动端 WebSocket 通道 — /ws/realtime

客户端协议（JSON 消息）:
    → {"type": "system_status"}
    ← {"type": "system_status", "data": {...}}
    
    → {"type": "model_get_status"}
    ← {"type": "model_get_status", "data": {...}}

    → {"type": "model_get_available_models"}
    ← {"type": "model_get_available_models", "data": {"models": [...]}}

    → {"type": "ping"}
    ← {"type": "pong", "ts": 1710000000.0}   # 心跳回包（含时间戳）
"""
from __future__ import annotations

import json
import os
import time
import threading
from flask import request, jsonify

from common.L5_2_services.api.stream.server_core import app, sock, STATE, _server_logger

logger = _server_logger

_connected_clients: set = set()
_clients_lock = threading.Lock()

# 服务轻量化（参考 services/references/patterns/COMMUNICATION_PROTOCOL.md）：
#   - 心跳 30s（对齐协议建议的 30 秒心跳间隔）
#   - 连接上限：防御资源耗尽（超过返回 503 语义提示，不崩）
#   - 消息大小上限：防御超大包（>1MB 直接拒绝）
_WS_HEARTBEAT_TIMEOUT = 30          # 秒，对齐 30s 心跳协议
_MAX_CLIENTS = 32                   # 最大并发连接（轻量内存约束）
_MAX_MSG_BYTES = 1 * 1024 * 1024    # 单条消息 ≤ 1MB

# [P690-7] /ws/screen 订户治理：原先该路由无上限、无节流、无空闲回收，
# 每个连接都要独立跑 snapshot+PNG 全量编码并广播给全体订户（N 连接 → N² send），
# 且 ws.receive 在连接已断但底层不返回时会留下永久阻塞线程。
# 实测 2026-11-08 15:44 单进程线程 6779（+68/分钟），py-spy 采样 999/999 停在 ws_screen。
_MAX_SCREEN_CLIENTS = 8             # /ws/screen 订阅上限（单屏推送无需多连接）
_SCREEN_PUSH_INTERVAL = 0.2         # 秒，每连接推送节流（8 订户上限下 ≤40 次/秒）
_SCREEN_IDLE_LIMIT = 300            # 秒，无客户端上行消息即判定僵死并回收


import logging
_logger = logging.getLogger(__name__)
def _get_system_status() -> dict:
    """获取系统状态（安全降级：即使 system 为 None 也返回最小信息）"""
    try:
        from common.L5_1_system.registry import get_system
        system = get_system()
        if system is not None and hasattr(system, 'get_status'):
            st = system.get_status()
            if isinstance(st, dict):
                return st
    except Exception as e:
        logger.debug("get_system_status 异常: %s", e)
    # [P642] 即使 system=None 也返回 training_trigger 段占位
    return {
        'running': True,
        'status': 'online',
        'mode': 'api_only',
        'components': 0,
        'models_loaded': 0,
        'note': '精简API模式 - 仅设备配对与念头协议可用',
        'training_trigger': {'last_trigger': None, 'reason': None,
                             'steps': 0, 'duration_s': 0.0,
                             'data_gate': {'buffer_writes': 0, 'open': False}},
    }


def _get_model_status() -> dict:
    """获取模型状态"""
    try:
        from common.L5_1_system.registry import get_system
        system = get_system()
        if system is not None and hasattr(system, 'get_model_status'):
            return system.get_model_status()
    except Exception as e:
        _logger.debug("_get_model_status 操作失败: %s", e)
    return {'loaded': 0, 'available': 0}


def _build_response(msg: dict) -> dict:
    """根据客户端消息类型构建响应"""
    t = msg.get('type', '')
    if t == 'system_status':
        return {'type': 'system_status', 'data': _get_system_status()}
    if t == 'model_get_status':
        return {'type': 'model_get_status', 'data': _get_model_status()}
    if t == 'model_get_available_models':
        return {'type': 'model_get_available_models', 'data': {'models': []}}
    if t == 'model_get_architecture':
        return {'type': 'model_get_architecture', 'data': {'architecture': {}}}
    if t == 'model_get_info':
        return {'type': 'model_get_info', 'data': _get_model_status()}
    if t == 'model_control':
        params = msg.get('params', {})
        action = params.get('action', '')
        if action == 'list_models':
            return {'type': 'model_control', 'data': {'models': [], 'architectures': []}}
        if action == 'list_architectures':
            return {'type': 'model_control', 'data': {'architectures': []}}
        return {'type': 'model_control', 'data': {'status': 'ok', 'action': action}}
    if t == 'console_status':
        # [P452] 阶段3：手机/机器人经 WS 订阅控制台实时状态（复用 console_routes 聚合）
        try:
            from common.L5_2_services.api.stream.server.console_routes import (
                _aggregate_console_status,
            )
            return {'type': 'console_status', 'data': _aggregate_console_status()}
        except Exception as _e:  # noqa: BLE001 — 聚合失败降级
            return {'type': 'console_status', 'data': {'error': str(_e)}}
    if t == 'data_query':
        return {'type': 'data_query', 'data': {'records': 0}}
    if t == 'cognitive_analysis':
        return {'type': 'cognitive_analysis', 'data': {'result': 'not_available_in_api_mode'}}
    if t == 'learning_task':
        return {'type': 'learning_task', 'data': {'status': 'not_available_in_api_mode'}}
    if t == 'chat':
        # 对话（2026-08-15 界面重设计新增）：调 route_nl 统一对话路由
        # （内部全脑模型 → teacher → Agent → 兜底），返回回复文本
        text = str(msg.get('text') or '').strip()
        if not text:
            return {'type': 'chat', 'data': {'error': 'empty_text'}}
        try:
            from common.L5_2_services.api.servers.chat import route_nl
            # ── 阶段 2 感知延伸：手机拍照 vision_b64 → YOLO 转译 → 拼进上下文 ──
            # 手机拍照 base64 JPEG → 解码 numpy 帧 → PerceptionHUD.translate
            # （YOLO 场景标签/光线判断）→ 语义拼进对话文本（"我看到了：..."），
            # 核心据此"看见"手机所见（触发式注入，非实时流）
            vision_b64 = msg.get('vision_b64')
            perception_note = ''
            if vision_b64:
                logger.info("[WS] chat 收到感知图片 (%d chars)", len(vision_b64))
                try:
                    import base64
                    import io as _io
                    from PIL import Image
                    import numpy as np
                    raw = base64.b64decode(vision_b64)
                    img = Image.open(_io.BytesIO(raw)).convert('RGB')
                    # 降采样到感知帧规模（与 P83 摄像头帧一致，控制 YOLO 成本）
                    img.thumbnail((640, 640))
                    frame = np.array(img)
                    try:
                        from common.L4_0_engines.cognitive.perception_hud import PerceptionHud
                        hud = PerceptionHud.get_instance()
                        percep = {'vision': frame}
                        out = hud.translate(percep)
                        hint = (out.get('_hud') or {}).get('vision_hint')
                        if hint:
                            perception_note = f'（我看到了：{hint}）'
                        else:
                            # HUD 正常但未识别出具体物体（如纯色/无物体场景）→ 如实提示有图
                            perception_note = '（我发送了一张照片，但未能识别出具体物体）'
                    except Exception:  # noqa: BLE001 — HUD 不可用仅提示有图
                        perception_note = '（我发送了一张照片）'
                except Exception as _pe:  # noqa: BLE001 — 图片解析失败降级
                    perception_note = '（我发送了一张照片，但无法解析）'
            if perception_note:
                text = text + ' ' + perception_note
            result = route_nl(text)
            return {
                'type': 'chat',
                'data': {
                    'reply': result.get('text', ''),
                    'type': result.get('type', 'general'),
                    'perception': perception_note.strip('（）') or None,
                    'elapsed_ms': round((time.time() - msg.get('_ts', time.time())) * 1000, 1),
                },
            }
        except Exception as e:  # noqa: BLE001 — L8 对话失败降级提示
            logger.debug("[WS] chat 处理失败: %s", str(e)[:80])
            return {'type': 'chat', 'data': {'error': 'chat_failed', 'reply': '系统暂时无法回应，请稍后再试'}}
    if t == 'ping':
        return {'type': 'pong', 'ts': time.time()}
    return {'type': 'error', 'error': 'unknown_type: %s' % t}


# ============ REST 兜底端点 ============

@app.route('/api/system/status', methods=['GET'])
def api_system_status():
    """REST 兜底：系统状态"""
    return jsonify(_get_system_status())


@app.route('/api/model/status', methods=['GET'])
def api_model_status():
    """REST 兜底：模型状态"""
    return jsonify(_get_model_status())


@app.route('/api/health', methods=['GET'])
def api_health():
    """健康检查"""
    return jsonify({'ok': True, 'ts': time.time(), 'mode': 'tiandao-api'})


@app.route('/api/system/degradation/summary', methods=['GET'])
def api_degradation_summary():
    """降级登记汇总：总数 / 编程错误数 / 按组件计数（严格模式开关）。"""
    from common.L1_0_definitions.strict_init import degradation_registry
    return jsonify({'ok': True, 'ts': time.time(), 'data': degradation_registry.summary()})


@app.route('/api/system/degradation/snapshot', methods=['GET'])
def api_degradation_snapshot():
    """降级登记明细快照：逐条记录组件/异常类型/消息/时间/是否编程错误/堆栈。"""
    from common.L1_0_definitions.strict_init import degradation_registry
    return jsonify({'ok': True, 'ts': time.time(), 'data': degradation_registry.snapshot()})


# ============ 公网隧道（接线真实 TunnelManager）============

def _get_tunnel_manager():
    try:
        from common.L2_0_tools.communication.networking.tunnel_manager import (
            get_tunnel_manager,
        )
        return get_tunnel_manager()
    except Exception:
        return None


@app.route('/api/tunnel/status', methods=['GET'])
def api_tunnel_status():
    """公网隧道真实状态"""
    tm = _get_tunnel_manager()
    if tm is None:
        return jsonify({'ok': True, 'data': {'active': False, 'note': 'tunnel manager 不可用'}})
    return jsonify({'ok': True, 'data': tm.get_status()})


@app.route('/api/tunnel/start', methods=['POST', 'GET'])
def api_tunnel_start():
    """启动公网隧道（tool=auto/tunnelto/frp/localtunnel，默认 auto）"""
    tool = (request.args.get('tool') or 'auto').lower()
    tm = _get_tunnel_manager()
    if tm is None:
        return jsonify({'ok': False, 'error': 'tunnel manager 不可用'}), 500
    tools = tm.get_tools_available()
    available = [k for k, v in tools.items() if v]
    if tool != 'auto' and tool not in available:
        return jsonify({'ok': False, 'error': '工具 %s 不可用，可用: %s' % (tool, available)}), 400
    try:
        info = tm.start(port=7860, tool=tool)
        if info and info.public_url:
            return jsonify({
                'ok': True,
                'public_url': info.public_url,
                'tool': info.tool,
                'chat_url': info.public_url.rstrip('/') + '/chat',
                'download_url': info.public_url.rstrip('/') + '/download',
                'apk_url': info.public_url.rstrip('/') + '/api/mobile/apk',
            })
        return jsonify({'ok': False, 'error': '隧道启动失败，%s' % (info.error if info else '未知')}), 500
    except Exception as e:
        return jsonify({'ok': False, 'error': '隧道启动异常: %s' % e}), 500


@app.route('/api/tunnel/stop', methods=['POST'])
def api_tunnel_stop():
    """停止公网隧道"""
    tm = _get_tunnel_manager()
    if tm is None:
        return jsonify({'ok': False, 'error': 'tunnel manager 不可用'}), 500
    try:
        tm.stop()
        return jsonify({'ok': True, 'data': {'active': False}})
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 500


# ============ APK 公网下载 ============

_APK_CANDIDATES = [
    'client/mobile/build/app/outputs/flutter-apk/app-release.apk',
    'client/mobile/build/app/outputs/flutter-apk/app-debug.apk',
    'client/mobile/build/app/outputs/apk/release/app-release.apk',
    'client/mobile/build/app/outputs/apk/debug/app-debug.apk',
]


def _find_apk_path():
    """在项目内定位最新构建的 APK（禁止硬编码，路径配置化）"""
    try:
        from common.L2_0_tools.path.canon import path_canon
        root = path_canon.project_root
    except Exception:
        root = None
    best = None
    best_mtime = 0
    for rel in _APK_CANDIDATES:
        p = os.path.join(str(root), *rel.split('/')) if root else None
        if p and os.path.exists(p):
            mt = os.path.getmtime(p)
            if mt > best_mtime:
                best, best_mtime = p, mt
    # 兜底：遍历 build 目录查找 apk
    if best is None and root:
        build_dir = os.path.join(str(root), 'client', 'mobile', 'build')
        for dirpath, _, files in os.walk(build_dir):
            for f in files:
                if f.endswith('.apk'):
                    p = os.path.join(dirpath, f)
                    mt = os.path.getmtime(p)
                    if mt > best_mtime:
                        best, best_mtime = p, mt
    return best


@app.route('/api/mobile/apk', methods=['GET'])
def api_mobile_apk():
    """流式下载手机端 APK（供公网/局域网手机直接安装）"""
    from flask import send_file
    apk = _find_apk_path()
    if not apk:
        return jsonify({'ok': False, 'error': '未找到 APK，请先构建: flutter build apk'}), 404
    fname = os.path.basename(apk)
    return send_file(
        apk,
        mimetype='application/vnd.android.package-archive',
        as_attachment=True,
        download_name=fname,
        conditional=True,
    )


@app.route('/api/mobile/apk/info', methods=['GET'])
def api_mobile_apk_info():
    """APK 元信息（版本/大小/下载链接）"""
    apk = _find_apk_path()
    if not apk:
        return jsonify({'ok': False, 'error': '未找到 APK'}), 404
    size_mb = round(os.path.getsize(apk) / 1024 / 1024, 1)
    import time as _t
    mtime = _t.strftime('%Y-%m-%d %H:%M', _t.localtime(os.path.getmtime(apk)))
    return jsonify({
        'ok': True,
        'file_name': os.path.basename(apk),
        'size_mb': size_mb,
        'built_at': mtime,
        'download_url': request.host_url.rstrip('/') + '/api/mobile/apk',
    })


# ============ WebSocket 通道 ============

if sock is not None:
    @sock.route('/ws/realtime')
    def ws_realtime(ws):
        """移动端实时 WebSocket 通道"""
        peer = request.remote_addr or 'unknown'
        with _clients_lock:
            if len(_connected_clients) >= _MAX_CLIENTS:
                logger.warning("[WS] 连接上限 %d 已满，拒绝 %s", _MAX_CLIENTS, peer)
                try:
                    ws.send(json.dumps({'type': 'error',
                                        'error': 'too_many_clients',
                                        'max_clients': _MAX_CLIENTS}))
                except Exception as e:
                    _logger.debug("ws_realtime 操作失败: %s", e)
                return
            _connected_clients.add(ws)
        logger.info("[WS] 客户端连接: %s  当前=%d", peer, len(_connected_clients))

        # 先发送一个欢迎包
        try:
            ws.send(json.dumps({
                'type': 'system_status',
                'data': _get_system_status(),
            }, ensure_ascii=False))
        except Exception as e:
            _logger.debug("ws_realtime 操作失败: %s", e)

        try:
            while True:
                raw = ws.receive(timeout=_WS_HEARTBEAT_TIMEOUT)
                if raw is None:
                    break
                if raw and len(raw) > _MAX_MSG_BYTES:
                    try:
                        ws.send(json.dumps({'type': 'error',
                                            'error': 'message_too_large'}))
                    except Exception:
                        break
                    continue
                try:
                    msg = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    try:
                        ws.send(json.dumps({'type': 'error', 'error': 'invalid_json'}))
                    except Exception:
                        break
                    continue

                # [P515] WS 会话-消息分层：连接=会话（活动，不注册）；每条用户消息=任务
                # （source=user），消息处理完自动闭环释放——任务存在期间活动层降频让资源。
                from common.L4_0_engines.infra.activity_task_scheduler import task_scope
                with task_scope(source="user", name=f"ws:{msg.get('type', 'msg')}"):
                    resp = _build_response(msg)
                try:
                    ws.send(json.dumps(resp, ensure_ascii=False))
                except Exception:
                    break
        except Exception as e:
            logger.debug("[WS] 连接异常 %s: %s", peer, e)
        finally:
            with _clients_lock:
                _connected_clients.discard(ws)
            logger.info("[WS] 客户端断开: %s  剩余=%d", peer, len(_connected_clients))

    @sock.route('/ws/screen')
    def ws_screen(ws):
        """虚拟屏第一视角 WebSocket 通道 — 周期性推送快照帧

        协议（对齐前端 chat.html/hud_monitor.html/workstation.html）：
            ← {"type":"screen","actual_base64":"...","canvas_stats":{...}}
        [P494 补] 原 /ws/screen 从未注册（只有打印文案），前端 WebSocket 握手 400；
        本路由复用 _push_screen_update 广播虚拟屏快照，客户端连上即持续收到帧。
        """
        from common.L4_0_engines.api.core_modules.stream_server_handlers import (
            _push_screen_update, _ensure_virtual_screen,
        )

        peer = request.remote_addr or 'unknown'
        try:
            _ensure_virtual_screen()
        except Exception as e:
            _logger.debug("ws_screen 操作失败: %s", e)
        with STATE["screen_lock"]:
            # [P690-7] 订阅上限：超限直接拒连，避免僵尸订户无限堆积
            if len(STATE["screen_subscribers"]) >= _MAX_SCREEN_CLIENTS:
                logger.warning("[WS-screen] 订阅上限 %d 已满，拒绝 %s",
                               _MAX_SCREEN_CLIENTS, peer)
                try:
                    ws.send(json.dumps({'type': 'error',
                                        'error': 'too_many_screen_clients',
                                        'max_clients': _MAX_SCREEN_CLIENTS}))
                except Exception as e:
                    _logger.debug("ws_screen 操作失败: %s", e)
                return
            STATE["screen_subscribers"].append(ws)
        logger.info("[WS-screen] 客户端连接: %s  订阅数=%d", peer, len(STATE["screen_subscribers"]))
        _idle = 0
        _last_push = 0.0
        try:
            while True:
                try:
                    _now = time.monotonic()
                    if _now - _last_push >= _SCREEN_PUSH_INTERVAL:
                        _push_screen_update()
                        _last_push = _now
                except Exception as _e:
                    logger.debug("[WS-screen] 推送失败: %s", _e)
                try:
                    _raw = ws.receive(timeout=1.0)  # 检测连接存活（超时返回 None）
                except Exception:
                    break  # 连接断开
                # [P690-7] 空闲回收：连接已断但底层 receive 不返回时在此收敛
                if _raw is None:
                    _idle += 1
                    if _idle >= _SCREEN_IDLE_LIMIT:
                        logger.info("[WS-screen] 空闲回收: %s (idle=%ds)", peer, _idle)
                        break
                else:
                    _idle = 0
        finally:
            with STATE["screen_lock"]:
                if ws in STATE["screen_subscribers"]:
                    STATE["screen_subscribers"].remove(ws)
            logger.info("[WS-screen] 客户端断开: %s", peer)

    @sock.route('/ws/perception')
    def ws_perception(ws):
        """三模态自主感知推送通道 — 服务端主动推送最新感知事件。

        协议（← 服务端推送）：
            {"type":"perception","ts":...,"tick":...,
             "vision":{"detections":[...],"count":N},
             "audio":{"rms":...,"level":...} 或 null,
             "text":"看到...，周围较安静。"}
        数据源：AutonomousPerceptionLoop.get_last_event()（后台感知线程持续更新）。
        """
        peer = request.remote_addr or 'unknown'
        logger.info("[WS-perception] 客户端连接: %s", peer)
        _idle = 0
        _last_tick = -1
        try:
            while True:
                try:
                    from common.L5_2_services.perception.autonomous_perception_loop import (
                        AutonomousPerceptionLoop,
                    )
                    loop = AutonomousPerceptionLoop.get_instance()
                    event = loop.get_last_event() if loop is not None else None
                    if event and event.get("tick") != _last_tick:
                        ws.send(json.dumps(event, ensure_ascii=False))
                        _last_tick = event.get("tick")
                        _idle = 0
                except Exception as _e:  # noqa: BLE001
                    logger.debug("[WS-perception] 推送失败: %s", _e)
                try:
                    _raw = ws.receive(timeout=1.0)  # 检测连接存活
                except Exception:
                    break  # 连接断开
                if _raw is None:
                    _idle += 1
                    if _idle >= 30:
                        logger.info("[WS-perception] 空闲回收: %s", peer)
                        break
                else:
                    _idle = 0
        finally:
            logger.info("[WS-perception] 客户端断开: %s", peer)
