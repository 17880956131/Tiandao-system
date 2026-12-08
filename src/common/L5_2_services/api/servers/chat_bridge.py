# -*- coding: utf-8 -*-
"""
Chat 路由桥接与隧道 — P168 代码长度治理提取

从 chat.py 提取：
  - _bridge_stream_routes / _bridge_chat_routes_to
  - _auto_start_tunnel / _tunnel_worker / _serve
"""
from __future__ import annotations

import logging
import threading

from common.L5_2_services.api.servers.chat import (
    app, CHAT_PORT, CHAT_HOST, _ports_cfg)

logger = logging.getLogger("ChatServer")


def _bridge_stream_routes() -> int:
    # 显式 import 触发 @app.route 注册副作用（thoughts/user_api/dashboard）
    import common.L5_2_services.api.stream.server.thoughts  # noqa: F401
    import common.L5_2_services.api.stream.server.dashboard  # noqa: F401
    import common.L5_2_services.api.stream.server.user_api   # noqa: F401
    from common.L5_2_services.api.stream.server_core import app as _stream_app

    _own_paths = {r.rule for r in app.url_map.iter_rules()}
    _own_eps = {r.endpoint for r in app.url_map.iter_rules()}
    _added = _skipped = 0
    for rule in sorted(_stream_app.url_map.iter_rules(), key=lambda r: r.rule):
        path = rule.rule
        if path.startswith('/static'):
            continue
        if path in _own_paths or rule.endpoint in _own_eps:
            # 本 app 已有等价路由/同名 endpoint → 以本 app 为准，不覆盖（L8 降级）
            _skipped += 1
            continue
        vf = _stream_app.view_functions.get(rule.endpoint)
        if vf is None:
            _skipped += 1
            continue
        methods = [m for m in rule.methods if m not in ('HEAD', 'OPTIONS')] or ['GET']
        app.add_url_rule(path, rule.endpoint, vf, methods=methods)
        _added += 1
    return _added


# ═══════════════════════════════════════════
# 阶段2 MVP 接线：把本 chat 孤儿 Flask 的路由（chat/status/upload/wholebrain 等）
# 桥接至 stream 壳共享 Flask 实例（server_core.app），确保 start.py 启动的
# 7860 端口统一出口能访问对话/探测/上传端点。
# 冲突策略：目标 app 已有的 rule/path 或 endpoint → 保留目标端（以 stream 壳为准，L8 降级）
# ═══════════════════════════════════════════
def _bridge_chat_routes_to(target_app) -> tuple:
    """将 chat.py 本地 app 的全部路由复制到 target_app。返回 (added, skipped)。"""
    from typing import Set
    target_paths: Set[str] = set()
    target_eps: Set[str] = set()
    _map = getattr(target_app, "url_map", None)
    if _map is not None:
        for r in _map.iter_rules():
            target_paths.add(r.rule)
            target_eps.add(r.endpoint)
    added = skipped = 0
    for rule in sorted(app.url_map.iter_rules(), key=lambda r: r.rule):
        path = rule.rule
        if path.startswith('/static'):
            continue
        if path in target_paths or rule.endpoint in target_eps:
            skipped += 1
            continue
        vf = app.view_functions.get(rule.endpoint)
        if vf is None:
            skipped += 1
            continue
        methods = [m for m in rule.methods if m not in ('HEAD', 'OPTIONS')] or ['GET']
        target_app.add_url_rule(path, rule.endpoint, vf, methods=methods)
        added += 1
    return added, skipped


# ═══════════════════════════════════════════
# 整体装配：服务启动自动启用公网隧道（无人值守，手机在外可连）
# ═══════════════════════════════════════════
# [2026-08-22 公网蜂窝专项] 用户"人不在电脑旁、用手机远程连"的场景：
#   配置 security.yaml tunnel.enabled=true → 服务启动即自动起公网隧道
#   （默认端口 5050 对齐手机网关协议），公网 URL 自动登记
#   data/states/server_runtime.json（/api/discover 读取下发）。
#   后台线程执行（TunnelManager 每工具最长等 20s，不阻塞 HTTP 启动）。
#   L8：隧道工具缺失/启动失败 → 告警降级，服务照常（手机走局域网不受影响）。
def _auto_start_tunnel() -> None:
    try:
        from common.L2_0_tools.communication.networking.tunnel_manager import (
            _load_tunnel_config)
        cfg = _load_tunnel_config()
        if not cfg.get("enabled"):
            print("[天道后端] 公网隧道未启用（security.yaml tunnel.enabled=false，手机仅局域网可连）")
            return
        _t = threading.Thread(target=_tunnel_worker, daemon=True,
                              name="auto_tunnel")
        _t.start()
    except Exception as _e:  # noqa: BLE001 — L8 不影响主服务
        print(f"[天道后端] 公网隧道自动启用调度失败（L8 不影响主服务）: {_e}")


def _tunnel_worker() -> None:
    try:
        from common.L2_0_tools.communication.networking.tunnel_manager import (
            TunnelManager)
        tm = TunnelManager.get_instance()
        info = tm.start()  # 默认端口/工具从 security.yaml tunnel 段读取
        if info and getattr(info, "public_url", ""):
            print(f"[天道后端] 公网隧道已启用: {info.public_url}（手机外网可连，控制走 HTTP 协议）")
        else:
            print(f"[天道后端] 公网隧道启动未就绪（L8 降级）: "
                  f"{getattr(info, 'error', '无可用隧道工具')}")
    except Exception as _e:  # noqa: BLE001 — L8
        print(f"[天道后端] 公网隧道自动启用失败（L8 不影响主服务）: {_e}")


def main() -> None:
    # 从配置读取 sync / sensor 端口（与各服务自身读取同一份 server_ports.yaml）
    _sync_cfg = _ports_cfg.get("sync_server", {})
    _sensor_cfg = _ports_cfg.get("sensor_server", {})
    SYNC_HOST = _sync_cfg.get("host", "0.0.0.0")
    SYNC_PORT = _sync_cfg.get("port", 5051)
    SENSOR_HOST = _sensor_cfg.get("host", "0.0.0.0")
    SENSOR_PORT = _sensor_cfg.get("port", 5052)

    # 启动双端互通同步服务
    from common.L5_2_services.api.servers.sync import run_in_thread as run_sync
    sync_thread = run_sync()
    print(f"[天道后端] 双端互通 ws://{SYNC_HOST}:{SYNC_PORT}")

    # 启动传感器服务
    from common.L5_2_services.api.servers.sensor import run_in_thread as run_sensor
    sensor_thread = run_sensor()
    print(f"[天道后端] 传感器服务 ws://{SENSOR_HOST}:{SENSOR_PORT}")

    # 启动局域网自动发现（UDP 7861 监听，手机端"自动扫描对接"）
    # 2026-08-21：手机端启动自动扫描局域网 TIANDAO_DISCOVER → 本监听回包
    # local_ip/http_port → 手机自动接入（免 adb reverse / 免公网隧道）
    try:
        from common.L5_2_services.api.stream.server.server_discovery import (
            start_discovery,
        )
        start_discovery(http_port=CHAT_PORT)
        print(f"[天道后端] 局域网自动发现 UDP 7861 已启动（手机自动扫描对接）")
    except Exception as _de:
        print(f"[天道后端] 局域网自动发现启动失败（L8 不影响主服务）: {_de}")

    # 整体装配：桥接 stream 专属路由到本 app（统一 5050 出口）
    # 放在 HTTP 启动前 → 手机端协议/智能体三件套/认知状态全部在线
    try:
        _bridged = _bridge_stream_routes()
        print(f"[天道后端] 桥接 stream 专属路由 {_bridged} 条（统一 5050 出口）")
    except Exception as _be:
        print(f"[天道后端] 路由桥接失败（L8 不影响主服务）: {_be}")

    # 按 launch_gate 配置接线命中计数 + url_map 快照（启动空计数，退出刷新）；未配置即 no-op
    try:
        from common.L5_2_services.api.servers.chat_helpers import (
            wire_gate_url_map_evidence)
        wire_gate_url_map_evidence(app, "chat_app")
    except Exception as _se:  # noqa: BLE001 — L8: 快照失败不影响主服务
        print(f"[天道后端] url_map 快照生成跳过（L8 不影响主服务）: {_se}")

    # 整体装配：服务启动自动启用公网隧道（配置驱动 tunnel.enabled=true 时生效）
    # 后台线程执行，不阻塞 HTTP 启动；失败 L8 降级不影响主服务
    try:
        _auto_start_tunnel()
    except Exception as _te:  # noqa: BLE001 — L8
        print(f"[天道后端] 自动隧道调度异常（L8 不影响主服务）: {_te}")

    print("[天道后端] 启动 HTTP 服务器...")

    def _serve(app_local):
        """生产 WSGI：优先 waitress（有界线程池 + 空闲连接超时回收，防连接堆积僵死）。

        历史教训：werkzeug dev server 在 Windows 下被高频 keep-alive 轮询/残留连接
        打爆 accept 队列后整个 5050 僵死（curl 超时但进程存活）。waitress 的
        channel_timeout 会自动回收空闲连接、connection_limit 限制并发，根治该问题。
        """
        try:
            from waitress import serve as wserve
        except ImportError:
            wserve = None
        if wserve is not None:
            print("[天道后端] HTTP 服务器 = waitress (生产 WSGI, 线程池16, 空闲连接30s回收)")
            wserve(
                app_local,
                host=CHAT_HOST,
                port=CHAT_PORT,
                threads=16,
                channel_timeout=30,
                connection_limit=200,
            )
            return
        print("[天道后端] waitress 不可用，回退 werkzeug dev server (threaded)")
        app_local.run(host=CHAT_HOST, port=CHAT_PORT, debug=False, threaded=True)

    _serve(app)


if __name__ == "__main__":
    main()

