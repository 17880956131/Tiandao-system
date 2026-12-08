# -*- coding: utf-8 -*-
r"""精简启动 — 只启 Flask API + UDP 服务发现，跳过全脑编排器初始化
用途：快速验证念头协议/pair_code 端点、手机配对联调
"""
from __future__ import annotations
import os, sys, threading, time, logging, json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
sys.path.insert(0, PROJECT_ROOT)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("tiandao.api_only")

# 1) 先 import 路由壳 → 注册全部 56 路由(含 thoughts)
log.info("⏳ 加载 Flask 路由(含 thoughts/device API)...")
import common.L5_2_services.api.servers.stream  # noqa: F401 — side-effect

# 2) 取 Flask app 实例
from common.L5_2_services.api.stream.server_core import app  # noqa: E402

# 3) 启动服务发现 (UDP 广播应答，供手机端自动发现)
_discovery_t = None
try:
    from common.L5_2_services.api.stream.server.server_discovery import (
        start_discovery,
    )
    _discovery_t = start_discovery(http_port=7860)
    if _discovery_t:
        log.info("✅ UDP 服务发现已启动 (端口 7861)")
except Exception as e:
    log.warning("⚠️ UDP 服务发现启动失败(L8降级): %s", e)

# 4) 加载 WebSocket 通道与 REST 兜底端点（flask-sock 已安装则生效）
log.info("⏳ 加载 WebSocket /ws/realtime + REST 兜底端点...")
_ws_ok = False
try:
    import common.L5_2_services.api.stream.server.mobile_ws  # noqa: F401
    _ws_ok = True
    log.info("✅ WebSocket 通道就绪: /ws/realtime")
except Exception as e:
    log.warning("⚠️ WebSocket 通道加载失败(L8降级): %s", e)

# 5) 自检：关键端点
rules = sorted({r.rule for r in app.url_map.iter_rules()})
key = [r for r in rules if "pair" in r or "thought" in r or "workstation" in r
       or "discover" in r or "system/status" in r or "health" in r]
log.info("✅ Flask 路由就绪: 总数=%d  关键端点=%s", len(rules), key)

# [GATE] 接线命中计数 + 落 url_map 运行期快照（启动空计数，退出刷新；失败仅降级）
try:
    from common.L5_2_services.api.servers.chat_helpers import (
        wire_gate_url_map_evidence)
    wire_gate_url_map_evidence(app, "stream_core")
except Exception as _snap_err:
    log.warning("⚠️ url_map 快照写出跳过: %s", _snap_err)

# 6) 用 test_client 快速自测
try:
    with app.test_client() as c:
        # user/register 自测（账号体系，无配对码）
        r = c.post("/api/user/register", json={
            "username": "__self_check__",
            "password": "test1234",
            "nickname": "自检",
        })
        j = r.get_json(silent=True)
        if r.status_code == 200 and j and j.get("ok"):
            log.info("✅ 自测 user/register: 200  token=%s...", str(j.get("token", ""))[:8])
        else:
            log.warning("⚠️ 自测 user/register: status=%s  body=%s",
                        r.status_code, (j or r.get_data(as_text=True)[:200]))
        # system/status 自测
        r2 = c.get("/api/system/status")
        j2 = r2.get_json(silent=True)
        log.info("✅ 自测 system/status: status=%s  ok=%s  running=%s",
                 r2.status_code, j2.get("running"), j2.get("status"))
        # health 自测
        r3 = c.get("/api/health")
        j3 = r3.get_json(silent=True)
        log.info("✅ 自测 health: status=%s  %s", r3.status_code, j3)
except Exception as e:
    log.warning("⚠️ 自测异常: %s", e)

# 6) 启 Flask (阻塞主线程)
PORT = 7860
log.info("🚀 Flask 服务启动 http://0.0.0.0:%d  (Ctrl+C 退出)", PORT)
try:
    app.run(host="0.0.0.0", port=PORT, debug=False, use_reloader=False, threaded=True)
except KeyboardInterrupt:
    log.info("⏹️ 已退出")
