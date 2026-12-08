# -*- coding: utf-8 -*-
from __future__ import annotations
"""dashboard_extended — 实时学习 + 下载页路由（P168 拆分自 dashboard.py）

定位：从 dashboard.py 拆出的"实时学习服务"与"下载/安装页"路由组。
遵循本项目既有路由多模块模式（dashboard_api_manager / console_routes）：
  本模块自身从 stream_server_core import app 并在 import 时注册 @app.route，
  dashboard.py 在顶部 import 本模块完成路由装载；本模块不反向 import
  dashboard（避免循环依赖）。
"""
import json
import logging
import threading
import time

import numpy as np

from flask import Response, jsonify, request, send_from_directory

from common.L4_0_engines.api.core_modules.stream_server_core import app, STATE, _start_time
from common.L1_0_definitions.brand import get_logger
from common.L5_2_services.api.stream.server.dashboard_runtime import read_runtime_status

logger = get_logger("dashboard_extended")

_realtime_learning_service = None


def _current_git_head() -> str:
    """当前工作区 HEAD（最新提交）；失败 → unknown（git rev-parse 极快，ping 轮询可承受）"""
    try:
        import subprocess
        from common.L5_2_services.api.stream.server.dashboard_runtime import _find_project_root
        root = _find_project_root()
        if not root:
            return "unknown"
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                           cwd=root, capture_output=True, text=True, timeout=5)
        return (r.stdout or "").strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _get_realtime_learning_service():
    """获取实时学习服务单例"""
    global _realtime_learning_service
    if _realtime_learning_service is None:
        try:
            from common.L5_2_services.realtime_learning.service import RealtimeLearningService
            _realtime_learning_service = RealtimeLearningService()
        except Exception as e:
            logger.error("加载 RealtimeLearningService 失败: %s", e)
            raise
    return _realtime_learning_service


@app.route('/api/realtime/start', methods=['POST'])
def realtime_learning_start():
    """启动实时学习服务

    Returns:
        {"ok": bool, "camera_mode": str, "message": str}
    """
    try:
        service = _get_realtime_learning_service()
        ok = service.start()
        if ok:
            status = service.get_status()
            return jsonify({
                "ok": True,
                "camera_mode": status.get("camera_mode", "unknown"),
                "message": "实时学习服务已启动，后台线程正在持续采集和学习"
            })
        else:
            return jsonify({
                "ok": False,
                "message": "启动失败，请检查摄像头连接"
            })
    except Exception as e:
        logger.error("启动实时学习服务失败: %s", e)
        return jsonify({"ok": False, "message": str(e)}), 500


@app.route('/api/realtime/stop', methods=['POST'])
def realtime_learning_stop():
    """停止实时学习服务

    Returns:
        {"ok": bool, "message": str}
    """
    try:
        service = _get_realtime_learning_service()
        service.stop()
        return jsonify({"ok": True, "message": "实时学习服务已停止"})
    except Exception as e:
        logger.error("停止实时学习服务失败: %s", e)
        return jsonify({"ok": False, "message": str(e)}), 500


@app.route('/api/realtime/status', methods=['GET'])
def realtime_learning_status():
    """获取实时学习服务状态

    Returns:
        {
            "running": bool,
            "steps": int,
            "total_loss": float,
            "concept_text": str,
            "camera_mode": str,
            "fps": float,
            ...
        }
    """
    try:
        service = _get_realtime_learning_service()
        status = service.get_status()
        return jsonify({"ok": True, "data": status})
    except Exception as e:
        logger.error("获取实时学习状态失败: %s", e)
        return jsonify({"ok": False, "message": str(e)}), 500


@app.route('/api/realtime/inference', methods=['POST'])
def realtime_learning_inference():
    """实时学习推理接口：输入图像 → 输出概念文本

    Request:
        {
            "image": str,  # Base64编码的图像数据
            "format": str  # 图像格式 (jpg/png)
        }

    Returns:
        {
            "ok": bool,
            "concept_text": str,
            "similarity": float,
            "temporal_similarity": float,
            "loss": float,
            "steps": int,
            "camera_mode": str
        }
    """
    try:
        import base64
        import cv2

        data = request.get_json(silent=True) or {}
        image_b64 = data.get("image")

        if not image_b64:
            return jsonify({"ok": False, "message": "缺少图像数据"}), 400

        # 解码Base64图像
        try:
            image_bytes = base64.b64decode(image_b64)
            nparr = np.frombuffer(image_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is None:
                return jsonify({"ok": False, "message": "图像解码失败"}), 400
        except Exception as e:
            return jsonify({"ok": False, "message": f"图像处理失败: {e}"}), 400

        # 执行推理
        service = _get_realtime_learning_service()
        result = service.inference(frame)

        if "error" in result:
            return jsonify({"ok": False, "message": result["error"]}), 500

        return jsonify({
            "ok": True,
            "data": result
        })

    except Exception as e:
        logger.error("实时学习推理失败: %s", e)
        return jsonify({"ok": False, "message": str(e)}), 500


@app.route('/download')
def download_page():
    return '''<!DOCTYPE html><html lang=zh><head><meta charset=UTF-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>安装天道 · 手机端</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,PingFang SC,Microsoft YaHei,sans-serif;background:#0d0d1a;color:#e8e8f8;min-height:100dvh;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:20px;text-align:center}
.icon{font-size:64px;margin-bottom:16px;width:80px;height:80px;border-radius:20px;background:linear-gradient(135deg,#7c5cfc,#5a3fcc);display:flex;align-items:center;justify-content:center;font-size:40px;font-weight:700;color:#fff;box-shadow:0 8px 32px rgba(124,92,252,0.4);margin:0 auto 20px}
h1{font-size:24px;margin-bottom:8px;letter-spacing:2px}
.sub{color:#8888b8;font-size:13px;margin-bottom:32px;line-height:1.6}
.card{background:#141428;border:1px solid rgba(124,92,252,0.12);border-radius:16px;padding:20px;margin-bottom:16px;width:100%;max-width:360px;text-align:left}
.card h2{font-size:15px;margin-bottom:10px;display:flex;align-items:center;gap:8px}
.card p{font-size:12px;color:#8888b8;line-height:1.6}
.card ol{padding-left:20px;font-size:13px;color:#8888b8;line-height:2}
.btn{display:block;width:100%;max-width:360px;padding:14px;border-radius:14px;border:none;font-size:15px;font-weight:600;cursor:pointer;text-align:center;text-decoration:none;margin-bottom:12px;transition:all .2s}
.btn-primary{background:linear-gradient(135deg,#7c5cfc,#5a3fcc);color:#fff;box-shadow:0 4px 16px rgba(124,92,252,0.3)}
.btn-primary:active{transform:scale(.97)}
.btn-outline{background:transparent;border:1px solid rgba(124,92,252,0.2);color:#7c5cfc}
.footer{margin-top:40px;font-size:10px;color:#555580}
@media(prefers-color-scheme:light){body{background:#f5f5ff;color:#1a1a2e}.card{background:#fff;border-color:#e0e0f0}.sub,.card p,.card ol{color:#666}}
</style></head><body>
<div class=icon>天</div>
<h1>天道系统</h1>
<p class=sub>具身认知 · 多模态AI<br>手机端 · 无需应用商店</p>
<div class=card>
<h2>📲 Chrome / Edge 安装</h2>
<ol><li>打开 <b>/chat</b> 页面</li><li>等待3秒，底部弹出安装横幅</li><li>点击 <b>"安装"</b></li><li>或点右上角 ⋮ → 添加到主屏幕</li></ol>
</div>
<div class=card>
<h2>🌐 外网访问</h2>
<p style=margin-bottom:6px><b>localtunnel</b> (国际线): 零配置, 外网可访问, 延迟~200ms</p>
<p style=margin-bottom:6px><b>frp 国内穿透</b>: 低延迟~30ms, 需注册 frp 服务商</p>
<p style=color:#4ade80>已下载 frpc.exe (15MB), 配置环境变量即可:</p>
<p style=font-family:monospace;font-size:11px;background:rgba(0,0,0,.3);padding:8px;border-radius:6px;margin-top:4px;word-break:break-all;line-height:1.8">
set TIANDAO_FRP_ADDR=你的frp服务器:7000<br>
set TIANDAO_FRP_TOKEN=你的token<br>
然后访问 /api/tunnel/start?tool=frp
</p>
</div>
<div class=card>
<h2>🍎 Safari 安装</h2>
<ol><li>打开 <b>/chat</b> 页面</li><li>点底部分享按钮 ↑</li><li>滑动找到 "添加到主屏幕"</li><li>命名后点添加</li></ol>
</div>
<div class=card>
<h2>📱 原生 App (APK) 安装</h2>
<p style=margin-bottom:6px>天道移动端原生 App，注册/登录账号即可接入核心意识（无需配对码）</p>
<p id=apk-info style=font-size:11px;color:#8888b8>加载中...</p>
</div>
<a class="btn btn-primary" href="/api/mobile/apk" id=apk-btn>⬇ 下载 APK 安装包</a>
<a class="btn btn-primary" href="/chat">打开天道聊天</a>
<a class="btn btn-outline" href="/workstation">桌面版工作间</a>
<p class=footer>天道系统 v0.1 · 仅限局域网使用</p>
<script>
fetch('/api/mobile/apk/info').then(r=>r.json()).then(d=>{
  if(d.ok){var p=document.getElementById('apk-info');p.innerHTML='📦 '+d.file_name+' · '+d.size_mb+'MB · 构建于 '+d.built_at;}
}).catch(function(){});
fetch('/api/tunnel/status').then(r=>r.json()).then(d=>{
  if(d.data&&d.data.active){
    var p=document.querySelector('.footer');
    p.innerHTML='🌍 公网已通 · <a href="'+d.data.chat_url+'" style="color:#4ade80">'+d.data.public_url+'/chat</a>';
  }
}).catch(function(){});
</script></body></html>'''


@app.route('/api/mobile/install')
def mobile_install_guide():
    return jsonify({
        "status": "ok",
        "data": {
            "pwa": {
                "name": "天道系统",
                "url": request.host_url.rstrip("/") + "/chat",
                "install_chrome": "Chrome打开 → 菜单⋮ → 添加到主屏幕",
                "install_safari": "Safari打开 → 分享按钮 → 添加到主屏幕",
            },
            "chat_url": request.host_url.rstrip("/") + "/chat",
            "workstation_url": request.host_url.rstrip("/") + "/workstation",
        },
    })


@app.route('/api/system/ping')
def system_ping():
    """前端在线检测 — 返回全脑/语义向量库/虚拟屏/闭环就绪状态 + uptime

    对齐 client/web/workstation.html 判据（拆自 dashboard.py，避超 1000 行硬约束）：
      - _checkReady(): d.model_ready || d.brain_ready || d.loop_ready
      - 状态栏轮询:     d.ws_ready / d.vs_ready / d.loop_ready / d.uptime

    [P1026] vs_ready 语义升级：原判据 = "virtual_screen 已装配"（P1024），
    与"语义检索可用"无关。现改为读 `KnowledgeVectorStore` 真实就绪状态
    （索引真实加载 + 探针查询真实命中）；旧语义拆到 `virtual_screen_ready`。
    """
    # [P1024 认知闭环懒装配] _ensure_virtual_screen 只在 chat/desktop 路由按需调用，
    #   启动后未进入那些路由时 STATE["cognitive_loop"] 恒 None → loop_ready 恒 False。
    #   在 ping（状态查询入口）里兜底装配一次，让"闭环就绪"反映真实可装配状态。
    try:
        from common.L4_0_engines.cognitive.streaming.stream.server.handlers import (
            _ensure_virtual_screen)
        _ensure_virtual_screen()
    except Exception as e:
        logger.debug("system_ping 操作失败: %s", e)
    vs = STATE.get("virtual_screen")
    loop = STATE.get("cognitive_loop")
    orch = STATE.get("_orchestrator")
    # [P1024] brain_ready 兜底：真实训练引擎存在即可视为"脑可用"（与 /api/brain/status 同源）
    # [P1038-R4] 只读探查单例，禁止在 ping 探测路径越期触发 trainer 构造（P907 后置语义）；
    #   未构造时保持 None、brain_ready=False，构造唯一入口为协调器准入激活。
    if orch is None:
        try:
            from whole_brain.training import peek_whole_brain_trainer
            _eng = peek_whole_brain_trainer()
            if _eng is not None:
                orch = _eng
        except Exception as e:
            logger.debug("system_ping 操作失败: %s", e)
    brain_ready = orch is not None
    virtual_screen_ready = bool(vs is not None)
    # [P1026] 语义向量库真实就绪（懒加载：首次 ping 触发真实加载/构建，失败不阻断）
    # [P1038-S33] ping 不再在请求线程内同步等待装配：预热开关开启时由后台守护
    # 线程构建，ping 只读当前阶段（building/ready/failed），构建中返回 200 +
    # 显式 Building 字段；开关关闭回退首次访问同步懒加载的旧口径。
    vs_ready = False
    vs_brief = {"ready": False, "phase": "not_loaded", "reason": "not_loaded"}
    try:
        from common.L4_0_engines.knowledge.vector_store import (
            get_store_state, is_prewarm_enabled, prewarm_knowledge_vector_store)
        if is_prewarm_enabled():
            prewarm_knowledge_vector_store()
            state = get_store_state()
            phase = state.get("phase", "not_started")
            _st = state.get("status") or {}
        else:
            from common.L4_0_engines.knowledge.vector_store import (
                get_knowledge_vector_store)
            _store = get_knowledge_vector_store()
            _st = _store.status()
            phase = "ready" if _st.get("ready") else "failed"
        vs_ready = bool(_st.get("ready"))
        vs_brief = {
            "ready": vs_ready,
            "phase": phase,
            "docs": _st.get("docs", 0),
            "dim": _st.get("dim", 0),
            "method": _st.get("method", ""),
            "probe_hits": (_st.get("probe") or {}).get("hits", 0),
            "loaded_from_disk": _st.get("loaded_from_disk", False),
            "reason": _st.get("reason", ""),
        }
    except Exception as _e:  # noqa: BLE001 — L8：向量库不可用不阻断 ping
        vs_brief = {"ready": False, "phase": "failed",
                    "reason": f"{type(_e).__name__}: {_e}"}
    _rt = read_runtime_status()
    return jsonify({
        "ok": True,
        "time": time.time(),
        "uptime": time.time() - _start_time,
        "ws_ready": True,
        "vs_ready": bool(vs_ready),                    # [P1026] 语义向量库真可用
        # [P1038-S33] phase: not_started/building/ready/failed
        "vs_phase": str(vs_brief.get("phase", "")),
        "virtual_screen_ready": virtual_screen_ready,  # P1024 旧语义（向后兼容）
        "vector_store": vs_brief,
        "loop_ready": bool(loop is not None),
        "brain_ready": bool(brain_ready),
        "model_ready": bool(brain_ready and virtual_screen_ready),
        # [P562-版本可见化] 运行代码提交与启动时间（对照 git HEAD 识别旧进程；
        #   前端显示"运行版本 vs 最新提交"，治修复后仍复发的认知盲区）
        "code_commit": _rt.get("code_commit", "unknown"),
        "git_head": _current_git_head(),
        "started_at": _rt.get("started_at", ""),
    })


@app.route('/worlds/<path:filename>')
def worlds_static(filename):
    """[P494e] 托管 data/worlds/ 下的 3D 世界资产（image-blaster 产出等）

    workstation.html 右侧"3D世界"模式 iframe 指向 /worlds/current/index.html。
    以后跑 image-blaster 把产出覆盖到 data/worlds/current/ 即可，无需改代码。
    """
    from common.L5_0_core.path_canon import path_canon
    worlds_dir = path_canon.canonicalize("data/worlds")
    return send_from_directory(worlds_dir, filename)


@app.route('/api/world/open_notepad', methods=['POST'])
def world_open_notepad():
    """[P499 P2] 演示 tool：真的弹开 Windows 记事本"""
    try:
        import os
        os.startfile('notepad.exe')  # noqa: S606
        return jsonify({"ok": True, "message": "notepad opened"})
    except Exception as e:
        logger.error("open_notepad 失败: %s", e)
        return jsonify({"ok": False, "message": str(e)}), 500


@app.route('/api/world/open_browser', methods=['POST'])
def world_open_browser():
    """[P499 P2] 真打开默认浏览器"""
    try:
        import os
        os.startfile('https://www.bing.com')  # noqa: S606
        return jsonify({"ok": True, "message": "browser opened"})
    except Exception as e:
        logger.error("open_browser 失败: %s", e)
        return jsonify({"ok": False, "message": str(e)}), 500


@app.route('/api/world/open_calc', methods=['POST'])
def world_open_calc():
    """[P499 P2] 真打开计算器"""
    try:
        import os
        os.startfile('calc.exe')  # noqa: S606
        return jsonify({"ok": True, "message": "calc opened"})
    except Exception as e:
        logger.error("open_calc 失败: %s", e)
        return jsonify({"ok": False, "message": str(e)}), 500


@app.route('/api/world/clean_temp', methods=['POST'])
def world_clean_temp():
    """[P499 P2] 真清 %TEMP% 里的 .tmp/.log 旧文件（安全版：跳过占用中的）

    返回删除了多少 MB。
    """
    import os
    import tempfile
    import time
    temp_dir = tempfile.gettempdir()
    freed = 0
    deleted = 0
    skipped = 0
    cutoff = time.time() - 86400 * 1  # 只删 1 天前的
    try:
        for name in os.listdir(temp_dir):
            p = os.path.join(temp_dir, name)
            try:
                if not os.path.isfile(p):
                    continue
                ext = os.path.splitext(name)[1].lower()
                if ext not in ('.tmp', '.log', '.bak', '.old'):
                    continue
                if os.path.getmtime(p) > cutoff:
                    continue
                sz = os.path.getsize(p)
                os.remove(p)
                freed += sz
                deleted += 1
            except (PermissionError, OSError):
                skipped += 1
        mb = freed / (1024 * 1024)
        return jsonify({
            "ok": True,
            "deleted_files": deleted,
            "skipped_files": skipped,
            "freed_mb": round(mb, 1),
            "message": f"已清理 {deleted} 个临时文件，释放 {mb:.1f} MB（跳过 {skipped} 个占用中）"
        })
    except Exception as e:
        logger.error("clean_temp 失败: %s", e)
        return jsonify({"ok": False, "message": str(e)}), 500


# ── P506 分期3 P2.5：自主投影——脑状态→avatar pose（独立于对话，让数字人"脑在想就动"）──
# P499 红线：不硬编码动作映射，走配置 configs/world/avatar_poses.yaml（L8 失败用缺省，零回归）

_projection_stop = threading.Event()
_projection_interval = 8.0
_avatar_poses_cfg = {}


def _load_avatar_poses_config():
    """加载自主投影动作映射配置（L8：配置路由失败 → 缺省映射，零回归）

    [P499 P2.5 修复] 配置结构兼容：文件顶层为 `world_avatar_poses.{mapping,interval_s}`，
    旧实现只读 `cfg.mapping`（顶层）→ 恒空 → 永 fallback idle_wander。现兼容两种结构。
    """
    global _avatar_poses_cfg, _projection_interval
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        cfg = load_yaml_config("world/avatar_poses") or {}
        _sec = cfg.get("world_avatar_poses") if isinstance(cfg.get("world_avatar_poses"), dict) else cfg
        if not isinstance(_sec, dict):
            _sec = {}
        _avatar_poses_cfg = (_sec.get("mapping", {}) or {})
        _projection_interval = float(_sec.get("interval_s", 8.0))
    except Exception as e:
        logger.debug("自主投影配置加载失败(用缺省): %s", e)
        _avatar_poses_cfg = {}
        _projection_interval = 8.0


_load_avatar_poses_config()


def _rule_hit(rule, signals):
    """求值单条映射规则 condition：支持 min_<signal>/max_<signal>，全满足才命中"""
    if not isinstance(rule, dict):
        return False
    # 兼容旧格式：顶层 min_attention/max_energy → 当作 condition
    cond = rule.get("condition")
    if cond is None:
        cond = {k: v for k, v in rule.items() if k in ("min_energy", "max_energy",
                                                       "min_attention", "max_attention",
                                                       "min_entropy", "max_entropy",
                                                       "min_region_ratio", "max_region_ratio")}
    if not isinstance(cond, dict):
        return True
    for key, threshold in cond.items():
        if key.startswith("min_") and signals.get(key[4:], 0.0) < float(threshold):
            return False
        if key.startswith("max_") and signals.get(key[4:], 1.0) > float(threshold):
            return False
    return True


def _read_brain_pose():
    """读真实认知状态 → 按配置规则映射 avatar pose（全信号：energy/attention/entropy/region_ratio）

    P506 分期3 A：扩信号广度——高熵→curious(探索)、高活跃脑区比例→deep_thinking(深度思考)。
    配置驱动：遍历 world/avatar_poses.yaml mapping，取 condition 命中且 priority 最高者；
    L8：配置空/异常 → 缺省 if/elif 兜底（零回归）。
    """
    try:
        from common.L5_2_services.api.stream.server.dashboard_helpers import _get_cognitive_state
        cs = _get_cognitive_state()
        if not cs.get("available"):
            return {"pose": "idle_wander", "intensity": 0.2}
        energy = float(cs.get("energy", 0.5))
        attention = float(cs.get("attention", 0.5))
        entropy = float(cs.get("entropy", 0.5))
        active = int(cs.get("regions_active", 0) or 0)
        total = int(cs.get("regions_total", 0) or 0)
        region_ratio = (active / total) if total > 0 else 0.0
        signals = {
            "energy": energy, "attention": attention,
            "entropy": entropy, "region_ratio": region_ratio,
        }
        mp = _avatar_poses_cfg or {}
        # 配置驱动：命中且 priority 最高
        best_pose, best_prio = None, float("-inf")
        for key, rule in mp.items():
            if not isinstance(rule, dict):
                continue
            if _rule_hit(rule, signals):
                prio = float(rule.get("priority", 0))
                if prio > best_prio:
                    best_pose = rule.get("pose") or key
                    best_prio = prio
        if best_pose:
            intensity = round(min(1.0, max(energy, attention, entropy, region_ratio)), 2)
            return {"pose": best_pose, "intensity": intensity}
        # L8 缺省 if/elif（配置为空/异常时兜底）
        if energy < 0.3:
            return {"pose": "tired", "intensity": 0.4}
        if attention > 0.6:
            return {"pose": "thinking", "intensity": round(min(1.0, attention), 2)}
        return {"pose": "idle_wander", "intensity": 0.25}
    except Exception as e:
        logger.debug("自主投影脑状态读取失败(用空闲): %s", e)
        return {"pose": "idle_wander", "intensity": 0.2}


@app.route('/api/world/stream')
def world_stream():
    """[P506 分期3 P2.5] 自主投影 SSE——脑状态→数字人 pose（独立于对话，持续推送）"""
    def generate():
        while not _projection_stop.is_set():
            try:
                st = _read_brain_pose()
                yield "data: " + json.dumps({"type": "avatar", **st}) + "\n\n"
            except Exception as e:  # noqa: BLE001 — L8 单 tick 失败跳过
                logger.debug("自主投影推送失败: %s", e)
            _projection_stop.wait(_projection_interval)
    return Response(generate(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


# ── /api/self/shape：认知态 → self latent → 3D 高斯 → 渲染图 → JSON（桌面壁纸前端）──
# P363 配置驱动 + L8 全链路降级 + 模块级缓存（CPU 渲染 ~0.076s/帧，禁止高频空转）。
# 陷阱规避：禁止顶层 import common.L4_0_engines.cognitive.self_shape（__init__ 会 eager
#   import core → 链入 whole_brain 卡死）；改用 importlib.util.spec_from_file_location
#   直接按文件路径加载三个 .py，注册 sys.modules，模块级缓存实例，首次请求加载后复用。

_self_shape_lock = threading.Lock()
_self_shape_mods: dict = {}          # {latent_mod, shape_mod, renderer_mod}
_self_shape_instances: dict = {}     # {latent, shape, renderer}
_self_shape_cache: dict = {
    "signature": None, "image_b64": None, "gaussians": None,
    "latent_hash": None, "timestamp": 0.0,
}
_self_shape_api_cfg: dict = {}


def _self_shape_dir() -> str:
    """推导 cognitive 组件目录绝对路径（由本文件 __file__ 推导，不硬编码）。"""
    import os
    # 本文件: src/common/L5_2_services/api/stream/server/dashboard_extended.py
    # 目标:   src/common/L4_0_engines/cognitive/
    here = os.path.dirname(os.path.abspath(__file__))
    # server → stream → api → L5_2_services → common（4 层）
    src_common = os.path.abspath(os.path.join(here, *([".."] * 4)))
    return os.path.join(src_common, "L4_0_engines", "cognitive")


def _load_self_shape_components() -> dict:
    """首次请求时按需加载三个组件文件（importlib 直载，避免包 __init__ eager import）。

    返回 {"latent": SelfLatentAssembler, "shape": SelfShapeGenerator,
          "renderer": SelfShapeRenderer} 实例 dict；失败返回空 dict（L8 降级）。
    """
    global _self_shape_mods, _self_shape_instances
    if _self_shape_instances:
        return _self_shape_instances
    try:
        import importlib.util
        import os
        import sys
        cdir = _self_shape_dir()
        files = {
            "latent": "self_latent.py",
            "shape": "self_shape.py",
            "renderer": "self_shape_renderer.py",
        }
        for key, fname in files.items():
            fpath = os.path.join(cdir, fname)
            mod_name = f"_self_shape_{key}"
            spec = importlib.util.spec_from_file_location(mod_name, fpath)
            if spec is None or spec.loader is None:
                logger.warning("[self_shape] 无法加载 %s", fpath)
                continue
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            _self_shape_mods[key] = mod
        # 实例化单例
        latent_cls = getattr(_self_shape_mods["latent"], "SelfLatentAssembler", None)
        shape_cls = getattr(_self_shape_mods["shape"], "SelfShapeGenerator", None)
        renderer_mod = _self_shape_mods.get("renderer")
        renderer_cls = getattr(renderer_mod, "SelfShapeRenderer", None) if renderer_mod else None

        if latent_cls is not None:
            _self_shape_instances["latent"] = latent_cls.get_instance()
        if shape_cls is not None:
            _self_shape_instances["shape"] = shape_cls.get_instance()
        if renderer_cls is not None:
            _self_shape_instances["renderer"] = renderer_cls()
        logger.info("[self_shape] 组件加载完成: latent=%s shape=%s renderer=%s",
                    "latent" in _self_shape_instances,
                    "shape" in _self_shape_instances,
                    "renderer" in _self_shape_instances)
    except Exception as e:  # noqa: BLE001 — L8
        logger.error("[self_shape] 组件加载失败: %s", e)
    return _self_shape_instances


def _get_self_shape_api_cfg() -> dict:
    """加载 self_shape_renderer.yaml 的 api 子段（模块级缓存）。"""
    global _self_shape_api_cfg
    if _self_shape_api_cfg:
        return _self_shape_api_cfg
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        data = load_yaml_config("self_shape_renderer", required=False) or {}
        renderer_cfg = data.get("self_shape_renderer", {}) or {}
        _self_shape_api_cfg = renderer_cfg.get("api", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.debug("[self_shape] api 配置加载失败(用缺省): %s", e)
        _self_shape_api_cfg = {}
    return _self_shape_api_cfg


def _np_to_native(obj):
    """递归把 numpy 标量/数组转 Python 原生类型，确保 json.dumps 可序列化。"""
    if isinstance(obj, dict):
        return {k: _np_to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_np_to_native(x) for x in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _np_to_native(obj.tolist())
    return obj


# ── [P1003 续] 训练过的 SelfShapeMLP 加载（latent→15高斯；L8 失败→None 回退规则生成器）──
_self_shape_mlp_cache = {"loaded": False, "model": None}


def _get_self_shape_mlp():
    """加载训练过的 SelfShapeMLP（配置 enabled=true + 权重存在）；否则 None（回退规则）。"""
    if _self_shape_mlp_cache["loaded"]:
        return _self_shape_mlp_cache["model"]
    _self_shape_mlp_cache["loaded"] = True
    try:
        import importlib.util as _ilu
        import os as _os
        import sys as _sys
        from common.L3_0_base.config.config_router import load_yaml_config
        cfg = (load_yaml_config("self_shape_mlp", required=False) or {}).get("self_shape_mlp", {}) or {}
        if not bool(cfg.get("enabled", False)):
            logger.info("[self_shape] MLP 未启用（self_shape_mlp.enabled=false），用规则生成器")
            return None
        # 权重路径走 path_canon（P382），失败退相对路径
        try:
            from common.L5_0_core.path_canon import path_canon
            wpath = str(path_canon.canonicalize("data/self_shape/mlp_weights.pt"))
        except Exception:  # noqa: BLE001 — L8
            wpath = _os.path.abspath(_os.path.join(_self_shape_dir(), *([".."] * 4), "data", "self_shape", "mlp_weights.pt"))
        if not _os.path.exists(wpath):
            logger.info("[self_shape] MLP 权重缺失（%s），用规则生成器", wpath)
            return None
        fpath = _os.path.join(_self_shape_dir(), "self_shape_mlp.py")
        spec = _ilu.spec_from_file_location("_self_shape_mlp_mod", fpath)
        mod = _ilu.module_from_spec(spec)
        _sys.modules["_self_shape_mlp_mod"] = mod
        spec.loader.exec_module(mod)
        model = mod.SelfShapeMLP(config={"self_shape_mlp": cfg})
        import torch as _torch
        model.load_state_dict(_torch.load(wpath, map_location="cpu", weights_only=True))
        # [P1003 续] 渲染侧是轻量前向（15×14），统一 CPU 避免 XPU/CPU 设备不匹配
        try:
            model.to("cpu")
        except Exception as e:
            logger.debug("_get_self_shape_mlp 操作失败: %s", e)
        model.eval()
        logger.info("[self_shape] ✅ MLP 已加载（训练权重 %s）", wpath)
        _self_shape_mlp_cache["model"] = model
        return model
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("[self_shape] MLP 加载失败（回退规则生成器）: %s", str(e)[:120])
        return None


@app.route('/api/self/shape', methods=['GET'])
def self_shape_query():
    """GET /api/self/shape — 认知态 → self latent → 3D 高斯 → 渲染图 → JSON

    响应契约（前端严格消费）：
      ok / source / enabled / degraded / cached / latent_hash / pose /
      cognitive{energy,attention,entropy,eci} / image(data:image/png;base64,...) /
      image_width / image_height / gaussians(可选) / annotation

    L8：整链路任何异常 → 200 + {ok:false, degraded:true, reason:"..."}，绝不抛 500。
    """
    import base64
    import io

    t0 = time.time()
    try:
        # 1. 读认知态（available=false → 中性缺省）
        from common.L5_2_services.api.stream.server.dashboard_helpers import _get_cognitive_state
        cs = _get_cognitive_state()
        if not cs.get("available"):
            # 脑未就绪 → 确定性"自发生命感"时间波（呼吸/微动占位，P102 诚实标注：
            # 合成占位演示，非脑真实认知驱动；脑就绪后自动切真实认知态）
            _t = time.time()
            energy = 0.5 + 0.12 * np.sin(_t * 0.4)
            attention = 0.5 + 0.08 * np.sin(_t * 0.25 + 1.0)
            entropy = 0.5 + 0.10 * np.sin(_t * 0.6 + 2.0)
            degraded_state = True
        else:
            energy = float(cs.get("energy", 0.5))
            attention = float(cs.get("attention", 0.5))
            entropy = float(cs.get("entropy", 0.5))
            degraded_state = False
        eci = 0.5  # cognitive state 无 eci 字段，缺省 0.5

        # 2. 读 pose（复用既有 _read_brain_pose）
        pose_info = _read_brain_pose()
        pose = str(pose_info.get("pose", "idle_wander"))

        # 3. 缓存签名：energy|attention|entropy|eci|pose
        signature = f"{round(energy,2)}|{round(attention,2)}|{round(entropy,2)}|{round(eci,2)}|{pose}"

        with _self_shape_lock:
            # 命中缓存：签名不变 → 直接返回
            if _self_shape_cache["signature"] == signature and _self_shape_cache["image_b64"]:
                api_cfg = _get_self_shape_api_cfg()
                include_g = bool(api_cfg.get("include_gaussians", False))
                ann_on = True
                try:
                    from common.L3_0_base.config.config_router import load_yaml_config
                    _rc = load_yaml_config("self_shape_renderer", required=False) or {}
                    ann_on = bool(((_rc.get("self_shape_renderer") or {}).get("annotation") or {}).get("enabled", True))
                except Exception as e:
                    logger.debug("self_shape_query 操作失败: %s", e)
                resp = {
                    "ok": True,
                    "source": "self_shape",
                    "enabled": True,
                    "degraded": degraded_state,
                    "cached": True,
                    "latent_hash": _self_shape_cache["latent_hash"] or "",
                    "pose": pose,
                    "cognitive": {
                        "energy": round(energy, 4),
                        "attention": round(attention, 4),
                        "entropy": round(entropy, 4),
                        "eci": round(eci, 4),
                    },
                    "image": "data:image/png;base64," + _self_shape_cache["image_b64"],
                    "image_width": 512,
                    "image_height": 512,
                }
                if include_g and _self_shape_cache["gaussians"] is not None:
                    resp["gaussians"] = _np_to_native(_self_shape_cache["gaussians"])
                if ann_on:
                    # [P1003 续] 标注按来源诚实区分（MLP 训练映射 vs 规则占位）
                    _ann_src = str(_self_shape_cache.get("source") or "")
                    resp["annotation"] = ("模型自生成形象——训练过的 latent→15高斯 映射（教师=self_shape 规则生成器）"
                                          if "mlp" in _ann_src else
                                          "渲染质量示意——合成占位形体，非真实 3DGS 渲染")
                return jsonify(resp)

            # 未命中：重新跑全链路
            instances = _load_self_shape_components()
            latent_assembler = instances.get("latent")
            shape_gen = instances.get("shape")
            renderer = instances.get("renderer")

            if latent_assembler is None or shape_gen is None or renderer is None:
                return jsonify({
                    "ok": False, "degraded": True,
                    "reason": "self_shape 组件加载失败（latent/shape/renderer 缺失）",
                })

            # 3.1 assemble latent
            cognitive_input = {
                "energy": energy, "attention": attention,
                "entropy": entropy, "eci": eci,
            }
            expression = {"mood": "calm", "intensity": 0.5}
            t_sec = time.time() % 1000.0
            latent = latent_assembler.assemble(cognitive=cognitive_input,
                                               expression=expression, t=t_sec)

            # 3.2 latent → gaussians（[P1003 续] 优先训练过的 MLP，否则规则生成器 L8）
            gaussians = None
            _mlp = _get_self_shape_mlp()
            if _mlp is not None:
                try:
                    import torch as _torch
                    import hashlib as _hl
                    _z = _torch.from_numpy(np.asarray(latent, dtype=np.float32)).unsqueeze(0)
                    try:  # [P1003 续] 设备对齐（模型可能在 XPU/CPU）
                        _z = _z.to(next(_mlp.parameters()).device)
                    except Exception as e:
                        logger.debug("self_shape_query 操作失败: %s", e)
                    _g = _mlp.gaussians(_z)[0].detach().cpu().numpy()  # (15,14)
                    gaussians = {
                        "positions": _g[:, 0:3].astype(np.float32),
                        "opacities": _g[:, 3].astype(np.float32),
                        "scales": _g[:, 4:7].astype(np.float32),
                        "rotations": _g[:, 7:11].astype(np.float32),
                        "colors": _g[:, 11:14].astype(np.float32),
                        "meta": {
                            "enabled": 1.0,
                            "latent_hash": _hl.md5(np.asarray(latent, dtype=np.float32).tobytes()).hexdigest()[:16],
                            "num_gaussians": int(_g.shape[0]),
                            "source": "self_shape_mlp(trained)",
                            "note": "训练过的 latent→15高斯 映射（教师=self_shape 规则生成器）",
                        },
                    }
                except Exception as _me:  # noqa: BLE001 — L8
                    logger.debug("[self_shape] MLP 前向失败，回退规则生成器: %s", str(_me)[:100])
                    gaussians = None
            if gaussians is None:
                gaussians = shape_gen.to_gaussians(latent)
            meta = gaussians.get("meta", {}) or {}
            latent_hash = str(meta.get("latent_hash", ""))
            enabled_flag = bool(meta.get("enabled", 1.0))
            degraded_gen = bool(meta.get("degraded", False))

            # 3.3 render → (H,W,3) float32
            img = renderer.render(gaussians, view_index=0)
            H, W = img.shape[0], img.shape[1]

            # 3.4 ndarray → PNG bytes → base64（PIL 方法内 import）
            arr = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
            # [P1003 续] 透明背景：把接近渲染背景色的像素 alpha=0（消除叠加时的黑框）
            if arr.shape[2] == 3:
                try:
                    _bgv = getattr(renderer, "_bg", None)
                    _bg = np.asarray(_bgv if _bgv is not None else [0.09, 0.10, 0.13],
                                     dtype=np.float64) * 255.0
                    _diff = np.abs(arr.astype(np.float64) - _bg.reshape(1, 1, 3)).max(axis=-1)
                    # [P1003 审美] 硬阈值：与背景差 <30 的像素 alpha=0（否则浅色桌面上会出现灰矩形）
                    _alpha = np.clip((_diff - 30.0) / 25.0, 0.0, 1.0)
                    # 低不透明度区域整体压暗一点，避免边缘硬切
                    arr = np.dstack([arr, (_alpha * 255.0).astype(np.uint8)])
                except Exception as e:
                    logger.debug("self_shape_query 操作失败: %s", e)
            if arr.shape[2] == 4:
                from PIL import Image as _PILImage
                im = _PILImage.fromarray(arr, mode="RGBA")
            else:
                from PIL import Image as _PILImage
                im = _PILImage.fromarray(arr, mode="RGB")
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            image_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

            # 3.5 更新缓存
            _self_shape_cache["signature"] = signature
            _self_shape_cache["image_b64"] = image_b64
            _self_shape_cache["gaussians"] = gaussians
            _self_shape_cache["latent_hash"] = latent_hash
            _self_shape_cache["source"] = str((gaussians.get("meta") or {}).get("source") or "")
            _self_shape_cache["timestamp"] = time.time()

        # 4. 组装响应
        api_cfg = _get_self_shape_api_cfg()
        include_g = bool(api_cfg.get("include_gaussians", False))
        ann_on = True
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _rc = load_yaml_config("self_shape_renderer", required=False) or {}
            ann_on = bool(((_rc.get("self_shape_renderer") or {}).get("annotation") or {}).get("enabled", True))
        except Exception as e:
            logger.debug("self_shape_query 操作失败: %s", e)

        render_dt = time.time() - t0
        logger.info("[self_shape] 首次渲染完成: %.3fs, hash=%s, pose=%s",
                    render_dt, latent_hash, pose)

        resp = {
            "ok": True,
            "source": "self_shape",
            "enabled": enabled_flag,
            "degraded": degraded_state or degraded_gen,
            "cached": False,
            "latent_hash": latent_hash,
            "pose": pose,
            "cognitive": {
                "energy": round(energy, 4),
                "attention": round(attention, 4),
                "entropy": round(entropy, 4),
                "eci": round(eci, 4),
            },
            "image": "data:image/png;base64," + image_b64,
            "image_width": int(W),
            "image_height": int(H),
        }
        if include_g:
            resp["gaussians"] = _np_to_native(gaussians)
        if ann_on:
            # [P1003 续] 标注按来源诚实区分
            _ann_src2 = str((gaussians.get("meta") or {}).get("source") or "")
            resp["annotation"] = ("模型自生成形象——训练过的 latent→15高斯 映射（教师=self_shape 规则生成器）"
                                  if "mlp" in _ann_src2 else
                                  "渲染质量示意——合成占位形体，非真实 3DGS 渲染")
        return jsonify(resp)

    except Exception as e:  # noqa: BLE001 — L8 整链路兜底
        logger.error("[self_shape] 链路异常(降级返回): %s", e)
        return jsonify({
            "ok": False, "degraded": True,
            "reason": f"self_shape 链路异常: {e}",
        })

