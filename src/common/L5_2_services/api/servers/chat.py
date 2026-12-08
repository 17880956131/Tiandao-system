# -*- coding: utf-8 -*-
"""天道聊天后端 — 统一 Agent 工具系统入口

启动方式:
    cd <项目根目录>
    set PYTHONPATH=%cd%\\src
    python -m common.L5_2_services.orchestrators.engines_api.chat_server

架构:
  所有请求统一走 AgentRuntime (ReAct 模式):
    用户输入 → 推理器选工具 → Agent 执行工具 → 推理器生成回复
  纯闲聊不需要工具时，推理器直接回复。
"""

import sys, os, json, logging, time, functools, yaml, threading
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
import concurrent.futures
from typing import Optional
from concurrent.futures import TimeoutError as _FutTimeout

# 确保项目 src 在 path 中（通过 path_canon 获取项目根路径）
from common.L2_0_tools.path.canon import path_canon
_SRC = str(path_canon.project_root / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from flask import Flask, request, jsonify, send_from_directory, g, Response

# 从配置文件读取端口和静态资源路径
_ports_cfg = {}
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _ports_path = _get_cfg("server_ports", required=False)
except Exception:  # noqa: BLE001 — 路由不可用 → 回退旧路径（L8）
    _ports_path = None
if not _ports_path:
    _ports_path = str(path_canon.get_configs_dir("server_ports.yaml"))
if os.path.exists(_ports_path):
    with open(_ports_path, "r", encoding="utf-8") as f:
        _ports_cfg = yaml.safe_load(f) or {}

_chat_cfg = _ports_cfg.get("chat_server", {})
CHAT_HOST = _chat_cfg.get("host", "0.0.0.0")
CHAT_PORT = _chat_cfg.get("port", 5050)

# 静态资源目录：React 统一控制台构建产物 dist/ + 静态页面 web 根 混合服务
#   - dist/（壳构建产物：index.html + assets/*）优先
#   - client/web 根（sysdash.html 等 11 个 iframe 页 + shell_bridge.js 等）回退
# 自动适配：用户无论走哪个端口 / 是否已构建，都能打开完整可用界面（零手动步骤）
_WEB_DIR = str(path_canon.project_root / "client" / "web")
_DIST_DIR = str(path_canon.project_root / "client" / "web" / "dist")


import logging
_logger = logging.getLogger(__name__)
def _ensure_dist_built() -> bool:
    """自动保证 React 壳构建产物最新：dist 缺失 或 src 源码比 dist 新 时自动 vite build。

    返回 dist 是否可用（构建成功 或 已是最新）。失败时静默降级 web 根（零回归）。
    """
    try:
        import subprocess
        dist_index = os.path.join(_DIST_DIR, "index.html")
        need_build = not os.path.isfile(dist_index)
        if not need_build:
            try:  # 增量检测：任一 src 文件比 dist 产物新 → 重建
                dist_mtime = os.path.getmtime(dist_index)
                src_dir = os.path.join(_WEB_DIR, "src")
                for _root, _dirs, _files in os.walk(src_dir):
                    for _f in _files:
                        if _f.endswith((".tsx", ".ts", ".css", ".html")):
                            if os.path.getmtime(os.path.join(_root, _f)) > dist_mtime:
                                need_build = True
                                break
                    if need_build:
                        break
            except Exception as e:
                _logger.debug("_ensure_dist_built 操作失败: %s", e)
        if need_build:
            print("[天道后端] 检测到前端源码更新，自动构建 React 壳...")
            try:
                r = subprocess.run(
                    ["npx", "--no-install", "vite", "build"],
                    cwd=_WEB_DIR, capture_output=True, text=True, timeout=300,
                    shell=True,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),  # [P879] 抑制 Windows 黑窗
                )
                if r.returncode == 0:
                    print("[天道后端] 前端构建成功 ✓")
                else:
                    print(f"[天道后端] 前端构建失败，回退源码目录: {str(r.stderr)[-300:]}")
            except Exception as e:
                print(f"[天道后端] 前端构建异常，回退源码目录: {e}")
        return os.path.isfile(os.path.join(_DIST_DIR, "index.html"))
    except Exception as e:
        print(f"[天道后端] 自动构建跳过: {e}")
        return False


_has_dist = _ensure_dist_built()
app = Flask(__name__)
_chat_server_started_at = time.time()  # ping uptime 基准（本 server 不加载全脑，就绪字段保守给 False）

# [P515] 自动分配标签：全部用户 HTTP 请求自动打标为任务（任务存在 → 活动层降频让资源）。
# 全局钩子覆盖本 app 全部路由与已注册 Blueprint（含 register_brain_routes 挂载的 brain 路由）。
try:
    from common.L4_0_engines.infra.activity_task_scheduler import install_user_task_scope
    install_user_task_scope(app)
except Exception as e:
    _logger.debug("模块操作失败: %s", e)

# [桌宠 CORS] 桌面客户端/本地页面(127.0.0.1:5090 等)跨源访问 API：
# 开发/本地环境允许任意 Origin（含 preflight），生产可收紧为白名单
@app.after_request
def _pet_cors_headers(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Requested-With"
    return resp

@app.before_request
def _pet_cors_preflight():
    """CORS 预检：浏览器先发 OPTIONS，直接回 204（不落业务路由）"""
    if request.method == "OPTIONS":
        resp = app.make_default_options_response()
        return resp

# [P168] 宠物路由已拆分到 Blueprint
from common.L5_2_services.api.servers.pet_routes import pet_bp
app.register_blueprint(pet_bp)
from common.L5_2_services.api.servers.worker_routes import worker_bp
app.register_blueprint(worker_bp)
from common.L5_2_services.api.servers.file_routes import file_bp
app.register_blueprint(file_bp)
from common.L5_2_services.api.servers.voice_routes import voice_bp
app.register_blueprint(voice_bp)
# [P1002] 多智能体协作（建群/派单/协调/回馈）接线
from common.L5_2_services.api.servers.multiagent_routes import multiagent_bp
app.register_blueprint(multiagent_bp)


@app.route("/", methods=["GET", "OPTIONS"])
def index():
    """首页：优先 dist 构建版壳；未构建时回退源码 index.html（零回归）"""
    if request.method == "OPTIONS":
        return "", 204
    if os.path.isfile(os.path.join(_DIST_DIR, "index.html")):
        return send_from_directory(_DIST_DIR, "index.html")
    return send_from_directory(_WEB_DIR, "index.html")


@app.route("/<path:filename>")
def serve_static(filename):
    """混合静态服务：dist（壳资源 assets/*）优先 → web 根（iframe 页/shell_bridge）回退"""
    if os.path.isfile(os.path.join(_DIST_DIR, filename)):
        return send_from_directory(_DIST_DIR, filename)
    return send_from_directory(_WEB_DIR, filename)

# ═══════════════════════════════════════════
# 初始化 — 统一走 Agent 工具系统
# ═══════════════════════════════════════════
print("[天道后端] 正在初始化模块...")

# Agent 工具系统 — 注册真实工具 + 创建 AgentRuntime
from common.L5_2_services.opencli.integration import register_agent_tools
_tool_registry, _agent_runtime = register_agent_tools()
print(f"[天道后端]   工具系统 ✓ ({len(_tool_registry.list_tools())} 个真实工具)")

# 推理器
from common.L4_0_engines.agents.reasoners.reasoner_factory import get_reasoner, reset_reasoner
reset_reasoner()
_reasoner = get_reasoner()
print(f"[天道后端]   推理器 ✓ (backend={_reasoner.BACKEND_NAME})")

# P30-3: 内部全脑模型（优先调用，Ollama 退化为 teacher）
# [全脑接入系统 2026-08-19] 熔断解除：配置驱动（server_ports.yaml chat_server.use_internal_model）。
#   背景：2026-08-10 因 run_information_flow 张量维度错误（Dimension out of range）失控
#   （CPU 空转 ~84% + 内存暴涨 5GB + 线程爆炸），加熔断保护默认关闭内部全脑模型路径。
#   根因已根治：P72 统一维度注册 + P94 词表收敛 char + P96 正式训练 + checkpoint 128
#   基线恢复 + 2026-08-18 完整装配冒烟验证 8/8（真实全脑前向 37s、loss 可导、梯度贯穿）。
#   解除后系统对话真实走全脑模型；超时/失败 L8 降级 reasoner/Agent（原兜底链零回归）。
#   [P168 修复] 定义已下沉到 chat_helpers.py（_try_internal_model 在 helpers 中使用），
#   此处从 helpers 导入，避免跨模块 NameError（_USE_INTERNAL_MODEL / _INTERNAL_MODEL_TIMEOUT_S）。

_internal_assembler = None
# [全脑接入系统 2026-08-19] 全脑推理线程池：模块级单例（复用，不随每次调用创建销毁）。
# 超时语义：调用方 fut.result(timeout) 超时即降级返回，后台线程自行跑完（run_information_flow
# 正常 37s 内完成，维度错误已根治不会失控）——服务响应不被阻塞，线程不泄漏。
_WB_EXECUTOR = None
# [P168] 内部辅助函数已提取到 chat_helpers.py，re-import 保持向后兼容
from common.L5_2_services.api.servers.chat_helpers import (  # noqa: F401
    _get_wb_executor,
    _get_internal_assembler,
    _try_internal_model,
    _teacher_correct,
    _route_log,
    _get_pet_distiller,
    _pet_record_dialogue,
    _derive_pet_expression,
    _CHAT_KEYWORDS,
    _USE_INTERNAL_MODEL,
    _INTERNAL_MODEL_TIMEOUT_S,
    _scene_rev,
    route_nl,
    cognitive,  # P168 提取时遗漏的全局认知 dict，补回（修复 /api/chat NameError）
)

# ═══════════════════════════════════════════
from common.L5_2_services.api.user_auth import UserAuth, UserData

def require_auth(f):
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        token = request.headers.get("Authorization", "").replace("Bearer ", "")
        if not token:
            token = request.args.get("token", "")
        if not token:
            try:
                body = request.get_json(silent=True) or {}
                token = body.get("token", "")
            except Exception as e:
                _logger.debug("wrapper 操作失败: %s", e)
        user = UserAuth.verify_token(token) if token else None
        if not user:
            return jsonify({"error": "未登录", "code": "AUTH_REQUIRED"}), 401
        g.user = user
        g.token = token
        return f(*args, **kwargs)
    return wrapper

def optional_auth(f):
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        token = request.headers.get("Authorization", "").replace("Bearer ", "")
        if not token:
            token = request.args.get("token", "")
        if not token:
            try:
                body = request.get_json(silent=True) or {}
                token = body.get("token", "")
            except Exception as e:
                _logger.debug("wrapper 操作失败: %s", e)
        g.user = UserAuth.verify_token(token) if token else None
        g.token = token
        return f(*args, **kwargs)
    return wrapper

# ═══════════════════════════════════════════
# 认证 API
# ═══════════════════════════════════════════
@app.route("/api/auth/register", methods=["POST"])
def api_register():
    # 2026-08-21：实名账号体系（手机号=账号，身份证=唯一标识）
    data = request.get_json() or {}
    r = UserAuth.register(
        data.get("phone", ""),
        data.get("id_card", ""),
        data.get("password", ""),
        data.get("nickname", ""))
    return jsonify(r)

@app.route("/api/auth/login", methods=["POST"])
def api_login():
    data = request.get_json() or {}
    r = UserAuth.login(
        data.get("phone", ""),
        data.get("password", ""),
        data.get("device_type", "pc"))
    return jsonify(r)

# ═══════════════════════════════════════════════════════
# 手机端账号/设备端点（与 stream_server 对齐，单进程 5050 即可支撑手机端）
# 2026-08-21：手机 App 调 /api/user/register|login + /api/device/register，
# 原仅 stream_server(7860) 有、chat(5050) 缺 → App 收到 404 HTML 报"地址无效"。
# 此处补齐等价端点：复用 UserAuth（users.db）+ thoughts.yaml 设备索引（与念头协议同 devices.json 存储）。
# ═══════════════════════════════════════════════════════

def _mobile_devices_cfg() -> dict:
    """读取 thoughts.yaml 设备段（与念头协议同源，禁止硬编码）"""
    _cfg = {
        "enabled": False,
        "devices_file": "data/thoughts/devices.json",
        "device_token_ttl_days": 30,
    }
    try:
        _p = path_canon.get_configs_dir("thoughts.yaml")
        if os.path.exists(_p):
            with open(_p, "r", encoding="utf-8") as _f:
                _d = yaml.safe_load(_f) or {}
            _cfg.update(_d.get("thoughts", {}) or {})
    except Exception as e:
        _logger.debug("_mobile_devices_cfg 操作失败: %s", e)
    return _cfg


@app.route("/api/user/register", methods=["POST"])
def api_user_register():
    """手机端账号注册（等价 stream_server /api/user/register）

    实名账号体系（2026-08-21 重构）：手机号=账号，身份证=唯一标识。
    换号合并：身份证已存在账号 + 密码一致 → 追加新手机号到原账号（合并通话内容）。
    """
    data = request.get_json() or {}
    return jsonify(UserAuth.register(
        data.get("phone", ""),
        data.get("id_card", ""),
        data.get("password", ""),
        data.get("nickname", "")))


@app.route("/api/user/login", methods=["POST"])
def api_user_login():
    """手机端账号登录（等价 stream_server /api/user/login，App 传 device_type=mobile）"""
    data = request.get_json() or {}
    return jsonify(UserAuth.login(
        data.get("phone", ""),
        data.get("password", ""),
        data.get("device_type", "mobile")))


@app.route("/api/user/reset_password", methods=["POST"])
def api_user_reset_password():
    """忘记密码：身份证号 + 任一已绑手机号 + 新密码 → 重置 + 注销全部会话（2026-08-21）

    实名找回：身份证号定位账号 + 手机号校验绑定关系 → 更新密码 → 注销会话。
    """
    data = request.get_json() or {}
    return jsonify(UserAuth.reset_password(
        data.get("id_card", ""),
        data.get("phone", ""),
        data.get("new_password", "")))


@app.route("/api/device/register", methods=["POST"])
def api_device_register():
    """手机端设备注册：用户 token → 设备 token（与念头协议同 devices.json 存储，幂等复用）"""
    import uuid as _uuid  # noqa: PLC0415 — 端点局部导入，避免动顶部

    _cfg = _mobile_devices_cfg()
    if not _cfg.get("enabled", False):
        return jsonify({"ok": False, "error": "thoughts disabled"}), 503

    _auth = request.headers.get("Authorization", "")
    _user_token = _auth[7:] if _auth.startswith("Bearer ") else _auth
    if not _user_token:
        return jsonify({"ok": False, "error": "缺少用户 token，请先登录"}), 401

    _user = UserAuth.verify_token(_user_token)
    if not _user:
        return jsonify({"ok": False, "error": "用户 token 无效或已过期，请重新登录"}), 401

    _data = request.get_json(silent=True) or {}
    _name = (_data.get("device_name") or "").strip() or "默认设备"
    _uid = str(_user.get("username") or _user.get("id") or "user")
    _dev_file = str(path_canon.resolve_path(
        _cfg.get("devices_file", "data/thoughts/devices.json")))

    with threading.Lock():
        try:
            with open(_dev_file, "r", encoding="utf-8") as _f:
                _devices = json.load(_f)
        except Exception:  # noqa: BLE001 — 无索引文件视为空
            _devices = {}
        # 幂等：同一用户同一设备名复用已有记录
        for _did, _d in _devices.items():
            if (_d.get("user_id") == _uid
                    and _d.get("device_name") == _name
                    and not _d.get("revoked", False)):
                return jsonify({
                    "ok": True,
                    "device_id": _did,
                    "token": _d.get("token"),
                    "user_id": _uid,
                    "device_name": _d.get("device_name"),
                    "reused": True,
                })
        _device_id = _uuid.uuid4().hex[:16]
        _token = _uuid.uuid4().hex + _uuid.uuid4().hex
        _ttl = int(_cfg.get("device_token_ttl_days", 30))
        _devices[_device_id] = {
            "device_id": _device_id,
            "token": _token,
            "user_id": _uid,
            "device_name": _name,
            "paired_at": time.time(),
            "expires_at": time.time() + _ttl * 24 * 3600,
            "revoked": False,
        }
        try:
            os.makedirs(os.path.dirname(_dev_file), exist_ok=True)
            with open(_dev_file, "w", encoding="utf-8") as _f:
                json.dump(_devices, _f, ensure_ascii=False, indent=2)
        except Exception as _e:  # noqa: BLE001
            return jsonify({"ok": False, "error": f"设备保存失败: {_e}"}), 500

    return jsonify({
        "ok": True,
        "device_id": _device_id,
        "token": _token,
        "user_id": _uid,
        "device_name": _name,
        "reused": False,
        "token_ttl_days": _ttl,
    })

@app.route("/api/auth/logout", methods=["POST"])
@require_auth
def api_logout():
    r = UserAuth.logout(g.token)
    return jsonify(r)

@app.route("/api/auth/logout_all", methods=["POST"])
@require_auth
def api_logout_all():
    r = UserAuth.logout_all(g.token)
    return jsonify(r)

@app.route("/api/auth/me", methods=["GET"])
@require_auth
def api_me():
    return jsonify({"ok": True, "user": g.user})

# ═══════════════════════════════════════════
# 客户端经验数据上传（D7 缺口补缺 · T14 /api/upload）
# 移动端/桌面端推理数据回流服务端接收口：幂等去重 → 提炼筛洗 → 落盘/沉淀
#   kind=triple → ExperienceRecorder（P86 结果门控 + SelfGeneratedCorpus 沉淀）
#   kind=session/perception/matrix/refined → uploaded/<kind>.jsonl（P55 训练路径候选）
# 硬约束：L8 / 配置驱动 experience_upload.yaml / 脱敏 / 只沉淀不自动训练
# ═══════════════════════════════════════════
@app.route("/api/upload", methods=["POST"])
@optional_auth
def api_upload():
    try:
        from common.L4_0_engines.cognitive.experience_upload import ExperienceUpload
        up = ExperienceUpload.get_instance()
        if up is None or not up.ok:
            return jsonify({"ok": False, "error": "experience_upload disabled"}), 503

        device_id = (g.user or {}).get("id") if g.user else None
        kind = (request.form.get("kind") if request.form else
                (request.get_json(silent=True) or {}).get("kind", ""))
        items = None

        # 支持 multipart file（T14 设计：客户端批量上传 .jsonl）
        f = request.files.get("file")
        if f is not None:
            kind = kind or os.path.splitext(f.filename or "")[0]
            import io
            raw = f.read().decode("utf-8", errors="replace")
            items = []
            for line in io.StringIO(raw):
                line = line.strip()
                if not line:
                    continue
                try:
                    items.append(json.loads(line))
                except Exception as e:
                    _logger.debug("api_upload 操作失败: %s", e)
        else:
            data = request.get_json(silent=True) or {}
            kind = kind or data.get("kind", "")
            items = data.get("items")

        if not kind or kind not in ("triple", "session", "perception", "matrix", "refined"):
            return jsonify({"ok": False, "error": "kind 必须为 triple/session/perception/matrix/refined"}), 400
        if not isinstance(items, list) or not items:
            return jsonify({"ok": False, "error": "items 为空"}), 400

        stats = up.ingest(kind, items, device_id=device_id)
        return jsonify(stats)
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/upload 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "upload failed", "detail": str(e)[:120]}), 500

@app.route("/api/user/cognitive", methods=["GET"])
@require_auth
def api_get_cognitive():
    cs = UserData.load_cognitive(g.token)
    return jsonify({"ok": True, "cognitive": cs})

# ═══════════════════════════════════════════
# 语音 API（阶段 2 手机端语音接收/播报）
#   POST /api/voice/stt   multipart audio(wav) → faster-whisper → {"ok","text"}
#   POST /api/voice/tts   {"text"} → piper → audio/wav 字节
# 复用现有本地链路：local_stt_bridge(faster-whisper) / third_party_tts(piper)
# 硬约束：L8（不可用 503 如实降级，不崩溃）/ 全本地零公网（L12）
# ═══════════════════════════════════════════
@app.route("/api/user/cognitive", methods=["POST"])
@require_auth
def api_save_cognitive():
    data = request.get_json() or {}
    UserData.save_cognitive(g.token, data.get("cognitive", {}))
    return jsonify({"ok": True})

# ═══════════════════════════════════════════
# 移动端补丁更新（专项 2026-08-20，阶段 A：L1/L2 差异更新）
#   GET /api/update/manifest?channel=stable&version=N → 可应用补丁列表（版本路由）
#   GET /api/update/download?channel=stable&patch=p1 → 补丁 zip（按包下载，非整包）
# 补丁仓库：data/update_packs/<channel>/manifest.json + packs/<patch_id>.zip
# 硬约束：L8（缺失如实 404）/ patch_id 白名单防路径穿越 / 全本地零公网（L12）
# ═══════════════════════════════════════════
_UPDATE_PACKS_DIR = str(path_canon.project_root / "data" / "update_packs")


@app.route("/api/update/manifest", methods=["GET"])
def api_update_manifest():
    """版本清单 + 可应用补丁（applies_from <= 当前版本 < applies_to）"""
    try:
        channel = (request.args.get("channel", "stable") or "stable").strip()
        version = int(request.args.get("version", 0) or 0)
        mp = os.path.join(_UPDATE_PACKS_DIR, channel, "manifest.json")
        if not os.path.isfile(mp):
            return jsonify({"ok": False, "error": f"channel '{channel}' 无清单"}), 404
        # utf-8-sig：兼容人工/工具生成的 BOM 清单（2026-08-22 实测 PowerShell 5.1 带 BOM 会 500）
        with open(mp, "r", encoding="utf-8-sig") as f:
            man = json.load(f)
        patches = [
            p for p in man.get("patches", [])
            if int(p.get("applies_from", 0)) <= version < int(p.get("applies_to", 0))
        ]
        return jsonify({"ok": True, "channel": channel,
                        "latest_version": man.get("latest_version"),
                        "patches": patches})
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/update/manifest 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "manifest failed",
                        "detail": str(e)[:120]}), 500


@app.route("/api/update/download", methods=["GET"])
def api_update_download():
    """按包下载补丁 zip（patch_id 白名单校验，防路径穿越）"""
    try:
        channel = (request.args.get("channel", "stable") or "stable").strip()
        patch_id = (request.args.get("patch", "") or "").strip()
        mp = os.path.join(_UPDATE_PACKS_DIR, channel, "manifest.json")
        if not os.path.isfile(mp):
            return jsonify({"ok": False, "error": "no manifest"}), 404
        with open(mp, "r", encoding="utf-8-sig") as f:
            man = json.load(f)
        ids = {p.get("id") for p in man.get("patches", [])}
        if patch_id not in ids:
            return jsonify({"ok": False, "error": "unknown patch"}), 404
        packs_dir = os.path.join(_UPDATE_PACKS_DIR, channel, "packs")
        zf = os.path.join(packs_dir, f"{patch_id}.zip")
        if not os.path.isfile(zf):
            return jsonify({"ok": False, "error": "patch file missing"}), 404
        return send_from_directory(packs_dir, f"{patch_id}.zip",
                                   as_attachment=True, download_name=f"{patch_id}.zip")
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/update/download 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "download failed",
                        "detail": str(e)[:120]}), 500

# ═══════════════════════════════════════════
# 分布式 Worker HTTP 隧道接口（2026-09-18）
#   局域网下 Worker 走 TCP 9750 直连
#   跨网下 Worker 走 HTTP POST 通过 cpolar 隧道连接
# ═══════════════════════════════════════════
_WORKER_SESSIONS: dict = {}  # node_id -> {last_seen, pending_tasks}


@app.route("/api/models", methods=["GET"])
def api_model_list():
    """模型目录（遍历仓库各模型 manifest，返回列表含 compute_req）"""
    try:
        models = []
        if os.path.isdir(_MODEL_REPO_DIR):
            for mid in sorted(os.listdir(_MODEL_REPO_DIR)):
                mp = _model_manifest_path(mid)
                if not mp or not os.path.isfile(mp):
                    continue
                try:
                    # utf-8-sig：兼容 BOM 清单（2026-08-22，与 update manifest 同加固）
                    with open(mp, "r", encoding="utf-8-sig") as f:
                        man = json.load(f)
                    models.append({
                        "id": man.get("id", mid),
                        "name": man.get("name", mid),
                        "arch": man.get("arch", ""),
                        "params_b": man.get("params_b", 0),
                        "quant": man.get("quant", ""),
                        "compute_req": man.get("compute_req", {}),
                        "size_bytes": man.get("size_bytes", 0),
                    })
                except Exception:
                    continue
        return jsonify({"ok": True, "models": models})
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/models 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "models failed", "detail": str(e)[:120]}), 500


@app.route("/api/models/<model_id>/manifest", methods=["GET"])
def api_model_manifest(model_id: str):
    """单模型文件清单（含 SHA256，供客户端下载校验）"""
    try:
        mp = _model_manifest_path(model_id)
        if not mp or not os.path.isfile(mp):
            return jsonify({"ok": False, "error": "model not found"}), 404
        with open(mp, "r", encoding="utf-8-sig") as f:
            return jsonify({"ok": True, "model": json.load(f)})
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/models/manifest 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "manifest failed", "detail": str(e)[:120]}), 500


@app.route("/api/models/<model_id>/download", methods=["GET"])
def api_model_download(model_id: str):
    """模型文件下载（文件白名单 = manifest 声明的文件，防路径穿越）"""
    try:
        mp = _model_manifest_path(model_id)
        if not mp or not os.path.isfile(mp):
            return jsonify({"ok": False, "error": "model not found"}), 404
        with open(mp, "r", encoding="utf-8-sig") as f:
            man = json.load(f)
        file_names = {f.get("path", "").strip("/") for f in man.get("files", [])}
        fname = (request.args.get("file", "") or "").strip("/")
        if fname not in file_names:
            return jsonify({"ok": False, "error": "unknown file"}), 404
        files_dir = os.path.join(_MODEL_REPO_DIR, model_id, "files")
        fp = os.path.join(files_dir, fname)
        if not os.path.isfile(fp):
            return jsonify({"ok": False, "error": "file missing"}), 404
        return send_from_directory(files_dir, fname, as_attachment=True)
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/models/download 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "download failed", "detail": str(e)[:120]}), 500

# ═══════════════════════════════════════════
# 文件接入与分层处理（专项 2026-08-21：手机端文件上传/分析/处理/输出）
#   POST /api/file/analyze   → 通用文件上传 → 类型白名单分流分析 → 摘要级结果
#   GET  /api/file/export    → 分析结果导出（md/txt/json，analysis_id 白名单防穿越）
#   POST /api/file/generate  → 外部模型生成文档 → md 落盘（doc_id 返回）
#   GET  /api/file/dataset   → 精炼数据包导出（kind 白名单）
# 硬约束：L8（能力缺失降级仅元数据）/ L12（零新依赖零公网）/ 脱敏（只存摘要级）
# ═══════════════════════════════════════════
@app.route("/api/wholebrain/status", methods=["GET"])
def api_wholebrain_status():
    """双端对齐状态：电脑侧系统版本 + 全脑包清单 + 手机算力匹配决策"""
    try:
        from common.L5_2_services.api.servers.whole_brain_transfer import WholeBrainTransfer
        svc = WholeBrainTransfer.get_instance()
        phone_cap = None
        ram = request.args.get("ram")
        engines = request.args.get("engines")
        gpu = request.args.get("gpu_family", "none")
        if ram:
            phone_cap = {
                "available_ram_mb": int(float(ram) * 1024),
                "engines": [e for e in (engines or "cpu").split(",") if e],
                "gpu_family": gpu,
            }
        return jsonify(svc.align(phone_cap))
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/wholebrain/status 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "wholebrain status failed",
                        "detail": str(e)[:120]}), 500


@app.route("/api/wholebrain/publish", methods=["POST"])
def api_wholebrain_publish():
    """把最新全脑 checkpoint 打包注册进 model_repo（无产物 → 404 如实，L8）"""
    try:
        from common.L5_2_services.api.servers.whole_brain_transfer import WholeBrainTransfer
        svc = WholeBrainTransfer.get_instance()
        man = svc.publish_latest()
        if man is None:
            return jsonify({"ok": False, "error": "no whole brain checkpoint",
                            "detail": "data/checkpoints 无 whole_brain_v*.wbc 产物（如实）"}), 404
        return jsonify({"ok": True, "model": man})
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/wholebrain/publish 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "publish failed", "detail": str(e)[:120]}), 500

@app.route("/api/user/history", methods=["GET"])
@require_auth
def api_get_history():
    limit = int(request.args.get("limit", 30))
    history = UserData.load_chat_history(g.token, limit)
    return jsonify({"ok": True, "history": history})

@app.route("/api/user/history", methods=["DELETE"])
@require_auth
def api_clear_history():
    UserData.clear_chat(g.token)
    return jsonify({"ok": True})

# ═══════════════════════════════════════════
# 聊天 API
# ═══════════════════════════════════════════
@app.route("/api/chat", methods=["POST"])
@require_auth
def chat_api():
    data = request.get_json() or {}
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "empty"}), 400

    # 加载用户认知状态
    cs = UserData.load_cognitive(g.token)
    cognitive.update(cs)

    result = route_nl(text)

    # 保存聊天和认知
    UserData.save_chat(g.token, "user", "chat", text)
    UserData.save_chat(g.token, "system", result.get("type", "general"),
                        result.get("text", ""), result.get("extra", ""))
    UserData.save_cognitive(g.token, cognitive)

    # 桌宠隔线蒸馏：本轮对话回流沉淀池（interaction 样本；L8 失败静默）
    _pet_record_dialogue(text, result.get("text", ""))

    result["user"] = g.user
    return jsonify(result)

# ═══════════════════════════════════════════
# 桌宠隔线蒸馏端点（P2 · 2026-08-25）
#   /api/pet/ingest         前端桌宠交互采集钩子（poke/idle/emotion → 沉淀池）
#   /api/pet/teacher        触发外部 teacher 模型生成信号并沉淀（kind=teacher）
#   /api/pet/distill/status 蒸馏激活状态/沉淀池统计（前端/诊断用）
# 硬约束：L8（蒸馏未启用/依赖不可用 → 如实 ok=False + error，不 crash）。
# ═══════════════════════════════════════════
@app.route("/api/discover")
def discover_api():
    """手机端地址探测端点 — 服务发现层（2026-08-21）

    App probe() 用 GET /api/discover 验证地址有效性（status 200 + ok=true），
    自动扫描/手动保存地址后必须返回本结构，否则 App 判定"地址无效"。
    与 /api/status 语义一致，专供地址探测（轻量不查模块）。
    """
    try:
        from common.L1_0_definitions.version import VERSION
    except ImportError:
        VERSION = "0.0.0"
    return jsonify({
        "ok": True,
        "service": "tiandao",
        "server": f"天道 v{VERSION}",
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    })

@app.route("/api/status")
def status_api():
    try:
        from common.L1_0_definitions.version import VERSION
    except ImportError:
        VERSION = "0.0.0"
    try:
        reasoner_ok = bool(_reasoner.is_available())
    except Exception:
        reasoner_ok = False
    # P1 统一接入层：endpoint_status 面板（L8：注册表异常 → 如实登记，不影响主状态）
    endpoint_status = {}
    endpoint_ok = True
    try:
        from common.L4_0_engines.cognitive.model_access import ModelEndpointRegistry
        _report = ModelEndpointRegistry.get_instance().get_activation_report()
        endpoint_status = _report.get("endpoint_status", {})
        endpoint_ok = bool(_report.get("ok", True))
    except Exception as e:
        endpoint_status = {"error": f"注册表读取失败: {str(e)[:80]}"}
        endpoint_ok = False
    return jsonify({
        "ok": True,
        "server": f"天道 v{VERSION}",
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "modules": {
            "tools": len(_tool_registry.list_tools()),
            "reasoner": _reasoner.BACKEND_NAME,
            "reasoner_available": reasoner_ok,
        },
        "endpoint_status": endpoint_status,
        "endpoint_ok": endpoint_ok,
    })

# ═══════════════════════════════════════════
# 前端运行时接口（React 壳 ChatPage 依赖，自洽补齐）
#   - /api/system/ping    在线检测（心跳）
#   - /api/tunnel/*       公网隧道占位（项目未启用，返回明确状态避免 404）
#   - /api/stream/chat    SSE 流式对话（复用 route_nl，text/mini_status/done/error）
# ═══════════════════════════════════════════

def _sse(data: dict) -> str:
    import json as _json
    return f"data: {_json.dumps(data, ensure_ascii=False)}\n\n"


@app.route("/api/system/ping")
def system_ping():
    """在线检测端点 — 前端心跳用

    对齐 workstation.html 字段结构。本 chat server 不加载全脑模型，
    故 brain/model/vs/loop_ready 恒 False，仅上报 ws_ready 与 uptime。
    """
    return jsonify({
        "ok": True,
        "time": time.time(),
        "uptime": time.time() - _chat_server_started_at,
        "ws_ready": True,
        "vs_ready": False,
        "loop_ready": False,
        "brain_ready": False,
        "model_ready": False,
    })


@app.route("/api/tunnel/status")
def tunnel_status():
    """公网隧道状态（2026-08-22 接真实 TunnelManager，替代原占位）"""
    try:
        from common.L2_0_tools.communication.networking.tunnel_manager import (
            TunnelManager, _load_tunnel_config)
        cfg = _load_tunnel_config()
        st = TunnelManager.get_instance().get_status()
        st["configured"] = bool(cfg.get("enabled", False))
        st["default_port"] = int(cfg.get("default_port", 5050))
        return jsonify({"ok": True, "data": st})
    except Exception as _e:  # noqa: BLE001 — L8
        return jsonify({"ok": False, "error": f"隧道状态查询失败: {_e}"}), 500


@app.route("/api/tunnel/start", methods=["POST"])
def tunnel_start():
    """手动启用公网隧道（配置驱动；已在运行则返回现有 URL）"""
    try:
        from common.L2_0_tools.communication.networking.tunnel_manager import (
            TunnelManager)
        tm = TunnelManager.get_instance()
        if tm.get_status().get("active"):
            return jsonify({"ok": True, "data": tm.get_status()})
        info = tm.start()
        if info and getattr(info, "public_url", ""):
            return jsonify({"ok": True,
                            "data": {"active": True,
                                     "public_url": info.public_url}})
        return jsonify({"ok": False,
                        "error": getattr(info, "error", "无可用隧道工具")}), 503
    except Exception as _e:  # noqa: BLE001 — L8
        return jsonify({"ok": False, "error": f"隧道启动失败: {_e}"}), 500


@app.route("/api/tunnel/stop", methods=["POST"])
def tunnel_stop():
    """停止公网隧道（L8：未在运行 → 幂等返回）"""
    try:
        from common.L2_0_tools.communication.networking.tunnel_manager import (
            TunnelManager)
        TunnelManager.get_instance().stop()
        return jsonify({"ok": True, "data": {"active": False}})
    except Exception as _e:  # noqa: BLE001 — L8
        return jsonify({"ok": False, "error": f"隧道停止失败: {_e}"}), 500


@app.route("/api/stream/chat", methods=["POST"])
def stream_chat():
    """流式对话 — 统一走 route_nl（内部全脑模型 → teacher → Agent → 兜底）

    SSE 事件协议（与 5051 stream server 对齐，前端 ChatPage 解析）：
      - text       : 核心回复
      - mini_status: 极简认知状态（energy/attention/entropy/eci）
      - surface    : Agent 主动卡片（Scene 声明式：任务执行摘要/意图，rev 单调递增）
      - done       : 流结束标记
      - error      : 错误信息
    """
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "empty"}), 400

    def generate():
        try:
            # ── Agent 主动卡片 · 阶段一：非闲聊请求先上"执行中"卡（Agent 主动上台）──
            _tl = (text or "").strip().lower()
            _may_task = (_tl not in _CHAT_KEYWORDS) and len(_tl) >= 4
            _card_live = False
            if _may_task:
                _scene_rev[0] += 1
                yield _sse({"type": "surface", "rev": _scene_rev[0], "ops": [{
                    "op": "upsert",
                    "surface": {
                        "id": "agent-task",
                        "kind": "text",
                        "data": {"title": "Agent 任务", "body": "正在解析意图并执行…"},
                        "intent": "inform",
                    },
                }]})
                _card_live = True

            result = route_nl(text)
            reply = result.get("text") or ""
            # 桌宠隔线蒸馏：本轮对话回流沉淀池（interaction 样本；L8 失败静默）
            _pet_record_dialogue(text, reply)
            # 桌宠流式形象表达：认知状态/回复语义 → 前端表情（L8：推导失败/无显著表情则跳过）
            _expr = _derive_pet_expression(reply, result.get("cognitive"))
            if _expr and _expr.get("mood", "calm") != "calm":
                yield _sse({"type": "emotion", "mood": _expr["mood"],
                            "intensity": _expr.get("intensity", 0.5),
                            "muscles": _expr.get("muscles", {})})
            if reply:
                yield _sse({"type": "text", "content": reply})
            else:
                yield _sse({"type": "text", "content": "（无输出）"})
            # 桌宠流式特殊姿态（laugh/think/wave/sleep/heart）在 text 之后发射，
            # 避免被 text 触发的 talk 姿态覆盖；idle/talk 交由 text 事件自行处理。
            if _expr and _expr.get("pose", "idle") not in ("idle", "talk"):
                yield _sse({"type": "motion", "pose": _expr["pose"], "duration": 2.0})

            # ── Agent 主动卡片 · 阶段二：Agent 产出结构化状态 → 摘要卡；否则清台 ──
            _ops = []
            _agent = result.get("agent")
            if isinstance(_agent, dict) and result.get("type") == "agent":
                _metrics = []
                if _agent.get("iterations") is not None:
                    _metrics.append({"label": "迭代轮次", "value": str(_agent["iterations"]), "unit": "轮"})
                if _agent.get("tool_calls") is not None:
                    _metrics.append({"label": "工具调用", "value": str(_agent["tool_calls"]), "unit": "次"})
                _budget = _agent.get("budget")
                if isinstance(_budget, dict):
                    _metrics.append({"label": "预算", "value": str(_budget.get("used", 0)), "unit": "轮"})
                elif _budget is not None:
                    _metrics.append({"label": "预算", "value": str(_budget), "unit": ""})
                if _agent.get("session_id"):
                    _metrics.append({"label": "会话", "value": str(_agent["session_id"])[:8], "unit": ""})
                if _metrics:
                    _ops.append({"op": "upsert", "surface": {
                        "id": "agent-task",
                        "kind": "metric",
                        "data": {"title": "任务执行摘要", "metrics": _metrics},
                        "intent": "inform",
                    }})
                _card_live = False
            if _card_live:
                # Agent 未产出结构化结果（兜底/失败）→ 移除执行中卡片
                _ops.append({"op": "remove", "id": "agent-task"})
                _card_live = False
            _intent = result.get("intent")
            if _intent:
                _ops.append({"op": "upsert", "surface": {
                    "id": "agent-intent",
                    "kind": "text",
                    "data": {"title": "意图识别", "body": str(_intent)[:200]},
                    "intent": "ambient",
                }})
            if _ops:
                _scene_rev[0] += 1
                yield _sse({"type": "surface", "rev": _scene_rev[0], "ops": _ops})

            # 认知状态：route_nl 已把全局 cognitive 快照进 result["cognitive"]
            cs = result.get("cognitive") or cognitive
            # [L2 具身感知反馈] energy/attention/entropy 读全脑系统级认知状态（感知→认知矩阵），
            # 读不到回退静态 cognitive（L8 零回归）
            try:
                from common.L5_2_services.api.servers.chat_helpers import get_live_cognitive as _glc
                _live = _glc()
                energy = float(_live.get("energy", 0.0))
                attention = float(_live.get("attention", 0.0))
                entropy = float(_live.get("entropy", 0.5))
            except Exception:
                energy = float(cs.get("energy", 0.0))
                attention = float(cs.get("attention", 0.0))
                entropy = float(cs.get("entropy", 0.5))
            # ECI 整合度代理：energy/attention 几何均值（0..1）
            try:
                eci = round((energy * attention) ** 0.5, 3)
            except Exception:
                eci = 0.0
            yield _sse({
                "type": "mini_status",
                "energy": round(energy, 3),
                "attention": round(attention, 3),
                "entropy": round(entropy, 3),
                "eci": eci,
                "regions_active": 0,
                "regions_total": 0,
                "perception": (cs.get("perception") or {}).get("summary", ""),
            })
            yield _sse({"type": "done"})
        except Exception as e:
            yield _sse({"type": "error", "message": str(e)})

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ═══════════════════════════════════════════
# 整体装配：桥接 stream_server 专属路由 → 本 app（统一 5050 出口）
# ═══════════════════════════════════════════
# 断点背景（2026-08-22 整体装配合一）：
#   thoughts.py / dashboard.py / user_api.py 的路由全部用 @app.route 注册在
#   stream_server_core.app（L4 core 的独立 Flask 实例），而线上 5050 跑的是本
#   chat app → 手机端协议（/api/thought/*）、智能体三件套（skill/events/tools）、
#   认知状态等端点线上 404/405，仅 test_client 可见。此处显式 import 触发注册后，
#   将本 app 缺失的路由桥接过来，实现单进程统一出口（整体装配合一）。
# [P168] 桥接函数已提取到 chat_bridge.py；服务入口也在此模块的 main() 中。
if __name__ == "__main__":
    from common.L5_2_services.api.servers.chat_bridge import main as _cb_main
    _cb_main()

