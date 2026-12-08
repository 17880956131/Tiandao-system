# -*- coding: utf-8 -*-
"""
天道聊天后端 — 宠物路由 Blueprint
================================================
pet_routes: 桌宠相关 API 路由

提取自 chat.py（P168 长文件拆分，2026-09-19）
原位置：src/common/L5_2_services/api/servers/chat.py 行 1024-1193
"""
import logging
import os
import time

import json
from flask import Blueprint, request, jsonify, Response

# [P500 修复] 蒸馏单例懒装配：PetDistiller 是 BaseSingleton，应由 _get_pet_distiller 装配
# （读 app.config["_pet_distiller"] 无人写入 → disabled；改走单例懒装配接入蒸馏沉淀池）
from common.L5_2_services.api.servers.chat_helpers import _get_pet_distiller


pet_bp = Blueprint("pet", __name__)
_logger = logging.getLogger(__name__)


def _pet_sensor_has(p: dict, key: str) -> bool:
    """[P503] 感知字段安全判断——vision/audio/touch 可能为 numpy 数组（video_bridge
    get_sensory_vector 返回向量），bool(array) 歧义异常。用 size/非空判断。"""
    v = p.get(key)
    if v is None:
        return False
    if hasattr(v, "size"):  # numpy 数组/张量
        return getattr(v, "size", 0) > 0
    if isinstance(v, (list, tuple, dict, str)):
        return bool(v)
    return bool(v)


# ── [P499 P2] tool→avatar 动作闭环：任务/工具执行结果 → 形象动作（配置驱动） ──
_TOOL_POSE_CACHE = {"cfg": None, "ts": 0.0}


def _tool_pose_cfg() -> dict:
    """读 configs/world/avatar_poses.yaml 的 tool_avatar_poses 段（60s 缓存）。

    红线（P499）：动作映射不硬编码，一律走配置。
    L8：配置缺失/未启用/加载失败 → 返回 {}，SSE 不推 motion（零回归）。
    """
    try:
        now = time.time()
        if _TOOL_POSE_CACHE["cfg"] is not None and now - float(_TOOL_POSE_CACHE["ts"]) < 60:
            return _TOOL_POSE_CACHE["cfg"]
        from common.L3_0_base.config.config_router import load_yaml_config
        cfg = load_yaml_config("world/avatar_poses") or {}
        sec = cfg.get("tool_avatar_poses") if isinstance(cfg, dict) else None
        if not isinstance(sec, dict) or not sec.get("enabled", False):
            sec = {}
        _TOOL_POSE_CACHE.update(cfg=sec, ts=now)
        return sec
    except Exception as e:  # noqa: BLE001 — L8
        _logger.debug("tool→avatar 映射配置读取失败: %s", str(e)[:80])
        return {}


def _tool_pose_for(task: dict) -> dict:
    """任务结果 → motion 事件（pose/duration/source）；无映射返回 {}（不猜、不推假动作）。"""
    sec = _tool_pose_cfg()
    if not sec:
        return {}
    kind = str((task or {}).get("kind") or "")
    rule = (sec.get("mapping") or {}).get(kind)
    if not isinstance(rule, dict):
        return {}
    pose = str(rule.get("dry_run_pose") or "") if task.get("dry_run") else str(rule.get("pose") or "")
    if not pose:
        return {}
    try:
        dur = float(rule.get("duration") or sec.get("default_duration_s", 2.2))
    except Exception:  # noqa: BLE001
        dur = 2.2
    return {"type": "motion", "pose": pose, "duration": dur, "source": "tool:" + kind}



# 本地表演库（零网络 L12）—— 每个表演 = 事件流序列，含讲笑话/问候/撒娇/整活
_PET_SHOWS: dict = {
    "joke": [
        {"type": "motion", "pose": "talk", "duration": 1.0},
        {"type": "emotion", "mood": "happy", "intensity": 0.8, "blend": 0.5},
        {"type": "voice", "phase": "start", "voice": "piper", "sample_rate": 16000},
        {"type": "text", "content": "有一天小豆坐电梯，结果电梯说：超载啦！小豆疑惑：我就一个人呀？电梯答：你带着一身可爱，当然超载！"},
        {"type": "text", "content": "哈哈哈，逗你玩的～要不要再来一个？"},
        {"type": "mini_status", "energy": 0.85, "attention": 0.8, "entropy": 0.3, "eci": 0.8, "regions_active": 4, "regions_total": 8},
        {"type": "motion", "pose": "laugh", "duration": 1.6},
        {"type": "voice", "phase": "end"},
        {"type": "done"},
    ],
    "greet": [
        {"type": "motion", "pose": "wave", "duration": 1.2},
        {"type": "emotion", "mood": "happy", "intensity": 0.6, "blend": 0.4},
        {"type": "voice", "phase": "start", "voice": "piper", "sample_rate": 16000},
        {"type": "text", "content": "嗨！我在呢～今天有没有什么好玩的事，想讲给我听呀？"},
        {"type": "text", "content": "你要是没想好，我正好有个小笑话想送给你哦。"},
        {"type": "mini_status", "energy": 0.7, "attention": 0.9, "entropy": 0.35, "eci": 0.75, "regions_active": 3, "regions_total": 8},
        {"type": "motion", "pose": "think", "duration": 1.1},
        {"type": "voice", "phase": "end"},
        {"type": "done"},
    ],
    "curl": [
        {"type": "motion", "pose": "idle", "duration": 0.8},
        {"type": "emotion", "mood": "happy", "intensity": 0.7, "blend": 0.6},
        {"type": "voice", "phase": "start", "voice": "piper", "sample_rate": 16000},
        {"type": "text", "content": "我最近可勤奋啦，每天都在偷偷学新东西，就为了能多懂你一点点哦～"},
        {"type": "text", "content": "你说，我是不是最贴心的桌宠呀？"},
        {"type": "mini_status", "energy": 0.75, "attention": 0.85, "entropy": 0.4, "eci": 0.7, "regions_active": 3, "regions_total": 8},
        {"type": "motion", "pose": "heart", "duration": 1.5},
        {"type": "voice", "phase": "end"},
        {"type": "done"},
    ],
}


@pet_bp.route("/api/pet/ingest", methods=["POST"])
def api_pet_ingest():
    """前端桌宠交互采集钩子：把行为/台词写入蒸馏沉淀池。"""
    try:
        # 从主 app 获取 distiller（[P500] 改走单例懒装配，读 app.config 无人写入→disabled）
        d = _get_pet_distiller()
        if d is None:
            return jsonify({"ok": False, "error": "pet distiller disabled"}), 503
        data = request.get_json(silent=True) or {}
        context = data.get("context") or ""
        text = data.get("text") or ""
        kind = data.get("kind") or "interaction"
        if not str(text).strip():
            return jsonify({"ok": False, "error": "text required"}), 400
        ok = d.record_rollout(context, text, kind=kind)
        if not ok:
            return jsonify({"ok": False, "error": "ingest failed"}), 500
        _rep = d.get_activation_report()
        return jsonify({"ok": True,
                        "records": (_rep.get("rollout", {}) or {}).get("records", 0)})
    except Exception as e:
        _logger.warning("api/pet/ingest 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "ingest failed",
                        "detail": str(e)[:120]}), 500


@pet_bp.route("/api/pet/teacher", methods=["POST"])
def api_pet_teacher():
    """触发外部 teacher 模型生成信号并沉淀。"""
    try:
        # [P500] 单例懒装配接入蒸馏（读 app.config 无人写入→disabled）
        d = _get_pet_distiller()
        if d is None:
            return jsonify({"ok": False, "error": "pet distiller disabled"}), 503
        data = request.get_json(silent=True) or {}
        context = data.get("context") or ""
        if not str(context).strip():
            return jsonify({"ok": False, "error": "context required"}), 400
        text = d.teacher_gen(
            context,
            max_tokens=data.get("max_tokens"),
            temperature=data.get("temperature"),
        )
        if not text:
            return jsonify({"ok": False, "error": "teacher unavailable",
                            "reason": d.failed_reason or "teacher endpoint 未配置/不可用"}), 503
        ok = d.record_rollout(context, text, kind="teacher")
        return jsonify({"ok": ok, "text": text})
    except Exception as e:
        _logger.warning("api/pet/teacher 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "teacher failed",
                        "detail": str(e)[:120]}), 500


@pet_bp.route("/api/pet/distill/status", methods=["GET"])
def api_pet_distill_status():
    """桌宠蒸馏激活状态/沉淀池统计。"""
    # [P500] 单例懒装配接入蒸馏（读 app.config 无人写入→disabled）
    d = _get_pet_distiller()
    if d is None:
        return jsonify({"ok": False, "module": "PetDistiller", "error": "disabled"})
    return jsonify({"ok": True, "report": d.get_activation_report()})


@pet_bp.route("/api/pet/avatar", methods=["GET"])
def api_pet_avatar():
    """自我形象签名（Tier 1 世界模型驱动形象）。"""
    try:
        from common.L4_0_engines.cognitive.avatar_self_params import SelfAvatarIdentity
        params = SelfAvatarIdentity.get_instance().derive_params()
        if not params.get("enabled"):
            return jsonify({"ok": True, "enabled": False, "params": {}})
        return jsonify({"ok": True, "enabled": True, "params": params})
    except Exception as e:
        _logger.warning("api/pet/avatar 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "enabled": False, "error": str(e)[:120]}), 500


@pet_bp.route("/api/pet/sense", methods=["POST"])
def api_pet_sense():
    """[L2 具身感知] 桌宠感官上报：触觉(戳戳)/听觉(语音文本)/视觉(描述) → 写入全脑 cognitive 感知摘要。

    这是"渗透进全脑"的轻量入口：感官语义写进 cognitive["perception"]，随 route_nl 的
    cognitive 快照与 SSE mini_status 一起流向前端形象。真正的神经感知（SpikeTrain 编码
    → feed_perception → 意识 daemon）由 system_orchestrator 的感知循环承载。
    """
    try:
        data = request.get_json(silent=True) or {}
        from common.L5_2_services.api.servers.chat_helpers import cognitive
        p = dict(cognitive.get("perception") or {})
        for k in ("vision", "audio", "touch"):
            v = str(data.get(k) or "").strip()
            if v:
                p[k] = v
        parts = []
        for k, label in (("vision", "视觉"), ("audio", "听觉"), ("touch", "触觉")):
            if p.get(k):
                parts.append(f"{label}:{p[k]}")
        p["summary"] = "；".join(parts)
        cognitive["perception"] = p
        return jsonify({"ok": True, "perception": p})
    except Exception as e:
        _logger.warning("api/pet/sense 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": str(e)[:120]}), 500


def _refresh_env_perception(p: dict) -> dict:
    """[P560 2026-10-07] 环境感知桥接：无摄像头/麦克风硬件时，用鼠标活动 + 系统环境
    补全感知摘要（vision/audio 如实标不可用）。L8：任一步失败静默，零回归。"""
    try:
        from datetime import datetime as _dt
        p = dict(p or {})
        env = dict(p.get("environment") or {})
        env["time"] = _dt.now().strftime("%Y-%m-%d %H:%M:%S")
        env["weekday"] = _dt.now().strftime("%A")
        p["environment"] = env
        # 鼠标位置（pynput 可选；失败静默 → touch 保持原样）
        try:
            from pynput.mouse import Controller as _Mc
            pos = _Mc().position
            p["touch"] = {"x": int(pos[0]), "y": int(pos[1]), "source": "mouse"}
        except Exception as e:
            _logger.debug("_refresh_env_perception 操作失败: %s", e)
        if not p.get("vision"):
            p["vision"] = {"available": False, "reason": "no_camera_hardware"}
        if not p.get("audio"):
            p["audio"] = {"available": False, "reason": "no_mic_driver"}
        return p
    except Exception:  # noqa: BLE001 — L8
        return p or {}


@pet_bp.route("/api/pet/perception", methods=["GET"])
def api_pet_perception():
    """返回全脑当前感知摘要（视觉/听觉/触觉 → 全脑感受到什么）。"""
    try:
        from common.L5_2_services.api.servers.chat_helpers import cognitive
        p = _refresh_env_perception(cognitive.get("perception") or {})
        # 写回认知缓存（SSE mini_status 等消费端可见）
        try:
            cognitive["perception"] = p
        except Exception as e:
            _logger.debug("api_pet_perception 操作失败: %s", e)
        return jsonify({"ok": True, "perception": p})
    except Exception as e:
        _logger.warning("api/pet/perception 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": str(e)[:120]}), 500


@pet_bp.route("/api/pet/cleanup", methods=["GET", "POST"])
def api_pet_cleanup():
    """[P460 阶段二·系统任务能力] 清理 C 盘（临时文件）。

    GET = 扫描预览（dry_run）；POST 传 {"dry_run": false} = 实际清理。
    只清理用户级临时目录（%TEMP%/%LOCALAPPDATA%\\Temp），安全、默认不删。
    """
    try:
        # [P460] 委托 L4 天道系统工具（形象工程不自己实现清理，只委托）
        from common.L4_0_engines.agents.tools.system_ops import execute_cleanup
        dry_run = True
        if request.method == "POST":
            body = request.get_json(silent=True) or {}
            dry_run = bool(body.get("dry_run", True))
        min_age = int(request.args.get("min_age_days") or request.args.get("min_age", 0) or 0)
        result = execute_cleanup(dry_run=dry_run, min_age_days=min_age)
        # [P460 阶段三·联动演绎] 任务结果写进 cognitive["task"] → SSE 推 task_result → 前端形象表达
        try:
            from common.L5_2_services.api.servers.chat_helpers import cognitive
            cognitive["task"] = {
                "kind": "cleanup",
                "ok": bool(result.get("ok", False)),
                "dry_run": dry_run,
                "summary": (f"清理完成，释放 {result.get('freed_human', '')}" if not dry_run
                            else f"扫描到 {result.get('total_human', '')} 临时文件"),
                "total": result.get("total_human", ""),
                "freed": result.get("freed_human", ""),
            }
        except Exception as e:
            _logger.debug("api_pet_cleanup 操作失败: %s", e)
        return jsonify(result)
    except Exception as e:
        _logger.warning("api/pet/cleanup 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": str(e)[:120]}), 500


@pet_bp.route("/api/pet/events", methods=["GET"])
def api_pet_events():
    """[实时] 桌宠认知状态 SSE 事件流：后端认知/任务状态变化 → 前端形象毫秒级表达。

    把前端 4-5s 轮询升级为服务端主动推送：本端点持续推送当前认知 mini_status
    （energy/attention/entropy/eci/perception），前端 fetch+ReadableStream 订阅，
    收到事件即驱动形象（EVOL.absorb → CHAR/NERVES/粒子）。与 chat.py 对话流互补，
    覆盖对话之外的持续状态变化；任务完成时也可在此事件流中追加事件。
    """
    def gen():
        from common.L5_2_services.api.servers.chat_helpers import cognitive
        last = None
        last_task = None
        _pose_tick = 0
        try:
            while True:
                cs = dict(cognitive)
                try:
                    energy = float(cs.get("energy", 0.0))
                    attention = float(cs.get("attention", 0.0))
                    entropy = float(cs.get("entropy", 0.5))
                    eci = round((energy * attention) ** 0.5, 3)
                except Exception:
                    energy, attention, entropy, eci = 0.0, 0.0, 0.5, 0.0
                # [P499 P2.5] 脑状态→pose 自主投影：复用 dashboard_extended._read_brain_pose
                # （配置驱动 configs/world/avatar_poses.yaml，L8 失败不推送 pose，零回归）
                pose_name, pose_intensity = "", 0.0
                if _pose_tick % 5 == 0:  # 每 5s 采样一次（避免每 1s 读认知态开销）
                    try:
                        from common.L5_2_services.api.stream.server.dashboard_extended import (
                            _read_brain_pose)
                        _pi = _read_brain_pose() or {}
                        pose_name = str(_pi.get("pose") or "")
                        pose_intensity = float(_pi.get("intensity", 0.0) or 0.0)
                    except Exception:  # noqa: BLE001 — L8
                        pose_name, pose_intensity = "", 0.0
                _pose_tick += 1
                snap = {
                    "energy": round(energy, 3),
                    "attention": round(attention, 3),
                    "entropy": round(entropy, 3),
                    "eci": eci,
                    "perception": (cs.get("perception") or {}).get("summary", ""),
                    "pose": pose_name,
                    "pose_intensity": round(pose_intensity, 3),
                }
                if snap != last:
                    last = snap
                    yield "data: " + json.dumps({"type": "mini_status", **snap},
                                                ensure_ascii=False) + "\n\n"
                # [P460 阶段三·联动演绎] 任务结果变化 → 推 task_result 事件 → 前端形象表达
                task = cs.get("task")
                if task and task != last_task:
                    last_task = dict(task)
                    yield "data: " + json.dumps({"type": "task_result", **task},
                                                ensure_ascii=False) + "\n\n"
                    # [P499 P2] 动作闭环：工具结果 → 动作事件（配置驱动；无映射不推）
                    mv = _tool_pose_for(task)
                    if mv:
                        yield "data: " + json.dumps(mv, ensure_ascii=False) + "\n\n"
                time.sleep(1.0)
        except GeneratorExit as e:
            _logger.debug("gen 操作失败: %s", e)
    resp = Response(gen(), mimetype="text/event-stream")
    resp.headers["Cache-Control"] = "no-cache"
    resp.headers["X-Accel-Buffering"] = "no"
    resp.headers["Connection"] = "keep-alive"
    return resp


@pet_bp.route("/api/pet/auto", methods=["GET"])
def api_pet_auto():
    """小豆自主表演：返回一段随机表演事件流。"""
    try:
        import random
        kind = request.args.get("kind") or random.choice(list(_PET_SHOWS.keys()))
        show = _PET_SHOWS.get(kind)
        if not show:
            return jsonify({"ok": False, "error": "unknown_kind",
                            "kinds": list(_PET_SHOWS.keys())}), 404
        events = [dict(e) for e in show]
        if kind == "joke" and random.random() < 0.5:
            skin = random.choice(["星光", "樱花"])
            events.insert(3, {"type": "surface", "rev": int(time.time()),
                              "ops": [{"op": "upsert", "surface": {
                                  "id": "character-skin", "kind": "skin",
                                  "data": {"skin": skin, "palette": ["#f472b6", "#fda4af"] if skin == "樱花" else ["#7c5cfc", "#22d3ee"]},
                                  "intent": "ambient"}}]})
        return jsonify({"ok": True, "kind": kind, "events": events})
    except Exception as e:
        _logger.warning("api/pet/auto 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "auto failed",
                        "detail": str(e)[:120]}), 500


# ── [P453 2026-10-02] 可微画笔生成桌宠形象帧 ──
# 流程二：后端可微形象生成服务 —— 按 mood/pose 用可微画笔渲染桌宠形象帧。
# 复用 diff_brush（pet_avatar_brush）渲染桌宠形象，L8：torch/PIL 不可用 → 503 降级。

_MOOD_TINT = {
    # mood → 主色调（RGB），渲染形象帧叠加色（pet_expression 白名单 mood）
    "happy": (255, 180, 180),
    "calm": (150, 200, 230),
    "serious": (120, 130, 200),
    "curious": (150, 210, 170),
    "sleepy": (140, 160, 200),
    "laugh": (255, 210, 150),
}


def _pet_avatar_root() -> str:
    """项目根（pet_routes.py 上溯 6 层到 Tiandao-system）。"""
    return os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))))))


def _render_pet_avatar(mood: str, pose: str):
    """桌宠形象帧：优先高清生成解码器（真实清晰），权重缺失降级可微画笔笔触。"""
    from common.L5_2_services.api.servers.pet_avatar_gen import (
        render_pet_avatar_hd,
    )
    img = render_pet_avatar_hd()
    if img is None:
        img = _render_pet_brush()  # 降级：训练笔触 + 高清重采样
    return _tint(img, mood)


def _render_pet_brush():
    """可微画笔笔触渲染桌宠形象帧（降级路径）→ PIL Image(256²)。"""
    import yaml
    from common.L4_1_models.cognitive.painting.pet_avatar_brush import (
        PetAvatarBrushOptimizer,
    )
    cfg_path = os.path.join(_pet_avatar_root(), "configs", "services",
                            "training", "unified", "unified_training.yaml")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    avatar_cfg = dict(cfg.get("pet_avatar_brush") or {})
    avatar_cfg.setdefault("canvas_size", [64, 64])
    avatar_cfg.setdefault("n_strokes", 96)
    comp = PetAvatarBrushOptimizer(**avatar_cfg)
    _load_pet_brush(comp)  # [P453] 加载训练笔触权重（逼近桌宠形象）；无则当前笔触
    canvas = comp.brush.render_at(256, 256).detach().cpu().clamp(0, 1)
    arr = (canvas[0].permute(1, 2, 0).numpy() * 255).astype("uint8")
    from PIL import Image
    return Image.fromarray(arr, "RGB")


_PET_BRUSH_WEIGHT = os.path.join(_pet_avatar_root(), "data", "checkpoints",
                                 "pet_avatar_brush.pt")


def _load_pet_brush(comp) -> None:
    """加载训练好的桌宠形象笔触权重；不存在/失败 → 保持当前（L8 不崩）。"""
    try:
        import torch
        if os.path.exists(_PET_BRUSH_WEIGHT):
            comp.brush.load_state_dict(
                torch.load(_PET_BRUSH_WEIGHT, map_location="cpu"))
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("桌宠笔触权重加载失败: %s", str(e)[:120])


def _tint(img, mood: str):
    """mood 主色调加权叠加（渲染形象帧更贴合认知状态）。未知 mood → 原样。"""
    tint = _MOOD_TINT.get(mood)
    if not tint:
        return img
    import numpy as np
    from PIL import Image
    r, g, b = tint
    a = np.asarray(img).astype("float32")
    a[..., 0] = a[..., 0] * 0.6 + r * 0.4
    a[..., 1] = a[..., 1] * 0.6 + g * 0.4
    a[..., 2] = a[..., 2] * 0.6 + b * 0.4
    return Image.fromarray(a.clip(0, 255).astype("uint8"))


@pet_bp.route("/api/pet/image", methods=["GET"])
def api_pet_image():
    """[P454] 生成桌宠形象帧。传 cognition(attention/energy/entropy/eci) →
    液态神经形象（认知调制 latent 逐像素重建）；否则透明皮肤帧 / 高清重建。"""
    try:
        mood = (request.args.get("mood") or "calm").lower()
        pose = (request.args.get("pose") or "idle").lower()
        skin = (request.args.get("skin") or "").strip()
        mode = (request.args.get("mode") or "").lower()
        cognition = None
        _cog = {}
        for _k in ("attention", "energy", "entropy", "eci"):
            _v = request.args.get(_k)
            if _v is not None:
                try:
                    _cog[_k] = float(_v)
                except ValueError as e:
                    _logger.debug("api_pet_image 操作失败: %s", e)
        if not _cog:
            # [P503] 液态形象回退：query 不带 cognition 时读当前认知（chat_helpers.cognitive，
            # 世界模型校正后状态），让液态神经形象随认知演化调制 latent——否则恒普通渲染。
            try:
                from common.L5_2_services.api.servers.chat_helpers import cognitive as _pet_cog
                for _k in ("attention", "energy", "entropy", "eci"):
                    _v = _pet_cog.get(_k)
                    if _v is not None:
                        try:
                            _cog[_k] = float(_v)
                        except (TypeError, ValueError) as e:
                            _logger.debug("api_pet_image 操作失败: %s", e)
            except Exception as e:
                _logger.debug("api_pet_image 操作失败: %s", e)
        if _cog:
            cognition = _cog
        import base64
        from io import BytesIO
        img = None
        if mode == "self":  # [P460 阶段三] 自我 latent → HDGen 解码（形象=全脑状态函数）
            from common.L5_2_services.api.servers.pet_avatar_gen import (
                render_pet_avatar_self,
            )
            img = render_pet_avatar_self(skin, mood, cognition)
        elif cognition:  # 液态神经形象：认知状态调制 latent 逐像素重建
            from common.L5_2_services.api.servers.pet_avatar_gen import (
                render_pet_avatar_liquid,
            )
            img = render_pet_avatar_liquid(skin, mood, cognition)
        if img is None and skin:  # 透明背景 + 皮肤配色（对齐前端 SKINS）
            from common.L5_2_services.api.servers.pet_avatar_gen import (
                render_pet_avatar,
            )
            img = render_pet_avatar(skin, mood)
        if img is None:
            img = _render_pet_avatar(mood, pose)
        buf = BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return jsonify({"ok": True, "mood": mood, "pose": pose,
                        "skin": skin, "size": list(img.size),
                        "liquid": bool(cognition),
                        "image": "data:image/png;base64," + b64})
    except Exception as e:
        _logger.warning("api/pet/image 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "avatar render failed",
                        "detail": str(e)[:120]}), 503


def _to_cognitive(raw4, prior4):
    """状态向量前4维 → 0-1 认知目标（attention/energy/entropy/eci）。

    next_state 是状态向量（非 0-1 认知量纲）：先 min-max 归一化到 0-1，
    再与当前认知先验混合（0.65 先验 / 0.35 演化目标）防过冲，前端直接消费。
    """
    lo, hi = min(raw4), max(raw4)
    span = (hi - lo) if hi > lo else 1.0
    tgt = [max(0.0, min(1.0, (v - lo) / span)) for v in raw4]
    mix = [0.65 * max(0.0, min(1.0, p)) + 0.35 * t
           for p, t in zip(prior4, tgt)]
    return {"attention": mix[0], "energy": mix[1],
            "entropy": mix[2], "eci": mix[3]}


@pet_bp.route("/api/pet/world", methods=["GET"])
def api_pet_world():
    """[P454] 全脑世界模型预测-校正驱动形象：外部环境感知 + 自身认知汇入，认知意识驱动。

    ① 状态：读全脑认知快照 cognitive（energy/attention/entropy，感知汇入点）作 8 维状态；
    ② 观测：外部环境感知（perception.vision/audio/touch/summary）编码成观测 → 卡尔曼校正(gain=True)；
    ③ 信号增强：next_state 前4维 min-max 归一化成 0-1 认知目标，前端直接消费，无需自行猜量纲。
    L8 不可用 → 503。
    """
    try:
        from common.L4_0_engines.cognitive.world_model_gateway import (
            WorldModelGateway,
        )
        from common.L5_2_services.api.servers.chat_helpers import cognitive
        wmg = WorldModelGateway.get_instance()
        action = (request.args.get("action") or "listen").lower()
        # ① 当前认知（含感知汇入）作状态
        state = [float(cognitive.get("attention", 0.5)),
                 float(cognitive.get("energy", 0.65)),
                 float(cognitive.get("entropy", 0.25)), 0.5,
                 0.5, 0.5, 0.5, 0.5]
        state = [max(0.0, min(1.0, v)) for v in state]
        # ② 外部环境感知 → 观测（卡尔曼校正，非纯预测）
        obs = None
        p = cognitive.get("perception") or {}
        has_perc = any(_pet_sensor_has(p, k) for k in
                       ("vision", "audio", "touch", "summary"))
        if not has_perc:
            # [P500] 感知校正回退：读编排器真实感知驱动认知演化——否则认知恒 0.5-0.65 不演化。
            # [P503] 优先读编排器视频感知真实向量（video_bridge.get_sensory_vector，PerceptionAdapter 桌面捕获编码），
            #         替代硬件池 screen/capture 虚拟噪声（16x16 随机，非真实内容）。
            try:
                from common.L4_0_engines.api.core_modules.stream_server_core import (
                    _get_system_singleton as _pet_get_sys,
                    _get_orchestrator as _pet_get_orch,
                )
                # [P503] 原 import common.L5_0_core.stream_server 不存在 → import 异常被 except 吞 →
                # 感知校正永不执行（恒纯预测）。改正确模块路径 + _get_orchestrator()。
                _pet_orch = _pet_get_orch() if _pet_get_orch else None
                if _pet_orch is not None:
                    # ① 真实视频感知向量（桌面捕获 → PerceptionAdapter 编码 → 意识注入）
                    _vb = getattr(_pet_orch, "_video_bridge", None)
                    if _vb is not None and getattr(_vb, "is_running", False):
                        _vec = _vb.get_sensory_vector() if hasattr(_vb, "get_sensory_vector") else None
                        if _vec is not None and getattr(_vec, "size", 0):
                            p = {"vision": _vec}
                            has_perc = True
                    # ② 降级：编排器 _collect_real_perception（硬件池音频/触觉）
                    if not has_perc and hasattr(_pet_orch, "_collect_real_perception"):
                        _pet_real = _pet_orch._collect_real_perception()
                        if _pet_real:
                            _percept = {k: _pet_real[k] for k in
                                        ("vision", "audio", "touch", "summary")
                                        if k in _pet_real}
                            if _percept:
                                p = _percept
                                has_perc = any(_pet_sensor_has(p, k) for k in
                                                ("vision", "audio", "touch"))
            except Exception as e:
                _logger.debug("api_pet_world 操作失败: %s", e)
        if has_perc:
            obs = [0.5, 0.5, 0.3, 0.5, 0.5, 0.5, 0.5, 0.5]
            if _pet_sensor_has(p, "vision"):
                obs[0] = min(1.0, obs[0] + 0.2)
                obs[2] = min(1.0, obs[2] + 0.1)
            if _pet_sensor_has(p, "audio"):
                obs[1] = min(1.0, obs[1] + 0.15)
            if _pet_sensor_has(p, "summary"):
                obs[0] = min(1.0, obs[0] + 0.1)
        res = wmg.predict_correct(state, action, obs)
        if res is None:
            return jsonify({"ok": False,
                            "error": "world model unavailable"}), 503
        nxt = res.get("next_state") or res.get("prior_state") or []
        # ③ 信号增强：next_state → 0-1 认知目标
        cog = _to_cognitive([float(v) for v in nxt[:4]], state[:4])
        return jsonify({
            "ok": True,
            "action": action,
            "cognitive": cog,                 # 0-1 认知目标（前端直接消费）
            "next_state": [float(v) for v in nxt],
            "prior_state": [float(v) for v in (res.get("prior_state") or [])],
            "uncertainty": (float(res["uncertainty"])
                            if res.get("uncertainty") is not None else 0.5),
            "gain_used": bool(res.get("gain_used", False)),
            "perception_src": bool(has_perc),
        })
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("api/pet/world 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "world model failed",
                        "detail": str(e)[:120]}), 503


# ═══════════════════════════════════════════════════════════════
#  [P1022] 养智能体数字人 — 真实成长指标（不是 XP 宠物游戏）
#  成长 = 模型真实发育（训练世代 / 知识量）+ 关系积累（互动量）+ 认知态（实时）
# ═══════════════════════════════════════════════════════════════

_GROWTH_STAGES = [(0, "幼鱼苗"), (6, "小鲸"), (13, "少年鲸"), (21, "大肥鱼")]


def _growth_stage(gen: int, inter: int) -> str:
    """成长阶段：以训练世代为主、互动量辅助（每 400 次互动折算 1 代）。"""
    score = max(int(gen), int(inter) // 400)
    name = _GROWTH_STAGES[0][1]
    for th, nm in _GROWTH_STAGES:
        if score >= th:
            name = nm
    return name


@pet_bp.route("/api/pet/growth", methods=["GET"])
def api_pet_growth():
    """养智能体数字人 — 真实成长指标。

    与"宠物 XP 游戏"的本质区别：这里每个数字都来自**模型真实发育**——
      世代 generation = 训练出过多少代权重（模型成熟度）
      知识 knowledge  = 知识图谱节点数（智慧）
      互动 bond       = 真实互动条数（关系积累）
      认知 cognition  = 实时 energy/eci（当下状态）
    """
    try:
        # 1) 模型世代（成熟度）
        gen, loss = 0, None
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            wr = load_yaml_config("weight_registry", required=False) or {}
            for _name, mm in (wr.get("models") or {}).items():
                gens = (((mm or {}).get("generational_stack") or {}).get("generations") or [])
                for g in gens:
                    try:
                        gi = int(g.get("generation", 0) or 0)
                    except Exception:  # noqa: BLE001 — L8
                        gi = 0
                    if gi > gen:
                        gen, loss = gi, g.get("loss")
        except Exception as e:
            _logger.debug("api_pet_growth 操作失败: %s", e)

        # 2) 知识量（智慧）
        nodes, kver = 0, ""
        try:
            from common.L5_0_core.path_canon import path_canon
            kpath = path_canon.canonicalize("data/knowledge/VERSIONS.json")
            with open(kpath, encoding="utf-8") as f:
                for v in ((json.load(f) or {}).get("versions") or []):
                    n = int(v.get("nodes", 0) or 0)
                    if n > nodes:
                        nodes, kver = n, str(v.get("version", ""))
        except Exception as e:
            _logger.debug("api_pet_growth 操作失败: %s", e)

        # 3) 互动量（羁绊）
        inter = 0
        try:
            from common.L5_0_core.path_canon import path_canon
            rpath = path_canon.canonicalize("data/pet_interactions/rollout.jsonl")
            with open(rpath, encoding="utf-8", errors="ignore") as f:
                inter = sum(1 for _ in f)
        except Exception as e:
            _logger.debug("api_pet_growth 操作失败: %s", e)

        # 4) 认知态（实时）
        energy, eci = 0.0, 0.0
        try:
            from common.L5_2_services.api.servers.chat_helpers import cognitive
            energy = float(cognitive.get("energy", 0.0) or 0.0)
            attention = float(cognitive.get("attention", 0.0) or 0.0)
            eci = round((energy * attention) ** 0.5, 3)
        except Exception as e:
            _logger.debug("api_pet_growth 操作失败: %s", e)

        return jsonify({
            "ok": True,
            "stage": _growth_stage(gen, inter),
            "generation": gen,
            "loss": loss,
            "knowledge_nodes": nodes,
            "knowledge_version": kver,
            "interactions": inter,
            "cognition": {"energy": round(energy, 3), "eci": eci},
            "note": "成长=模型真实发育（世代/知识）+ 关系积累（互动）+ 认知态；非 XP 游戏",
        })
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("api/pet/growth 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": str(e)[:120]}), 500


# ═══════════════════════════════════════════════════════════════
#  [P1023] 喂食闭环 — 喂的不是 XP，是"真实互动/教学数据"
#  一次喂食 = 一条真实互动入账（rollout.jsonl）→ 进蒸馏/训练管线 → 模型真学
# ═══════════════════════════════════════════════════════════════

@pet_bp.route("/api/pet/feed", methods=["POST"])
def api_pet_feed():
    """喂食：把"投喂"变成真实互动数据入账（不是发 XP 数字）。

    body: {text?: 投喂内容, kind?: food|teach|chat}
    → 写 rollout.jsonl（真实互动账本，P563/P740 数据门消费）+ 返回当前能量/羁绊。
    """
    try:
        from common.L5_0_core.path_canon import path_canon
        body = request.get_json(silent=True) or {}
        text = str(body.get("text") or "").strip() or "投喂了一条小鱼干"
        kind = str(body.get("kind") or "feed")
        rec = {
            "context": f"投喂·{kind}",
            "text": text[:500],
            "_source": "pet_feed",
            "kind": "interaction",
            "_timestamp": time.time(),
        }
        rpath = path_canon.canonicalize("data/pet_interactions/rollout.jsonl")
        os.makedirs(os.path.dirname(rpath), exist_ok=True)
        with open(rpath, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        # 读回当前羁绊（互动总数）
        try:
            with open(rpath, encoding="utf-8", errors="ignore") as f:
                bond = sum(1 for _ in f)
        except Exception:  # noqa: BLE001 — L8
            bond = -1
        # 当前认知态
        energy = 0.0
        try:
            from common.L5_2_services.api.servers.chat_helpers import cognitive
            energy = float(cognitive.get("energy", 0.0) or 0.0)
        except Exception as e:
            _logger.debug("api_pet_feed 操作失败: %s", e)
        return jsonify({
            "ok": True,
            "text": text[:120],
            "kind": kind,
            "bond": bond,
            "energy": round(energy, 3),
            "note": "喂食=真实互动入账→蒸馏/训练管线消费（非 XP）",
        })
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("api/pet/feed 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": str(e)[:120]}), 500


# ═══════════════════════════════════════════════════════════════
#  [P1027] 碎碎念 — 鲸娘的主动表达（参考 dsh-pet 的 whisper 设计）
#  与 dsh-pet 一致：真实认知态 + 当前时段 → 一句 20 字以内的主动发言。
#  模型不可用时走"认知态驱动的本地台词"兜底，source 字段如实标注（不伪造 LLM 生成）。
# ═══════════════════════════════════════════════════════════════

_WHISPER_PERSONA = (
    "你是主人桌面上的鲸鱼娘，温柔乖巧、偶尔俏皮。说话短短一句（20字以内），"
    "自然随意，说人话不啰嗦，不要解释你自己，不要提你是AI。"
)


def _whisper_period(hour: int) -> str:
    if 5 <= hour < 9:
        return "清晨"
    if 9 <= hour < 12:
        return "上午"
    if 12 <= hour < 14:
        return "中午"
    if 14 <= hour < 18:
        return "下午"
    if 18 <= hour < 23:
        return "晚上"
    return "深夜"


def _whisper_cognitive() -> tuple:
    """返回 (energy, eci)；失败 → (0.5, 0.5) 中性值（L8）"""
    energy, eci = 0.5, 0.5
    try:
        from common.L5_2_services.api.servers.chat_helpers import cognitive
        energy = float(cognitive.get("energy", 0.5) or 0.5)
        attention = float(cognitive.get("attention", 0.5) or 0.5)
        eci = round((energy * attention) ** 0.5, 3)
    except Exception as e:
        _logger.debug("_whisper_cognitive 操作失败: %s", e)
    return energy, eci


# [P1027] 输出校验——自研模型当前质量未达标（乱码级 / AI 自曝 / 反问），
# 不能让坏输出直接弹到气泡里冒充"鲸娘说的话"。规则Q：坏输出走兜底并如实标注 source。
_COMMON_ZH = set("的了是我你他她们这那有在个就不都一上也很到说要去会着没看好自这们吗呢吧啊呀哦嗯好")
_REJECT_PATTERNS = (
    "作为ai", "作为 ai", "ai助手", "人工智能助手", "抱歉", "无法", "不明白你的意图",
    "请告诉我", "我无法感知", "我无法回答", "作为一个", "无法预测",
)


def _valid_whisper(text: str) -> bool:
    """校验 LLM 输出是否可当"鲸娘说的话"（L8：任何异常都按无效处理）。"""
    if not text:
        return False
    t = text.strip()
    if not (8 <= len(t) <= 80):
        return False
    low = t.lower()
    if any(p in low for p in _REJECT_PATTERNS):
        return False
    common = sum(1 for c in t if c in _COMMON_ZH)
    if common < 2 and not any(p in t for p in "。！？~～"):
        return False
    return True


@pet_bp.route("/api/pet/whisper", methods=["GET", "POST"])
def api_pet_whisper():
    """碎碎念：主动说一句（真实认知态 + 时段驱动，非随机模板）。

    返回 {ok, text, source: llm|fallback, energy, eci, period}
    """
    try:
        import datetime

        energy, eci = _whisper_cognitive()
        now = datetime.datetime.now()
        period = _whisper_period(now.hour)
        weekday = "一二三四五六日"[now.weekday()]
        # [P1029 修复] 内部引擎链（llama_cpp）走 standard_inference.yaml 的**固定 system
        # prompt**（"你是天道系统…"），reason_simple 传的 system 在 _internal_engine_think
        # 里被丢弃 → 模型以"系统"身份长篇分析（实测 195 字："作为你的系统，我注意到…"），
        # 被 _valid_whisper 正确拦下 → 一直走兜底。故把**人设和强约束写进 prompt 本体**，
        # 不依赖 system 槽位。
        prompt = (
            f"【角色】{_WHISPER_PERSONA}\n"
            f"【情境】现在是 {now.month}月{now.day}日 星期{weekday} {period}，{now.hour}点。"
            f"你的状态：能量 {energy:.2f}（0=累，1=精神），认知连贯度 {eci:.2f}。\n"
            "【要求】以该角色对主人说一句话。只输出这句话本身：20 字以内，"
            "不要分析、不要解释、不要列点、不要描述你的状态、不要提时间和数值。"
        )
        text = ""
        raw = ""
        try:
            from common.L4_0_engines.agents.reasoners.reasoner_factory import get_reasoner
            r = get_reasoner()
            raw = (r.reason_simple(prompt, max_tokens=60, temperature=0.5,
                                   system=_WHISPER_PERSONA) or "").strip()
        except Exception as e:
            _logger.debug("api_pet_whisper 操作失败: %s", e)
        # [P1027] 只有校验通过才采用 LLM 输出；坏输出（乱码/自曝/反问）走兜底
        if _valid_whisper(raw):
            text = raw
        source = "llm" if text else "fallback"
        if not text:
            # 本地兜底台词：由认知态驱动（不是随机模板）
            if energy < 0.3:
                text = "有点困了……让我眯一会儿。"
            elif eci > 0.65:
                text = "今天状态不错，陪你一起干活！"
            elif energy < 0.5:
                text = "慢慢来，我陪着你。"
            else:
                text = "我一直在这儿陪着你呢。"
        return jsonify({
            "ok": True,
            "text": text[:80],
            "source": source,
            "llm_raw_rejected": bool(raw) and not text == raw,
            "energy": round(energy, 3),
            "eci": eci,
            "period": period,
        })
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("api/pet/whisper 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": str(e)[:120]}), 500


# ── [P499 P1] 真 STT：浏览器录音 → 本地 faster-whisper 转写 ────────────────────
_STT = {"model": None, "dir": "", "loaded_at": 0.0}


def _stt_model_dir() -> str:
    """本地 whisper 模型目录（pet_routes.py 向上 6 层 = 仓库根）。"""
    root = os.path.abspath(__file__)
    for _ in range(6):  # servers→api→L5_2_services→common→src→仓库根
        root = os.path.dirname(root)
    return os.path.join(root, "data", "models", "whisper", "small")


def _stt_load():
    """懒加载 faster-whisper（CPU int8；单例常驻，二次调用零延迟）。"""
    if _STT["model"] is not None:
        return _STT["model"]
    d = _stt_model_dir()
    if not os.path.isfile(os.path.join(d, "model.bin")):
        raise RuntimeError("STT 模型缺失: " + d)
    from faster_whisper import WhisperModel
    t0 = time.time()
    _STT["model"] = WhisperModel(d, device="cpu", compute_type="int8")
    _STT["dir"] = d
    _STT["loaded_at"] = round(time.time() - t0, 2)
    return _STT["model"]


@pet_bp.route("/api/pet/stt", methods=["POST"])
def api_pet_stt():
    """真语音识别：接收浏览器录音 → 本地 faster-whisper(small/int8) 转写。

    入参：multipart 字段 `audio`（webm/ogg/wav/m4a 均可，PyAV 解码）或原始 body。
    出参：{ok, text, language, duration_s, elapsed_s, source:"whisper-local", model}
    红线（L6 禁止回退模拟）：模型缺失/解码失败 → 返回真实错误；绝不返回占位文本。
    """
    t0 = time.time()
    tmp_path = ""
    try:
        f = request.files.get("audio")
        if f is not None:
            suffix = os.path.splitext(f.filename or "")[1] or ".webm"
            data = f.read()
        else:
            data = request.get_data() or b""
            suffix = ".webm"
        if not data:
            return jsonify({"ok": False, "error": "空音频"}), 400
        import tempfile
        fd, tmp_path = tempfile.mkstemp(prefix="pet_stt_", suffix=suffix)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        model = _stt_load()
        segs, info = model.transcribe(tmp_path, language=None, beam_size=1, vad_filter=True)
        text = "".join((s.text or "") for s in segs).strip()
        return jsonify({
            "ok": True,
            "text": text,
            "language": getattr(info, "language", "") or "",
            "duration_s": round(float(getattr(info, "duration", 0.0) or 0.0), 2),
            "elapsed_s": round(time.time() - t0, 2),
            "source": "whisper-local",
            "model": "small/int8",
            "model_dir": _STT.get("dir", ""),
        })
    except Exception as e:  # noqa: BLE001
        _logger.warning("api/pet/stt 异常: %s", str(e)[:160])
        return jsonify({"ok": False, "error": str(e)[:160]}), 500
    finally:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except Exception as e:
                _logger.debug("api_pet_stt 操作失败: %s", e)
