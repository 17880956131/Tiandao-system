# -*- coding: utf-8 -*-
"""
[P452] 项目端控制台路由（/console + /api/console/*，admin token 权限）
阶段1 服务端落地。对接：P449 神经活动（/api/neural/*）+ P396 权限分级。
权限：header X-Console-Token 匹配 TIANDAO_CONSOLE_TOKEN；未配置则开发期放行
（P396 完整权限系统后续完善）。创建时间：2026-10-02
"""
from __future__ import annotations

import os
import re
import logging
import shutil
import threading
from pathlib import Path

import yaml

from flask import request, jsonify, send_from_directory

from common.L4_0_engines.api.core_modules.stream_server_core import (
    app, _get_system_singleton, _get_client_web_dir,
)
from common.L5_2_services.api.stream.server.dashboard_config_loader import (
    _load_component_config,
)

_logger = logging.getLogger("Console")

# [P483] 优雅停机 hook：由 start.py 装配后注册（进程内触发 orch.shutdown，释放全脑权重+GPU）
_shutdown_hook = None


def register_shutdown_hook(fn):
    """注册优雅停机回调（start.py 装配后调用），供 /api/console/shutdown 端点触发。"""
    global _shutdown_hook
    _shutdown_hook = fn


@app.route("/api/console/shutdown", methods=["POST"])
def _console_shutdown():
    """[P483] 优雅停机端点：触发 start.py 注册的停机回调（关 orch+释放权重+GPU+退出）。

    解决"用户在操作系统层面无法关闭系统/模型"缺陷——界面/API 一键干净停机，
    替代强杀（TerminateProcess）导致的句柄泄漏僵死。
    """
    auth = _require_admin()
    if auth is not None:
        return auth
    if _shutdown_hook is None:
        return jsonify({"status": "error", "message": "未注册停机回调（非完整装配进程）"}), 409
    threading.Thread(target=_shutdown_hook, daemon=True).start()
    return jsonify({"status": "ok", "message": "优雅停机已触发"})


def _require_admin():
    """[P452] 控制台权限：X-Console-Token 匹配 token（L8 降级放行）。"""
    token = os.environ.get("TIANDAO_CONSOLE_TOKEN", "") or ""
    if not token:
        return None  # 未配置 token → 开发期放行（P396 权限后续完善）
    if request.headers.get("X-Console-Token", "") == token:
        return None
    return jsonify({"status": "error", "error": "unauthorized"}), 401


def _get_engine():
    """[P452] 取训练引擎（neural_activity 消费方）"""
    system = _get_system_singleton()
    engine = getattr(system, "_training_engine", None)
    if engine is None:
        orch = getattr(system, "_orchestrator", None)
        if orch is not None:
            engine = getattr(orch, "training_engine", None)
    if engine is None:
        # [P461 接线修复] 从 orchestrator 单例兜底（start.py 装配后 set_orchestrator）
        from common.L5_1_system.registry import get_orchestrator
        orch = get_orchestrator()
        if orch is not None:
            engine = getattr(orch, "_training_engine", None) or getattr(orch, "training_engine", None)
    if engine is None:
        # [P464 训练日志] 从 ServeTrainCoordinator 单例兜底（P463 运行时持续学习
        # 由协调器持有 WholeBrainTrainer；此前协调器在训练但 console 拿不到 → 面板空）
        try:
            from systems.whole_brain_system.L5_1_system.serve_train_coordinator import (
                ServeTrainCoordinator,
            )
            coord = ServeTrainCoordinator.get_instance()
            if coord is not None:
                engine = getattr(coord, "_trainer", None) or engine
        except Exception as e:
            _logger.debug("_get_engine 操作失败: %s", e)
    return engine


def _aggregate_console_status() -> dict:
    """[P452] 聚合控制台综合状态（REST /api/console/status 与 WS console_status 共用）"""
    data = {}
    try:
        engine = _get_engine()
        if engine is not None and hasattr(engine, "get_neural_activity"):
            data["neural"] = engine.get_neural_activity(30)
            if hasattr(engine, "get_neural_load"):
                data["load"] = engine.get_neural_load()
            if hasattr(engine, "get_training_monitor"):
                data["monitor"] = engine.get_training_monitor()
    except Exception as e:  # noqa: BLE001
        data["error"] = str(e)
    return data


@app.route("/console")
def console_page():
    """[P452] 项目端控制台页面（控制端，权限高，画面与客户端不同）"""
    return send_from_directory(_get_client_web_dir(), "console.html")


def _role_allows(comp: dict, role: str) -> bool:
    """[P452] 多端画面分级：非控制端仅保留只读面板"""
    if role == "control":
        return True
    return comp.get("access", "control") in ("readonly", "any")


@app.route("/api/console/config")
def console_config():
    """[P452] 控制台组件配置（改 yaml 即时生效，配置热更新；按角色过滤画面）"""
    role = request.headers.get("X-Console-Role", "") or "control"
    resp = _load_component_config("console_components.yaml", None)
    try:
        payload = resp.get_json()
        if payload and payload.get("data"):
            comps = payload["data"].get("components") or []
            payload["data"]["components"] = [
                c for c in comps if _role_allows(c, role)
            ]
        return jsonify(payload)
    except Exception:  # noqa: BLE001 — 过滤失败返回原始配置（不崩）
        return resp


@app.route("/api/console/status")
def console_status():
    """[P452] 控制台综合状态：神经活动 + 负载 + 训练健康"""
    auth = _require_admin()
    if auth:
        return auth
    return jsonify({"status": "ok", "data": _aggregate_console_status()})


@app.route("/api/console/activity")
def console_activity():
    """[P452] 控制台神经活动实时视图（复用 P449 拓扑 + 负载）"""
    auth = _require_admin()
    if auth:
        return auth
    data = {}
    try:
        engine = _get_engine()
        if engine is not None:
            if hasattr(engine, "get_neural_topology"):
                data["topology"] = engine.get_neural_topology()
            if hasattr(engine, "get_neural_load"):
                data["load"] = engine.get_neural_load()
    except Exception as e:  # noqa: BLE001
        data["error"] = str(e)
    return jsonify({"status": "ok", "data": data})


@app.route("/api/console/system")
def console_system():
    """[P452] 控制台系统状态（对接 P395：训练/系统启停监控读取面）"""
    auth = _require_admin()
    if auth:
        return auth
    data = {}
    try:
        system = _get_system_singleton()
        data["system"] = {
            "started_steps": int(getattr(system, "_current_step", 0)),
            "engine_ready": _get_engine() is not None,
        }
    except Exception as e:  # noqa: BLE001
        data["error"] = str(e)
    return jsonify({"status": "ok", "data": data})


@app.route("/api/console/training_log")
def console_training_log():
    """[P464 训练日志] 控制台训练日志面板：读 ServeTrainCoordinator
    的累计训练步 + 最近 tick loss 历史（P463 运行时持续学习真实产出）。"""
    auth = _require_admin()
    if auth:
        return auth
    data = {}
    try:
        from systems.whole_brain_system.L5_1_system.serve_train_coordinator import (
            ServeTrainCoordinator,
        )
        coord = ServeTrainCoordinator.get_instance()
        if coord is not None and getattr(coord, "ok", False):
            data["training"] = coord.get_training_log()
            data["coordinator_ok"] = True
        else:
            data["coordinator_ok"] = False
            data["training"] = {
                "total_trained_steps": 0, "loss_history": [],
            }
    except Exception as e:  # noqa: BLE001
        data["error"] = str(e)
    return jsonify({"status": "ok", "data": data})


@app.route("/api/console/vision")
def console_vision():
    """[P512-HUD] 第一人称视觉 HUD：取硬件池 SensorPool 最新摄像头帧 → JPEG base64。

    无摄像头/无帧 → 诚实降级（available=false + 原因），不阻塞控制台。
    帧源：UnifiedSensorPool 持续 push 的 camera/rgb（P277/P278 视觉感知接入点）。
    """
    auth = _require_admin()
    if auth:
        return auth
    try:
        from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
            UnifiedSensorPool,
        )
        spool = UnifiedSensorPool.get_instance()
        sf = spool.get_latest("camera/rgb") or spool.get_latest("camera/rgb_bgr")
        if sf is None or getattr(sf, "data", None) is None:
            return jsonify({"status": "ok", "data": {
                "available": False,
                "reason": "无视觉帧（采集线程未启动，或摄像头 DShow 输出黑帧已被黑帧检测拦截；"
                          "硬件池未 push camera/rgb）",
            }})
        import base64
        import numpy as np
        frame = sf.data
        if hasattr(frame, "shape") and getattr(frame, "ndim", 0) >= 3:
            arr = np.asarray(frame, dtype=np.uint8)
            if arr.shape[-1] == 4:
                arr = arr[:, :, :3]
            import cv2
            ok, buf = cv2.imencode(".jpg", arr,
                                   [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                return jsonify({"status": "ok", "data": {
                    "available": True,
                    "image": b64,
                    "source": "camera/rgb",
                    "ts": getattr(sf, "ts", None) or getattr(sf, "timestamp", None),
                    "shape": list(arr.shape),
                    "hud": True,
                }})
        return jsonify({"status": "ok", "data": {
            "available": False, "reason": "帧格式不适用",
        }})
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "ok", "data": {
            "available": False, "reason": f"视觉帧获取失败: {str(e)[:80]}",
        }})


# ============ [P452] 统一管理面（admin 权限 + yaml 校验 + 备份）============

def _resolve_cfg(name):
    """[P452] 配置路由解析（L8 降级返回 None）"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        return get_config_path(name, required=False) or None
    except Exception:  # noqa: BLE001
        return None


def _safe_load_yaml(path):
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _write_yaml_checked(path, data):
    """[P452] 写 yaml：校验 + 备份原文件（L8 写失败不崩）"""
    text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    yaml.safe_load(text)
    if os.path.exists(path):
        shutil.copyfile(path, path + ".bak")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _tc_source_path():
    """[P452] trainable_components 源文件路径（L8 降级固定路径）"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        p = get_config_path("trainable_components", required=False)
        if p:
            return p
    except Exception as e:
        _logger.debug("_tc_source_path 操作失败: %s", e)
    return "configs/services/training/trainable/trainable_components.yaml"


@app.route("/api/console/components")
def console_components():
    """[P452] 组件管理读取面：合并后 trainable_components + 引擎已加载"""
    auth = _require_admin()
    if auth:
        return auth
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        data = load_yaml_config("unified_training") or {}
    except Exception:  # noqa: BLE001
        data = {}
    engine = _get_engine()
    loaded = set()
    if engine is not None and hasattr(engine, "get_components"):
        loaded = set(engine.get_components())
    out = []
    for c in (data.get("trainable_components") or []):
        cid = c.get("id")
        if not cid:
            continue
        out.append({
            "id": cid,
            "enabled": c.get("enabled", True),
            "type": c.get("component_type", "algorithm"),
            "region": c.get("brain_region") or "",
            "loaded": cid in loaded,
        })
    return jsonify({"status": "ok", "data": {"components": out}})


def _toggle_component_in_file(path, cid, enabled):
    """[P452] 字段级启停：只改目标组件 enabled 行，保留注释与其余格式"""
    if not path or not os.path.exists(path):
        return False
    new_val = "true" if enabled else "false"
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    marker = "- id: %s" % cid
    i = 0
    found = False
    while i < len(lines):
        if lines[i].lstrip().startswith(marker):
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("- id:"):
                m = re.match(r"^(\s*)enabled:.*", lines[j])
                if m:
                    lines[j] = "%senabled: %s\n" % (m.group(1), new_val)
                    found = True
                    break
                j += 1
            if found:
                break
        i += 1
    if not found:
        return False
    if os.path.exists(path):
        shutil.copyfile(path, path + ".bak")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    return True


@app.route("/api/console/components/toggle", methods=["POST"])
def console_components_toggle():
    """[P452] 组件启停（字段级改 trainable_components.yaml，保留注释）"""
    auth = _require_admin()
    if auth:
        return auth
    body = request.get_json(silent=True) or {}
    cid = str(body.get("id") or "")
    enabled = bool(body.get("enabled", False))
    try:
        ok = _toggle_component_in_file(
            _tc_source_path(), cid, enabled)
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "error", "error": str(e)}), 500
    if not ok:
        return jsonify({"status": "error", "error": "not found: %s" % cid}), 404
    return jsonify({"status": "ok", "data": {"id": cid, "enabled": enabled}})


@app.route("/api/console/config/update", methods=["POST"])
def console_config_update():
    """[P452] 配置管理：保存 console_components.yaml（热更新即时生效）"""
    auth = _require_admin()
    if auth:
        return auth
    body = request.get_json(silent=True) or {}
    comps = body.get("components")
    if not isinstance(comps, list):
        return jsonify({"status": "error", "error": "components list required"}), 400
    data = _safe_load_yaml(_resolve_cfg("console_components"))
    data["components"] = comps
    try:
        _write_yaml_checked(_resolve_cfg("console_components"), data)
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "error", "error": str(e)}), 500
    return jsonify({"status": "ok", "data": {"updated": len(comps), "note": "配置已热更新"}})


@app.route("/api/audio/perception", methods=["GET"])
def audio_perception_status():
    """[P473] 音频感知状态：返回 AUDIO_PERCEPTION 单例感知结果（修复 P465 记录的 404 高频轮询）。
    感知是本能的表达/感知脑区联动链路（P469），路由缺失→前端轮询 404→"喊他听不见"。
    """
    try:
        from common.L4_0_engines.cognitive.perception.loops.audio import AUDIO_PERCEPTION
        st = AUDIO_PERCEPTION.get_state() if hasattr(AUDIO_PERCEPTION, "get_state") else {}
        if not isinstance(st, dict):
            st = {"state": st}
        thr = getattr(AUDIO_PERCEPTION, "_thread", None)
        running = bool(thr and getattr(thr, "is_alive", lambda: False)())
        return jsonify({"status": "ok", "running": running, **st})
    except Exception as e:  # noqa: BLE001 感知不可用时降级返回，不阻断
        return jsonify({"status": "ok", "running": False, "error": str(e)})


@app.route("/api/audio/acoustic", methods=["GET"])
def audio_acoustic_route():
    """[P476] 声觉感知状态：含自主说话（_maybe_speak）spoken_text（前端可见"系统在说什么"）。"""
    try:
        from common.L4_0_engines.cognitive.perception.loops.audio import ACOUSTIC_PERCEPTION
        st = ACOUSTIC_PERCEPTION.get_state() if hasattr(ACOUSTIC_PERCEPTION, "get_state") else {}
        if not isinstance(st, dict):
            st = {"state": st}
        return jsonify({"status": "ok", "type": "acoustic_perception", **st})
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "ok", "type": "acoustic_perception", "error": str(e)})


@app.route("/api/audio/perception/inject", methods=["GET"])
def audio_inject_status():
    """[P477] 感知→认知注入链路诊断：感知数据是否真正汇入模型内部（感知协同闭环连接验证）。"""
    try:
        from common.L4_0_engines.cognitive.perception.loops.audio import AUDIO_PERCEPTION
        from common.L3_0_base.base.module.system_registry import get_system as _get_base_system  # audio.py 实际用此
        from common.L5_1_system.registry import get_system as _get_l51_system              # 启动 set 到此
        from common.L5_1_system.whole_brain_system import WholeBrainSystem               # 兜底可靠单例
        # 注入代码实际用 self._system or _resolve_system() or WholeBrainSystem.get_instance()（P477 兜底）
        bound_sys = getattr(AUDIO_PERCEPTION, "_system", None) or None
        base_sys = _get_base_system()
        l51_sys = _get_l51_system()
        wbs_sys = WholeBrainSystem.get_instance()
        sys_inst = bound_sys or base_sys or wbs_sys
        orch = getattr(sys_inst, "learn_orchestrator", None) if sys_inst else None
        conscious = getattr(orch, "_consciousness", None) if orch else None
        # 探查 learn_orchestrator 的类型与认知相关属性（确凿定位认知矩阵实际在哪）
        orch_type = type(orch).__name__ if orch else None
        orch_cog_attrs = []
        if orch is not None:
            try:
                for _a in dir(orch):
                    if any(k in _a.lower() for k in ("conscious", "cognitive", "matrix", "brain")):
                        _v = getattr(orch, _a, None)
                        if _v is not None:
                            orch_cog_attrs.append(f"{_a}={type(_v).__name__}")
            except Exception as e:
                _logger.debug("audio_inject_status 操作失败: %s", e)
        if conscious is None:
            chain = "断：注入链路拿不到 consciousness（system/learn_orchestrator 未就绪）"
        else:
            chain = "通：感知→认知(conscious.update) 已连接"
        return jsonify({
            "status": "ok",
            "perception_running": bool(getattr(AUDIO_PERCEPTION, "_running", False)),
            "bound_system_ready": bound_sys is not None,
            "l3base_system_ready": base_sys is not None,
            "l51_system_ready": l51_sys is not None,
            "wbs_system_ready": wbs_sys is not None,
            "resolved_system_ready": sys_inst is not None,
            "learn_orchestrator_ready": orch is not None,
            "learn_orchestrator_type": orch_type,
            "learn_orch_cognitive_attrs": orch_cog_attrs[:12],
            "consciousness_ready": conscious is not None,
            "inject_chain": chain,
            "model_understood": getattr(AUDIO_PERCEPTION, "_model_understood", ""),
            "model_response": getattr(AUDIO_PERCEPTION, "_model_response", ""),
        })
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/api/audio/perception/start", methods=["POST"])
def audio_perception_start_route():
    """[P473] 启动音频感知循环（AUDIO_PERCEPTION.bind+start），对应 perception_subscriptions start。"""
    try:
        from common.L4_0_engines.cognitive.perception.loops.audio import AUDIO_PERCEPTION
        thr = getattr(AUDIO_PERCEPTION, "_thread", None)
        if not (thr and getattr(thr, "is_alive", lambda: False)()):
            bind = getattr(AUDIO_PERCEPTION, "bind", None)
            if callable(bind):
                bind()
            start = getattr(AUDIO_PERCEPTION, "start", None)
            if callable(start):
                start()
        return jsonify({"status": "ok", "running": True})
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/api/speech/latest", methods=["GET"])
def speech_latest():
    """[P475] 语音最近状态：识别文本 + TTS 可用性（前端引用 404 修复，对应"喊他听不见"）。
    语音=感知/表达本能（P469）：识别文本来自 AUDIO_PERCEPTION，TTS 来自 TTSVoiceAdapter。
    """
    try:
        from common.L4_0_engines.cognitive.perception.loops.audio import AUDIO_PERCEPTION
        st = AUDIO_PERCEPTION.get_state() if hasattr(AUDIO_PERCEPTION, "get_state") else {}
        if not isinstance(st, dict):
            st = {"state": st}
        latest_text = st.get("latest_text", "") or ""
        tts_ok = False
        try:
            from common.L4_0_engines.desktop.services.tts_adapter import get_tts_adapter
            a = get_tts_adapter("pyttsx3")
            tts_ok = getattr(a, "_pyttsx3_engine", None) is not None
        except Exception:  # noqa: BLE001
            tts_ok = False
        return jsonify({"status": "ok", "latest_text": latest_text,
                        "tts_available": tts_ok, **st})
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "ok", "latest_text": "", "tts_available": False, "error": str(e)})


@app.route("/api/perception/status", methods=["GET"])
def perception_status_route():
    """[P475] 感知状态聚合：音频感知 features + 识别文本（前端引用 404 修复）。"""
    try:
        from common.L4_0_engines.cognitive.perception.loops.audio import AUDIO_PERCEPTION
        st = AUDIO_PERCEPTION.get_state() if hasattr(AUDIO_PERCEPTION, "get_state") else {}
        if not isinstance(st, dict):
            st = {"state": st}
        return jsonify({"status": "ok", "modality": "audio", **st})
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "ok", "modality": "audio", "error": str(e)})


@app.route("/api/web/fetch", methods=["POST"])
def console_web_fetch():
    """联网取数通道 — 模型/前端/外部触发系统访问互联网取数（Bing 零依赖）。
    body: {"query": "..."}  → 返回 {urls, summary, length, source, ...}"""
    auth = _require_admin()
    if auth:
        return auth
    body = request.get_json(silent=True) or {}
    query = (body.get("query") or "").strip()
    if not query:
        return jsonify({"status": "error", "error": "query 不能为空"}), 400
    try:
        fetcher = None
        system = _get_system_singleton()
        if system is not None:
            fetcher = getattr(system, "_extension_modules", {}).get("web_fetcher")
        if fetcher is None:
            from common.L3_0_base.models_cognitive.web_fetcher.real import RealWebFetcher
            fetcher = RealWebFetcher()
        result = fetcher.fetch(query)
        return jsonify({"status": "ok", "query": query, **result})
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "error", "error": str(e)}), 500

@app.route("/api/console/cache_stats")
def console_cache_stats():
    """[P456] 缓存体系命中率可观测：KV 量化/显式缓存/记忆压缩 + 运行命中率"""
    auth = _require_admin()
    if auth:
        return auth
    data = {}
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        cfg = load_yaml_config("unified_training") or {}
        for seg in ("kv_quant", "explicit_cache", "memory_compression"):
            seg_cfg = cfg.get(seg) or {}
            data[seg] = {
                "enabled": bool(seg_cfg.get("enabled", False)),
                "params": {k: seg_cfg[k] for k in seg_cfg if k != "enabled"},
            }
    except Exception as e:  # noqa: BLE001
        data["config_error"] = str(e)
    try:
        from common.L2_0_tools.radix_cache import get_default_layer
        layer = get_default_layer()
        data["runtime"] = layer.get_stats()  # explicit + radix 命中统计
        engine = _get_engine()
        m = None
        if engine is not None:
            m = getattr(engine, "model", None) or getattr(engine, "_model", None)
        if m is not None and hasattr(m, "_radix_cache") and m._radix_cache is not None:
            data["engine_radix"] = m._radix_cache._radix.get_stats()
    except Exception as e:  # noqa: BLE001
        data["runtime_error"] = str(e)
    return jsonify({"status": "ok", "data": data})


def _is_within(path: Path, base: Path) -> bool:
    """[P461] 路径穿越防护：path 必须在 base 目录内。"""
    try:
        path.relative_to(base)
        return True
    except ValueError:
        return False


@app.route("/<path:page>")
def _serve_web_page(page: str):
    """[P461 兜底] 自动 serve client/web 下的静态页面与资源。

    消除历史页面（sysdash/hud_monitor/training_dashboard/task_board/...）及
    其引用资源（css/js/assets）访问 404。page 可带或不带 .html 后缀。
    安全：resolve 后必须仍在 client/web 目录内（防路径穿越）+ 文件真实存在。
    已注册的显式路由（/console /chat /workstation / 及 /api/*）优先级更高，不受影响。
    """
    web = Path(_get_client_web_dir()).resolve()
    target = (web / page).resolve()
    if not _is_within(target, web):
        return ("", 404)
    if target.is_file():
        return send_from_directory(str(web), page)
    # 无后缀 → 尝试补 .html（如 /sysdash → sysdash.html）
    if not Path(page).suffix:
        alt = (web / f"{page}.html").resolve()
        if _is_within(alt, web) and alt.is_file():
            return send_from_directory(str(web), f"{page}.html")
    return ("", 404)


# ============ [P482] 项目端工作界面：文件操作 API（白名单 + 备份 + token）============
# 用户洞察：项目端只有监控界面（/console），缺工作界面（文件管理/操作/处理/交互）。
# 本段新增 /api/console/files/* 文件操作层，供 workspace.html 工作台消费。
# 约束：P382 canonicalize / P360 根目录白名单 / 写操作 .bak 备份 / admin token 权限。

def _get_project_root() -> Path:
    """[P482] 项目根目录（P382 path_constants，L8 降级 cwd）"""
    try:
        from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
        return Path(PROJECT_ROOT).resolve()
    except Exception:  # noqa: BLE001
        return Path(os.getcwd()).resolve()


# [P482] 白名单顶层目录（P360 根目录白名单）：仅允许这些目录下的文件操作
_FS_ALLOWED_TOPS = [
    "src", "configs", "docs", "scripts", "tests", "data",
    "tmp", "build", "backups", "logs",
]
# [P482] 禁止操作的敏感/工程目录（避免破坏工程或泄露）
_FS_FORBIDDEN = {".git", "node_modules", ".venv", "__pycache__", "dist", "vendor"}


def _fs_target(root: Path, rel: str) -> Path:
    """[P482] 用户相对路径 → 项目内绝对路径（resolve 防 ../ 穿越）"""
    p = str(rel or "").replace("\\", "/")
    if not p or p.startswith("/"):
        raise ValueError("path required (relative to project root)")
    return (root / p).resolve()


def _fs_allowed(path: Path, root: Path) -> bool:
    """[P482] 路径必须在项目根白名单顶层目录内，且不含敏感目录"""
    try:
        rp = path.resolve()
    except Exception:  # noqa: BLE001
        return False
    if not _is_within(rp, root):
        return False
    rel = rp.relative_to(root)
    parts = rel.parts
    if not parts:
        return False  # 根目录本身不允许（避免误操作）
    if parts[0] not in _FS_ALLOWED_TOPS:
        return False
    for part in parts:
        if part in _FS_FORBIDDEN:
            return False
    return True


@app.route("/api/console/files/list", methods=["GET"])
def console_files_list():
    """[P482] 列目录：返回条目（名/类型/大小/修改时间），仅白名单内"""
    auth = _require_admin()
    if auth:
        return auth
    root = _get_project_root()
    try:
        target = _fs_target(root, request.args.get("path", ""))
    except ValueError as e:
        return jsonify({"status": "error", "error": str(e)}), 400
    if not _fs_allowed(target, root):
        return jsonify({"status": "error", "error": "path not allowed"}), 403
    if not target.is_dir():
        return jsonify({"status": "error", "error": "not a directory"}), 400
    entries = []
    try:
        for it in sorted(target.iterdir(), key=lambda x: (x.is_file(), x.name.lower())):
            st = it.stat()
            entries.append({
                "name": it.name,
                "type": "dir" if it.is_dir() else "file",
                "size": st.st_size if it.is_file() else 0,
                "mtime": int(st.st_mtime),
            })
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "error", "error": str(e)}), 500
    return jsonify({"status": "ok", "data": {"path": str(target), "entries": entries}})


@app.route("/api/console/files/read", methods=["GET"])
def console_files_read():
    """[P482] 读文件内容（文本预览，限白名单 + 非二进制）"""
    auth = _require_admin()
    if auth:
        return auth
    root = _get_project_root()
    try:
        target = _fs_target(root, request.args.get("path", ""))
    except ValueError as e:
        return jsonify({"status": "error", "error": str(e)}), 400
    if not _fs_allowed(target, root):
        return jsonify({"status": "error", "error": "path not allowed"}), 403
    if not target.is_file():
        return jsonify({"status": "error", "error": "not a file"}), 400
    try:
        data = target.read_text(encoding="utf-8", errors="replace")
        if len(data) > 200000:
            data = data[:200000] + "\n...[截断]"
        return jsonify({"status": "ok", "data": {"path": str(target), "content": data,
                                                 "bytes": target.stat().st_size}})
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "error", "error": "read failed: %s" % e}), 500


@app.route("/api/console/files/write", methods=["POST"])
def console_files_write():
    """[P482] 写文件（.bak 备份原文件，白名单内）"""
    auth = _require_admin()
    if auth:
        return auth
    body = request.get_json(silent=True) or {}
    root = _get_project_root()
    try:
        target = _fs_target(root, body.get("path", ""))
    except ValueError as e:
        return jsonify({"status": "error", "error": str(e)}), 400
    if not _fs_allowed(target, root):
        return jsonify({"status": "error", "error": "path not allowed"}), 403
    if os.path.exists(target):
        shutil.copyfile(target, str(target) + ".bak")  # 备份
    try:
        with open(target, "w", encoding="utf-8") as f:
            f.write(str(body.get("content", "")))
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "error", "error": "write failed: %s" % e}), 500
    return jsonify({"status": "ok", "data": {"path": body.get("path", ""), "note": "written"}})


@app.route("/api/console/files/mkdir", methods=["POST"])
def console_files_mkdir():
    """[P482] 新建目录（白名单内）"""
    auth = _require_admin()
    if auth:
        return auth
    body = request.get_json(silent=True) or {}
    root = _get_project_root()
    try:
        target = _fs_target(root, body.get("path", ""))
    except ValueError as e:
        return jsonify({"status": "error", "error": str(e)}), 400
    if not _fs_allowed(target, root):
        return jsonify({"status": "error", "error": "path not allowed"}), 403
    try:
        os.makedirs(target, exist_ok=True)
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "error", "error": "mkdir failed: %s" % e}), 500
    return jsonify({"status": "ok", "data": {"path": body.get("path", ""), "note": "created"}})


@app.route("/api/console/files/move", methods=["POST"])
def console_files_move():
    """[P482] 移动/重命名（源+目标均须在白名单内）"""
    auth = _require_admin()
    if auth:
        return auth
    body = request.get_json(silent=True) or {}
    root = _get_project_root()
    try:
        src = _fs_target(root, body.get("path", ""))
        dst = _fs_target(root, body.get("to", ""))
    except ValueError as e:
        return jsonify({"status": "error", "error": str(e)}), 400
    if not (_fs_allowed(src, root) and _fs_allowed(dst, root)):
        return jsonify({"status": "error", "error": "path not allowed"}), 403
    if not os.path.exists(src):
        return jsonify({"status": "error", "error": "source not found"}), 404
    try:
        os.renames(src, dst)
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "error", "error": "move failed: %s" % e}), 500
    return jsonify({"status": "ok", "data": {"path": body.get("path", ""), "to": body.get("to", ""), "note": "moved"}})


@app.route("/api/console/files/delete", methods=["POST"])
def console_files_delete():
    """[P482] 删除（文件先 .bak 备份；目录非空拒绝）"""
    auth = _require_admin()
    if auth:
        return auth
    body = request.get_json(silent=True) or {}
    root = _get_project_root()
    try:
        target = _fs_target(root, body.get("path", ""))
    except ValueError as e:
        return jsonify({"status": "error", "error": str(e)}), 400
    if not _fs_allowed(target, root):
        return jsonify({"status": "error", "error": "path not allowed"}), 403
    if not os.path.exists(target):
        return jsonify({"status": "error", "error": "not found"}), 404
    try:
        if target.is_file():
            shutil.copyfile(target, str(target) + ".bak")  # 删除前备份
            os.remove(target)
        else:
            if any(target.iterdir()):
                return jsonify({"status": "error", "error": "dir not empty"}), 400
            os.rmdir(target)
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "error", "error": "delete failed: %s" % e}), 500


# ─── [P484] 硬件代理 API：子进程/外部经主进程访问硬件的唯一通道（架构铁律） ───
# 主进程=对接 OS/硬件的唯一枢纽；插件/隧道/外部进程一律经本 API 获取硬件状态与
# 传感器数据，禁止 shell 直连打开摄像头/麦克风（绕过 UnifiedHardwarePool）。
def _get_hardware_proxy():
    """取主进程内统一硬件池 + 传感器池。"""
    hw, sensor = None, None
    try:
        from common.L4_0_engines.hardware.unified.hardware.pool import UnifiedHardwarePool
        hw = UnifiedHardwarePool.get_instance()
    except Exception as e:
        _logger.debug("_get_hardware_proxy 操作失败: %s", e)
    try:
        from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import UnifiedSensorPool
        sensor = UnifiedSensorPool.get_instance()
    except Exception as e:
        _logger.debug("_get_hardware_proxy 操作失败: %s", e)
    return hw, sensor


def _frame_summary(frame):
    """SensorFrame → JSON 摘要（不传大张量/图像，只回元信息与轻量状态）。"""
    if frame is None:
        return None
    data = frame.data
    if hasattr(data, "shape"):
        d = {"type": "tensor", "shape": list(data.shape),
             "dtype": str(getattr(data, "dtype", None))}
    elif isinstance(data, (str, int, float, bool)):
        d = {"type": "scalar", "value": data}
    elif data is None:
        d = {"type": "none"}
    else:
        d = {"type": type(data).__name__}
    return {
        "sensor_type": str(getattr(frame, "sensor_type", "")),
        "timestamp": frame.timestamp,
        "source": frame.source,
        "data": d,
        "metadata": getattr(frame, "metadata", {}) or {},
        "camera_available": frame.camera_available,
        "cpu_pct": frame.cpu_pct,
        "memory_pct": frame.memory_pct,
        "battery_pct": frame.battery_pct,
        "disk_free_gb": frame.disk_free_gb,
    }


@app.route("/api/console/hardware/status", methods=["GET"])
def _api_hardware_status():
    """硬件池/传感器池状态（主进程内唯一持有者）。"""
    auth = _require_admin()
    if auth is not None:
        return auth
    hw, sensor = _get_hardware_proxy()
    info = {
        "hw_pool": "active" if hw else "unavailable",
        "mode": "virtual" if (hw and getattr(hw, "is_virtual", False)) else "physical",
        "sensor_pool": "active" if sensor else "unavailable",
    }
    if sensor:
        try:
            info["topics"] = sensor.get_topics()
            info["stats"] = sensor.get_statistics()
        except Exception as e:
            _logger.debug("_api_hardware_status 操作失败: %s", e)
    return jsonify({"status": "ok", "hardware": info})


@app.route("/api/console/hardware/sensor/<path:topic>", methods=["GET"])
def _api_hardware_sensor(topic):
    """经主进程代理读取某传感器最新帧摘要（子进程硬件访问唯一通道）。"""
    auth = _require_admin()
    if auth is not None:
        return auth
    _hw, sensor = _get_hardware_proxy()
    if not sensor:
        return jsonify({"status": "error", "message": "传感器池不可用"}), 503
    frame = sensor.get_latest(topic)
    if frame is None:
        return jsonify({"status": "empty", "topic": topic})
    return jsonify({"status": "ok", "topic": topic, "frame": _frame_summary(frame)})


@app.route("/api/console/hardware/capture", methods=["POST"])
def _api_hardware_capture():
    """经主进程**主动采集**一帧硬件数据（子进程主动采样通道，替代 shell 直连）。

    body: {"topic": "camera/rgb"|"audio/mic"|..., "timeout": 秒}
    """
    auth = _require_admin()
    if auth is not None:
        return auth
    body = request.get_json(silent=True) or {}
    topic = body.get("topic", "camera/rgb")
    timeout = float(body.get("timeout", 3.0))
    _hw, sensor = _get_hardware_proxy()
    if not sensor:
        return jsonify({"status": "error", "message": "传感器池不可用"}), 503
    try:
        frame = sensor.wait_frame(topic, timeout=timeout)
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "error", "error": "capture failed: %s" % e}), 500
    if frame is None:
        return jsonify({"status": "empty", "topic": topic, "note": "超时无新帧"})
    return jsonify({"status": "ok", "topic": topic, "frame": _frame_summary(frame)})
    return jsonify({"status": "ok", "data": {"path": body.get("path", ""), "note": "deleted"}})


# [P1036] 模型提供者设置路由（图形化切 active / 编辑端点，免手改 yaml；admin 权限）
from common.L5_2_services.api.stream.server import model_provider_console  # noqa: E402,F401
