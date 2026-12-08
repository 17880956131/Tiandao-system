# -*- coding: utf-8 -*-
from __future__ import annotations
r"""stream_server_dashboard — 组件配置、预热、API管理器、启动入口

从 stream_server.py 拆分（源 3053 行 → 本文件 ~490 行）
"""
import os
from common.L1_0_definitions.brand import get_env_var
import sys
import time
import json
import argparse
import threading
import logging
from common.L1_0_definitions.brand import get_logger
import numpy as np

from flask import Response, request, send_from_directory, jsonify, redirect
import yaml

from common.L4_0_engines.api.core_modules.stream_server_core import (
    app, STATE, sse, _start_time, _get_client_web_dir,
    _get_system_singleton, _get_orchestrator, config_get,
    _server_logger,
)
from common.L4_0_engines.api.core_modules.stream_server_handlers import (
    _ensure_virtual_screen, _push_screen_update, _canvas_to_base64_png,
)

# ═══════════ [修复] 幂等路由注册 ═══════════
# 根因：本模块以 `python -m`（__main__）启动时，顶部 import stream_server_core 的
# 副作用（core 末尾 _register_unified_gateway_blueprints）会经
# servers 包 __init__ → stream.py:188 循环导入本模块标准名，导致同一 .py 被加载
# 两次、顶层 @app.route 重复执行，Flask 抛 AssertionError（endpoint frontend_config
# 已存在）。app 是 stream_server_core 持有的单例（两个模块实例共享），故一次性包装
# add_url_rule：同名 endpoint 已注册时直接跳过，保证模块重复加载也不重复注册。
if not getattr(app, "_td_idempotent_route_patched", False):
    _orig_add_url_rule = app.add_url_rule

    def _idempotent_add_url_rule(rule, endpoint=None, view_func=None, **options):
        ep = endpoint
        if ep is None and view_func is not None:
            ep = view_func.__name__
        if ep is not None and ep in app.view_functions:
            return  # 已注册，幂等跳过
        return _orig_add_url_rule(rule, endpoint, view_func, **options)

    app.add_url_rule = _idempotent_add_url_rule
    app._td_idempotent_route_patched = True

logger = get_logger("dashboard")

# ═══════════ 组件配置加载器 ═══════════
# [P168] 组件配置加载器已提取到 dashboard_config_loader.py
from common.L5_2_services.api.stream.server.dashboard_config_loader import _load_component_config  # noqa: F401
# [P452] 项目端控制台路由（/console + /api/console/*，admin token 权限）
from common.L5_2_services.api.stream.server import console_routes  # noqa: F401
# [P168] API 管理器路由已提取到 dashboard_api_manager.py
from common.L5_2_services.api.stream.server.dashboard_api_manager import (  # noqa: F401
    api_manager_list, api_manager_add, api_manager_update,
    api_manager_delete, api_manager_test, api_manager_history,
)
# [P168] 实时学习 + 下载页路由已提取到 dashboard_extended.py（本模块 import 装载路由）
from common.L5_2_services.api.stream.server import dashboard_extended  # noqa: F401
# [P573续 P3] 收藏/剪藏投递路由（bookmark_routes.py，本模块 import 装载路由）
from common.L5_2_services.api.stream.server import bookmark_routes  # noqa: F401
# [P499] 语音 STT/TTS 路由（从 voice_routes.py 注册 blueprint）
from common.L5_2_services.api.servers.voice_routes import voice_bp  # noqa: E402
# P499: voice_bp 已经在 chat.py 里注册了，这里不要再注册一次
# app.register_blueprint(voice_bp)
# [2026-10-04 回归修复] download_page/mobile_install_guide 已移入 dashboard_extended，
# 在此 re-export 保持向后兼容（stream.py 及既有调用方仍从 dashboard import）
from common.L5_2_services.api.stream.server.dashboard_extended import (  # noqa: F401
    download_page, mobile_install_guide,
)
# [P502-v8 存量治理] 运行时状态工具已拆分到 dashboard_runtime.py（规则 G 合规拆分），
# 此处 re-import 保持调用方原函数名向后兼容
from common.L5_2_services.api.stream.server.dashboard_runtime import (  # noqa: F401
    _find_project_root,
    read_runtime_status as _read_runtime_status,
    write_runtime_status as _write_runtime_status,
)

# ═══════════ 组件配置路由 ═══════════
@app.route('/api/frontend/config')
def frontend_config():
    return _load_component_config("hud_components.yaml", None)

@app.route('/api/parameter/spec')
def parameter_spec():
    try:
        import importlib
        pass_manager = importlib.import_module('common.L4_0_engines.modeling.parameters.parameter.pass.manager')
        get_param_manager = pass_manager.get_param_manager
        mgr = get_param_manager()
        if not mgr.is_ready():
            mgr.initialize()
        spec = mgr.get_frontend_api_spec()
        stats = mgr.get_stats()
        return jsonify({
            "status": "ok",
            "data": {
                "endpoints": spec, "stats": stats,
                "version": mgr._config.get("version", "1.0.0") if hasattr(mgr, '_config') and mgr._config else "1.0.0",
            }
        })
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

# ═══════════ [P395] 认知监控 API ═══════════
@app.route('/api/cognitive/status')
def cognitive_status():
    """[P395] 获取认知状态摘要"""
    try:
        system = _get_system_singleton()
        history = getattr(system, '_cognitive_history', None)
        if not history or not history.get("steps"):
            return jsonify({
                "status": "ok",
                "data": {
                    "has_data": False,
                    "message": "还没有认知历史数据，先跑几步训练"
                }
            })

        steps = history["steps"]
        total_losses = history["total_losses"]
        modality_losses = history.get("modality_losses", {})

        modalities = list(modality_losses.keys())
        if modalities:
            latest_losses = {
                m: losses[-1] if losses else 0
                for m, losses in modality_losses.items()
            }
            best_mod = min(latest_losses, key=latest_losses.get)
            worst_mod = max(latest_losses, key=latest_losses.get)
        else:
            best_mod = worst_mod = None

        return jsonify({
            "status": "ok",
            "data": {
                "has_data": True,
                "total_steps": len(steps),
                "current_step": steps[-1] if steps else 0,
                "latest_total_loss": total_losses[-1] if total_losses else 0,
                "best_modality": best_mod,
                "worst_modality": worst_mod,
            }
        })
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

@app.route('/api/cognitive/landscape')
def cognitive_landscape():
    """[P395] 获取认知景观完整数据"""
    try:
        system = _get_system_singleton()
        history = getattr(system, '_cognitive_history', None)
        if not history:
            return jsonify({
                "status": "ok",
                "data": {
                    "steps": [],
                    "total_losses": [],
                    "modality_losses": {},
                    "message": "还没有认知历史数据"
                }
            })

        return jsonify({
            "status": "ok",
            "data": history
        })
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

# ═══════════ [P449] 全脑神经活动可观察性 API（B1/B3/B5/B6） ═══════════

def _get_neural_engine():
    """从系统单例取训练引擎（neural_activity 消费方）"""
    system = _get_system_singleton()
    engine = getattr(system, '_training_engine', None)
    if engine is None:
        orch = getattr(system, '_orchestrator', None)
        if orch is not None:
            engine = getattr(orch, 'training_engine', None)
    if engine is None:
        # [P461 接线修复] 从 orchestrator 单例兜底（start.py 装配后 set_orchestrator）
        from common.L5_1_system.registry import get_orchestrator
        orch = get_orchestrator()
        if orch is not None:
            engine = getattr(orch, '_training_engine', None) or getattr(orch, 'training_engine', None)
    return engine

@app.route('/api/neural/activity')
def neural_activity():
    """[P449 B1] 全脑神经活动流（各组件归一化激活历史）"""
    try:
        engine = _get_neural_engine()
        if engine is None or not hasattr(engine, 'get_neural_activity'):
            return jsonify({"status": "ok", "data": {"enabled": False, "has_data": False}})
        limit = request.args.get('limit', 50, type=int)
        return jsonify({"status": "ok", "data": engine.get_neural_activity(limit)})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

@app.route('/api/neural/load')
def neural_load():
    """[P449 B5] 认知负载仪表（激活均值 + 涌现度 + 置信度）"""
    try:
        engine = _get_neural_engine()
        if engine is None or not hasattr(engine, 'get_neural_load'):
            return jsonify({"status": "ok", "data": {"has_data": False, "cognitive_load": 0.0}})
        return jsonify({"status": "ok", "data": engine.get_neural_load()})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

@app.route('/api/neural/topology')
def neural_topology():
    """[P449 B3] 全脑拓扑（脑区激活节点 + 协同连接）"""
    try:
        engine = _get_neural_engine()
        if engine is None or not hasattr(engine, 'get_neural_topology'):
            return jsonify({"status": "ok", "data": {"has_data": False, "nodes": [], "links": []}})
        return jsonify({"status": "ok", "data": engine.get_neural_topology()})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

@app.route('/api/training/monitor')
def training_monitor():
    """[P449 B6] 训练动态监视（weight_safety + 异常 + 回放/回滚）"""
    try:
        engine = _get_neural_engine()
        if engine is None or not hasattr(engine, 'get_training_monitor'):
            return jsonify({"status": "ok", "data": {}})
        return jsonify({"status": "ok", "data": engine.get_training_monitor()})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

@app.route('/api/hud/config')
def hud_config():
    return _load_component_config("hud_components.yaml", None)

# [P512] 屏幕快照/感知画面路由已提取到 dashboard_screen.py（P168 拆分）
from common.L5_2_services.api.stream.server import dashboard_screen  # noqa: F401
# [P562] 摄像头预览/采集/管道诊断路由在 dashboard_camera.py——import 即注册
# （此前从未被挂载 → /camera/*、/pipeline/diagnose 全部 404 空 body，
#   前端 .json() 报 Unexpected end of JSON input、摄像头流无画面）
from common.L5_2_services.api.stream.server import dashboard_camera  # noqa: F401
# [P561 接线修复] spatial/system 路由 import 即注册（未挂载则 404）
from common.L5_2_services.api.stream.server import dashboard_spatial  # noqa: F401
from common.L5_2_services.api.stream.server import dashboard_system  # noqa: F401
# [P777] offload 受控管理路由（http_api.enabled 配置驱动注册）
from common.L5_2_services.api.stream.server import dashboard_offload  # noqa: F401
# [P990] lifecycle 受控管理路由（lifecycle.enabled 配置驱动注册）
from common.L5_2_services.api.stream.server import dashboard_lifecycle  # noqa: F401
# [P512-统一流水线] 视觉语义/时序/图谱/聚合/场景/行为层（dashboard_vision.py，纯函数）
from common.L5_2_services.api.stream.server.dashboard_vision import (understand_scene, temporal_events, describe_objects, kg_lookup, accumulate, scene_switch, behavior_event)  # noqa: F401

@app.route('/api/knowledge/graph')
def knowledge_graph_api():
    """[积木] 知识图谱数据 API — 暴露 data/knowledge/knowledge_graph.json

    背景（用户"知识图谱也不存在了吗"）：图谱数据存在（7334 节点/8316 边），
    但 API 未暴露 → knowledge_graph_panel 轮询 /api/system/call(404) → 界面"加载中"。
    本路由读图谱文件，返回前端可渲染的三元组（subject→relation）+ 统计。
    """
    try:
        import os as _os
        root = _os.getcwd()
        p = _os.path.join(root, 'data', 'knowledge', 'knowledge_graph.json')
        if not _os.path.exists(p):
            return jsonify({"status": "ok", "data": {"nodes": [], "total": 0,
                                                     "message": "知识图谱文件缺失"}})
        with open(p, encoding='utf-8') as f:
            g = json.load(f)
        edges = g.get('edges', []) or []
        nodes = [[str(e.get('source', '')), str(e.get('relation', ''))]
                 for e in edges[:8]]
        return jsonify({"status": "ok", "data": {
            "nodes": nodes,
            "total": g.get('edge_count', len(edges)),
            "node_count": g.get('node_count', len(g.get('nodes', []))),
            "updated_at": g.get('updated_at', ''),
        }})
    except Exception as e:  # noqa: BLE001 — L8 降级
        return jsonify({"status": "error", "error": str(e)}), 500

# ═══════════════════════════════════════════════════════════════
# 视觉感知 → 认知注入 → 知识图谱联动 闭环（积木）
# 背景（用户：第一视角视觉识别要相互作用、传回模型）：
#   虚拟屏快照只是"认知画布"（模型作画输出，fill_ratio=0 常空白），不是真实视觉输入。
#   摄像头帧(YOLO 权重已存在)未被持续识别、识别结果未注入认知、知识图谱是静态数据。
#   本闭环：取摄像头帧 → YOLO detect → 概念(COCO→中文) + 特征向量 →
#           特征向量注入 consciousness(数值) + 概念查知识图谱关联 → 供前端显示。
# ═══════════════════════════════════════════════════════════════
_vision_state = {"running": False, "source": "none", "objects": [],
                 "graph": [], "updated_at": "", "injected": False}
_vision_lock = threading.Lock()
_vision_worker_started = False
_vision_yolo, _vision_yolo_ready, _YOLO_WEIGHT = None, False, "data/models/yolo/weights/yolov8n.pt"

def _p607_native_enabled():
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        return bool(((load_yaml_config("component_registry") or {}).get("layering") or {}).get("enable_native", False))
    except Exception:  # noqa: BLE001
        return False

def _get_camera_frame():
    """取视觉输入帧+真实来源（CAMERA_EYE→感知池→虚拟屏→屏幕；黑帧/灰帧检测）"""
    import numpy as _np1
    # [P607] L2 外围原生层默认不取真实视觉帧：摄像头直采(open_camera_silently)
    # 与屏幕 ImageGrab(DXGI) 在高频轮询下并发 native → 0xc0000374 堆损坏。
    # enable_native=false 直接返回空帧，前端降级为无视觉。
    if not _p607_native_enabled():
        return None, "none"
    # 1) CAMERA_EYE 帧缓冲（std<18 拦截——灰噪声帧不算有效画面）
    try:
        from common.L4_0_engines.vision.sources.camera_eye import CAMERA_EYE
        for attr in ("_last_frame", "_frame_buffer"):
            f = getattr(CAMERA_EYE, attr, None)
            if f is not None and getattr(f, "size", 0) > 0:
                _a = _np1.asarray(f)
                if _a.ndim >= 2:
                    _g = _a.mean(axis=2) if _a.ndim == 3 else _a
                    if float(_np1.asarray(_g, dtype=_np1.float32).std()) >= 18.0:
                        return f, "camera"
                else:
                    return f, "camera"
    except Exception as e:
        logger.debug("_get_camera_frame 操作失败: %s", e)
    # 2) PerceptionInjector/SensorDataBridge（training_bridge push 的相机帧）
    try:
        from common.L4_0_engines.cognitive.perception_injector import PerceptionInjector
        pi = PerceptionInjector.get_instance()
        batch = pi._collect_batch() if hasattr(pi, "_collect_batch") else None
        if batch:
            v = batch.get("vision")
            if v is not None and getattr(v, "size", 0) > 0:
                return v, "camera"
    except Exception as e:
        logger.debug("_get_camera_frame 操作失败: %s", e)
    # 3) UnifiedSensorPool 最新相机帧（池读取，消除请求线程短开摄像头——遵守 owner 唯一持有者；
    #    原 open_camera_silently(0) 短开被 owner guard 判违规并告警，且与池独占冲突）
    try:
        from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import UnifiedSensorPool
        _pool = UnifiedSensorPool.get_instance()
        _sf = _pool.get_latest("camera/rgb")
        if _sf is not None and getattr(_sf, "data", None) is not None:
            _f = _np1.asarray(_sf.data)
            if _f.ndim >= 2:
                _g = _f.mean(axis=2) if _f.ndim == 3 else _f
                if float(_np1.asarray(_g, dtype=_np1.float32).std()) >= 18.0:
                    return _f, "camera"
    except Exception as e:
        logger.debug("_get_camera_frame 操作失败: %s", e)
    # 4) 屏幕截屏（真实视觉输入——与第一视角画面一致）
    try:
        from PIL import ImageGrab
        import numpy as _np
        im = ImageGrab.grab()
        if im is not None:
            return _np.asarray(im.convert("RGB")), "screen"
    except Exception as e:
        logger.debug("_get_camera_frame 操作失败: %s", e)
    return None, "none"

def _kg_lookup_removed():  # [P512-统一流水线] 图谱联动已迁至 dashboard_vision.kg_lookup
    pass

def _load_yolo_background():
    """后台加载 YOLO 权重（import 放后台线程，不阻塞视觉循环/API）"""
    global _vision_yolo, _vision_yolo_ready
    try:
        from ultralytics import YOLO  # 卡在此处也只影响后台线程，不影响主循环
        _vision_yolo = YOLO(_YOLO_WEIGHT)
        _vision_yolo_ready = True
    except Exception:  # noqa: BLE001 — 降级为无语义识别（仅像素特征）
        _vision_yolo_ready = False

def _vision_worker():
    """视觉感知流水线后台循环：取帧→识别→理解/时序/场景/行为→聚合注入→第一视角
    [2026-10-07] YOLO 卡死注释为误标（实测 3.1s 可用）——真因：从未调用+服务缺库；已修。"""
    global _vision_state
    _prev_concepts, _accum, _prev_energy = None, {}, None  # ④时序/②聚合/④场景 状态
    import numpy as _np     # 帧能量/特征向量（worker 内统一）
    # 首次启动：后台加载 YOLO 权重（import+权重 3~5s，就绪后启用语义识别）
    if not _vision_yolo_ready:
        try:
            _load_yolo_background()
        except Exception as e:
            logger.debug("_vision_worker 操作失败: %s", e)
    while True:
        try:
            # 先标"感知运行中"（取帧/注入卡住时 API 仍显示运行状态）
            with _vision_lock:
                _vision_state["running"] = True
                _vision_state["updated_at"] = time.strftime("%H:%M:%S")
            frame, source = _get_camera_frame()
            objs = []
            # [P612] 生产可用态：感知 mode=worker 时，检测结果从 XPU worker 拉（小 JSON），
            # 主进程不加载 ultralytics/cv2（14 项 blocklist 保持）。worker 不可用→降级空检测。
            _p612_mode = "off"
            try:
                from common.L3_0_base.config.config_router import load_yaml_config as _lyc
                _p612_mode = (((_lyc("component_registry") or {}).get("layering") or {})
                              .get("perception") or {}).get("mode", "off")
            except Exception as e:
                logger.debug("_vision_worker 操作失败: %s", e)
            if _p612_mode == "worker":
                try:
                    from common.L4_0_engines.hardware.unified.hardware.xpu_worker_client import (
                        get_xpu_worker_client)
                    r = get_xpu_worker_client().get_latest_detections()
                    for d in (r.get("detections") or []):
                        objs.append({"concept": d.get("label", ""),
                                     "confidence": d.get("conf", 0.0)})
                    source = "worker:" + str(r.get("source", "?"))
                    if objs and getattr(_vision_state, "get", lambda k, d=None: None)("last_log_n") != len(objs):
                        _vision_state["last_log_n"] = len(objs)
                        logging.getLogger("tiandao.dashboard").info(
                            "[P612] 检测 %d 框 source=%s frames=%s"
                            % (len(objs), r.get("source"), r.get("frames")))
                except Exception as _e612:  # noqa: BLE001
                    logging.getLogger("tiandao.dashboard").warning(
                        "[P612] 拉 worker 检测失败→降级: %r", _e612)
            elif frame is not None:
                if _vision_yolo_ready and _vision_yolo is not None:
                    try:
                        results = _vision_yolo(frame)
                        for r in results:
                            for b in r.boxes:
                                nm = getattr(r.names, "get", lambda k, d="": d)(
                                    int(b.cls[0]), str(int(b.cls[0])))
                                objs.append({"concept": nm, "confidence": round(float(b.conf[0]), 3)})
                    except Exception as e:
                        logger.debug("_vision_worker 操作失败: %s", e)
            concepts, seen = [], set()
            for o in objs:
                c = o.get("concept", "")
                if c and c not in seen:
                    seen.add(c)
                    concepts.append({"concept": c, "confidence": o.get("confidence", 0.0)})
            # 统一视觉流水线：③语义理解 + ④时序/场景/行为（视频=帧序列观察）
            _cs = [x["concept"] for x in concepts]
            _cs_set = set(_cs)
            _understand = understand_scene(_cs)
            _events = temporal_events(_prev_concepts, _cs_set)
            _behave = behavior_event(_prev_concepts, _cs_set)
            _prev_concepts = _cs_set
            # ②注入链增强：跨帧置信度聚合（连续出现且平均置信度达标才注入）
            _agg = accumulate(_accum, objs, _cs_set)
            _energy = float(_np.asarray(frame).mean()) if frame is not None else 0.0
            _sw, _rate = scene_switch(_prev_energy, _energy)
            _prev_energy = _energy
            if _sw:
                _events.append("场景切换(变化率%.2f)" % _rate)
            _events.extend(_behave)
            graph = kg_lookup(_cs) if _cs else []
            # 注入认知（聚合确认概念向量；无确认概念则用帧能量特征）
            # [禁假] 修正：frame=None（主进程池虚拟无帧）但有 worker 真实检测概念（_agg）
            # 时仍注入——注入 worker 真实检测语义（非合成），不被帧缺失挡住。
            injected = False
            vec = None
            if frame is not None or _agg:
                try:
                    vec = _np.zeros(64, dtype=_np.float32)
                    if _agg:
                        for i, x in enumerate(_agg[:8]):
                            vec[i] = float(x["confidence"])
                            vec[i + 16] = float(x["confidence"])
                    elif frame is not None:
                        g = _np.asarray(frame, dtype=_np.float32)
                        if g.ndim == 3:
                            g = g.mean(axis=2)
                        sm = g[::max(1, g.shape[0] // 8), ::max(1, g.shape[1] // 8)][:64]
                        vec[:len(sm)] = (sm.reshape(-1) / 255.0)[:len(sm)]
                except Exception:  # noqa: BLE001
                    vec = None
            if vec is not None:
                try:
                    from common.L5_1_system.whole_brain_system import get_whole_brain_system
                    wbs = get_whole_brain_system()
                    if wbs is not None and hasattr(wbs, "inject_perception"):
                        res = wbs.inject_perception(
                            sensor_id="vision_yolo", feature_vector=vec,
                            raw_data={"concepts": [x["concept"] for x in _agg] or _cs,
                                      "understand": _understand},
                            priority=5)
                        injected = bool(res and res.get("injected"))
                except Exception:  # noqa: BLE001 — L8 降级
                    injected = False
            with _vision_lock:
                _vision_state = {
                    "running": True,
                    "source": source,
                    "objects": concepts,
                    "agg": _agg,
                    "understand": _understand,
                    "events": _events[-5:],
                    "graph": graph[:10],
                    "updated_at": time.strftime("%H:%M:%S"),
                    "injected": injected,
                    "yolo_ready": _vision_yolo_ready,
                }
        except Exception as e:  # noqa: BLE001
            logger.warning("[VisionWorker] 循环异常: %s", e)
        time.sleep(4)

@app.route('/api/vision/perception')
def vision_perception_api():
    """[积木] 视觉感知→认知→图谱 闭环 API — 返回最近 YOLO 识别结果 + 图谱联动"""
    global _vision_worker_started
    if _p607_native_enabled() and not _vision_worker_started:
        _vision_worker_started = True
        threading.Thread(target=_vision_worker, daemon=True).start()
    with _vision_lock:
        st = dict(_vision_state)
    return jsonify({"status": "ok", "data": st})

@app.route('/api/workstation/config')
def workstation_config():
    return _load_component_config("workstation_components.yaml", None)

@app.route('/api/desktop/config')
def desktop_config():
    return _load_component_config("desktop_monitor_components.yaml", None)

@app.route('/api/mobile/config')
def mobile_config():
    return _load_component_config("mobile_components.yaml", None)

@app.route('/chat')
def chat_route():
    client_web_dir = _get_client_web_dir()
    return send_from_directory(client_web_dir, "chat.html")

@app.route('/mobile')
def mobile_redirect():
    return redirect('/chat')

# ═══════════ P0: 前后端打通 — 健康检查 + 流式聊天 ═══════════

# ── 服务发现：跨进程运行时状态文件（桌面端/移动端自动扫描对接） ──
_server_port = 7860          # 运行时端口（__main__ 启动时更新）

@app.route('/api/discover')
def api_discover():
    """服务发现端点 — 返回当前对外可达地址（本地 + 公网隧道）

    桌面端/移动端启动时自动扫描此端点，拿到最新地址（隧道 URL 每次随机，
    经此端点动态发现，无需手动配置）。
    """
    st = _read_runtime_status()
    port = st.get("port", _server_port)
    return jsonify({
        "ok": True,
        "port": port,
        "local_url": st.get("local_url", f"http://127.0.0.1:{port}"),
        "public_url": st.get("public_url", ""),
        "updated_at": st.get("updated_at", ""),
        # 协同计算预留（设计占位，非实现）：
        # 客户端本地算力协同（边缘卸载）。同机部署为伪命题（算力共享），
        # 恒 enabled=False；多机部署后由客户端能力上报填充 capabilities。
        # 详见 docs/design/协同计算能力设计预留.md
        "compute": {"enabled": False, "capabilities": {}, "note": "reserved"},
    })

# [P168] /api/system/ping 已拆分至 dashboard_extended.py（避免本文件超 1000 行硬约束）

@app.route('/api/cognitive/state')
def cognitive_state():
    """后台监控接口 — 返回全脑模型最近一次 think() 的认知状态

    前端聊天流不携带认知数据，后台监控面板通过此接口轮询。
    返回字段：consciousness / emotion / metabolism / stimulus_intensity / gwt
    """
    state = get_last_cognitive_state()
    if state is None:
        return jsonify({
            "available": False,
            "reason": "BrainSoul 未运行或尚未 think()",
        })
    try:
        return jsonify({
            "available": True,
            "data": _to_native(state),
        })
    except Exception as _e:  # noqa: BLE001 — 兜底：暴露真实序列化错误，不返回裸 500
        return jsonify({
            "available": True,
            "serialization_error": f"{type(_e).__name__}: {_e}",
        }), 500


@app.route('/api/cognitive/interface')
def cognitive_interface():
    """认知界面监控接口 — 真实加载 region_dataflow 的 cognitive_interface 配置

    [P465 + 白龙马 INTERFACE/01 + 2026-10-03 接入]
    从配置路由读取四面板（flow/cognitive/heartbeat/action）的真实数据源，
    并附 dashboard_helpers._get_cognitive_state() 的真实认知状态（energy/attention/entropy）。
    配置未接则 available:False（不伪造，对齐 P0-3 有真出真/没真报错）。
    """
    return jsonify(_get_cognitive_interface())

# [P168] 业务辅助函数已提取到 dashboard_helpers.py，re-import 保持向后兼容
from common.L5_2_services.api.stream.server.dashboard_helpers import (  # noqa: F401
    _sse,
    _classify_intent,
    _check_metacognitive_boundary,
    _handle_webkg_learning,
    _handle_program_synthesis,
    _dsl_to_python,
    _generate_knowledge_answer,
    _extract_concept,
    _get_brain_soul,
    _drive_brain_soul,
    _is_readable_text,
    _generate_chat_reply,
    _get_cognitive_state,
    _get_cognitive_interface,
    _derive_pet_expression,
    _to_native,
    get_last_cognitive_state,
)


def _pet_async_distill(user_text: str, reply_text: str) -> None:
    """[P560 2026-10-07] 对话异步沉淀 + 教师信号生成（后台线程，不阻塞 SSE 流）。

    蒸馏闭环接线：7860 对话（general 分支）回复后 → 本地交互样本入池 +
    本地 ollama 教师信号生成入池（teacher_gen 走统一接入层，endpoint 由
    pet_distillation.yaml 决定，当前 local_qwen）。任一步失败静默（L8 零回归）。
    """
    try:
        import threading

        def _work() -> None:
            try:
                from common.L5_2_services.api.servers.chat_helpers import (
                    _get_pet_distiller,
                    _pet_record_dialogue,
                )
                d = _get_pet_distiller()
                if d is None:
                    return
                _pet_record_dialogue(user_text, reply_text)
                # 教师信号：本地 ollama 生成 → 沉淀 teacher 样本（有实质差异才入池）
                if d.enabled and getattr(d, "source_teacher", True):
                    t = d.teacher_gen(user_text, max_tokens=256)
                    if t and t != reply_text:
                        d.record_rollout(user_text, t, kind="teacher")
            except Exception as e:
                logger.debug("_work 操作失败: %s", e)

        threading.Thread(target=_work, daemon=True).start()
    except Exception as e:
        logger.debug("_pet_async_distill 操作失败: %s", e)


@app.route('/api/stream/chat', methods=['POST'])
def stream_chat():
    """流式聊天接口 — 全脑模型驱动版

    核心机制：全脑模型是全模态实时训练学习推理服务，不是单纯的文本生成工具。
    工作流程：输入刺激 → 感知编码 → 认知处理 → 意识涌现 → 输出生成
    全脑模型处理多模态刺激，生成自然语言输出并更新认知状态。

    SSE 事件协议（P3 Step1 精简）：
      - text       : 核心回复（自然语言输出）
      - mini_status: 极简认知状态（energy/attention/entropy/eci/regions）
      - done       : 流结束标记
      - error      : 错误信息
    已删除调试类事件（status/intent/boundary/learning/synthesis），避免调试数据泄漏到前端。
    """
    try:
        data = request.get_json(silent=True) or {}
        text = (data.get("text") or "").strip()
        if not text:
            return jsonify({"error": "empty"}), 400

        def generate():
            try:
                # 多模态刺激输入（支持 language/vision/audio/touch）
                modality = data.get("modality", "language")
                extra = data.get("extra")

                # ── P3 Step2: 意图识别 + 元认知边界检测 + 按意图分发 ──
                intent = _classify_intent(text)
                boundary = _check_metacognitive_boundary(text, intent)
                logger.debug("[route_nl] intent=%s boundary=%s", intent, boundary)

                reply_text = None
                cognitive = {}

                if intent == 'code_request':
                    # 编程请求 → 程序合成（返回可读 Python 代码，非 DSL）
                    synth = _handle_program_synthesis(text)
                    if synth.get("error"):
                        reply_text = f"程序合成模块暂时不可用：{synth['error']}"
                    else:
                        # 将 DSL 表达式翻译为可读 Python 代码
                        python_code = _dsl_to_python(synth.get("expression", ""), text)
                        reply_text = python_code

                elif intent == 'knowledge_query':
                    # 知识查询 → 天书 KG 查询 + 概念提取（非"learned concept"提示）
                    # 若元认知边界检测判定需要学习，触发 WebKG 联网学习
                    needs_learning = boundary.get("needs_learning", False) or not boundary.get("reachable", True)
                    learning_result = _handle_webkg_learning(text) if needs_learning else {}
                    reply_text = _generate_knowledge_answer(text, learning_result)

                elif intent == 'painting':
                    # 绘画请求 → 图像生成（待对接图像生成模块，当前降级提示）
                    reply_text = ("图像生成能力正在对接中。当前我可以帮你：\n"
                                  "• 描述你想要的画面，我帮你构思创意\n"
                                  "• 编写图像处理相关的代码\n"
                                  "• 解释图像生成算法的原理\n\n"
                                  "请稍后，完整绘画能力即将上线。")

                elif intent == 'system_command':
                    # [P499 P2] 脑理解自然语言 → 决定调哪个 tool → 真执行 → 推 avatar 投影
                    # 前端不硬编码命令，只监听 SSE avatar_action 事件驱动胶囊人
                    tool = _resolve_system_tool(text)
                    if tool:
                        yield _sse({"type": "avatar_action", "pose": "walk_desk"})
                        yield _sse({"type": "status", "message": f"正在执行：{tool['name']}"})
                        result = _execute_system_tool(tool)
                        yield _sse({"type": "avatar_action", "pose": "working"})
                        reply_text = result.get("message", "完成")
                        yield _sse({"type": "avatar_action", "pose": "walk_home"})
                    else:
                        reply_text = "我听到你想让我动手，但还不确定具体做什么。你可以说：打开记事本、打开浏览器、清理临时文件。"

                else:
                    # 一般对话 → 优先本地 Qwen GGUF，降级全脑模型
                    from common.L5_2_services.api.stream.server.dashboard_helpers import _drive_local_llm
                    local_reply = _drive_local_llm(text)
                    if local_reply:
                        reply_text = local_reply
                        cognitive = {}
                    else:
                        result = _drive_brain_soul(text, modality=modality, extra=extra)
                        output_text = result.get("output_text")
                        cognitive = result.get("cognitive") or {}
                        if output_text and isinstance(output_text, str) and _is_readable_text(output_text):
                            reply_text = output_text
                        else:
                            reply_text = _generate_chat_reply(text)

                # ── 桌宠流式形象表达：认知状态/回复语义 → 前端表情（L8：推导失败/无显著表情则跳过）──
                _expr = _derive_pet_expression(reply_text or "", cognitive)
                if _expr and _expr.get("mood", "calm") != "calm":
                    yield _sse({"type": "emotion", "mood": _expr["mood"],
                                "intensity": _expr.get("intensity", 0.5)})

                # 发送核心回复
                if reply_text:
                    yield _sse({"type": "text", "content": reply_text})
                    # [P560] 对话异步沉淀 + 本地教师信号（后台线程，不阻塞流）
                    _pet_async_distill(text, reply_text)
                else:
                    yield _sse({"type": "text", "content": "（无输出）"})

                # ── 桌宠流式特殊姿态（laugh/think/wave/sleep/heart）在 text 之后发射，避免覆盖 talk 姿态 ──
                if _expr and _expr.get("pose", "idle") not in ("idle", "talk"):
                    yield _sse({"type": "motion", "pose": _expr["pose"], "duration": 2.0})

                # 极简认知状态：前端 10px 灰字插槽显示（energy/attention/entropy/eci/regions）
                # 数据来源：cognitive 字典（仅 general 分支有）+ _get_cognitive_state() 补充
                try:
                    cs = _get_cognitive_state()
                    cons = cognitive.get("consciousness") or {}

                    # ECI（意识整合指数）：优先从 consciousness 字典读取
                    eci = 0.0
                    if isinstance(cons, dict):
                        eci = float(cons.get("eci") or cons.get("level") or cons.get("coherence") or 0.0)
                    elif hasattr(cons, "eci"):
                        eci = float(getattr(cons, "eci", 0.0))

                    energy = float(cs.get("energy", 0.0)) if cs.get("available") else 0.0
                    attention = float(cs.get("attention", 0.0)) if cs.get("available") else 0.0
                    entropy = float(cs.get("entropy", 0.5)) if cs.get("available") else 0.5
                    regions_active = int(cs.get("regions_active", 0)) if cs.get("available") else 0
                    regions_total = int(cs.get("regions_total", 0)) if cs.get("available") else 0

                    yield _sse({
                        "type": "mini_status",
                        "energy": round(energy, 3),
                        "attention": round(attention, 3),
                        "entropy": round(entropy, 3),
                        "eci": round(eci, 3),
                        "regions_active": regions_active,
                        "regions_total": regions_total,
                    })
                except Exception as ms_err:
                    logger.debug("mini_status 构造失败: %s", ms_err)

                yield _sse({"type": "done"})
            except Exception as e:
                import traceback
                err = traceback.format_exc()
                logger.error("[stream_chat generate] 异常: %s", err)
                # 错误信息只发送 message，traceback 仅记录到后端日志，不泄漏到前端
                logger.error("[stream_chat traceback] %s", err)
                yield _sse({"type": "error", "message": str(e)})

        return Response(generate(), mimetype='text/event-stream',
                        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})
    except Exception as e:
        import traceback
        err = traceback.format_exc()
        logger.error("[stream_chat outer] 异常: %s", err)
        # 仅返回友好提示，traceback 保留在后端日志，不泄漏到前端
        return jsonify({"error": "服务器内部错误", "message": "处理请求时发生异常，请查看后端日志"}), 500

# ═══════════ 启动预热 ═══════════
def _warmup_system():
    import logging
    warmup_logger = get_logger("warmup")
    warmup_logger.info("服务器预热中...")

    from threading import Thread

    def _warm():
        try:
            warmup_logger.info("  预热 TiandaoSystem...")
            _get_system_singleton()
            warmup_logger.info("  ✅ TiandaoSystem 就绪")

            warmup_logger.info("  预热虚拟屏+认知闭环...")
            _ensure_virtual_screen()
            vs = STATE["virtual_screen"]
            loop = STATE["cognitive_loop"]
            if vs and loop:
                action = {"action_type": "tap", "params": {"x": 100, "y": 100, "color": [0, 255, 0], "radius": 20}}
                loop.execute_cycle(action, goal="启动自检: 画绿色圆点")
                warmup_logger.info("  ✅ 虚拟屏+认知闭环 就绪")
                _push_screen_update()

            warmup_logger.info("  初始化感知订阅管理器...")
            try:
                from common.L4_0_engines.cognitive.perception.subscription import PerceptionSubscriptionManager
                mgr = PerceptionSubscriptionManager.get_instance()
                mgr.initialize()
                warmup_logger.info("  ✅ 订阅管理器已初始化")
            except Exception as e:
                warmup_logger.warning("  ⚠️ 订阅管理器初始化失败: %s（使用降级模式）", e)

            warmup_logger.info("  初始化参数传递管理器...")
            try:
                import importlib
                pass_manager = importlib.import_module('common.L4_0_engines.modeling.parameters.parameter.pass.manager')
                initialize_param_manager = pass_manager.initialize_param_manager
                pmgr = initialize_param_manager()
                stats = pmgr.get_stats()
                warmup_logger.info(
                    "  ✅ 参数管理器就绪 | API:%d 后端:%d 系统:%d",
                    stats["frontend_endpoints"], stats["backend_endpoints"], stats["system_modules"]
                )
            except Exception as e:
                warmup_logger.warning("  ⚠️ 参数管理器初始化失败: %s", e)

            warmup_logger.info("  启动 PerceptionBridge...")
            import importlib
            _perception_mod = importlib.import_module(
                "common.L4_0_engines.cognitive.integrations.variants.perception"
            )
            PERCEPTION_BRIDGE = getattr(_perception_mod, "PERCEPTION_BRIDGE", None)
            if PERCEPTION_BRIDGE:
                PERCEPTION_BRIDGE.start(STATE, interval_s=5.0, use_config_manager=True)
            warmup_logger.info("  ✅ PerceptionBridge 运行中 (5s)")

            warmup_logger.info("  启动 CameraEye...")
            try:
                from common.L4_0_engines.vision.sources.camera_eye import CAMERA_EYE
                sys = _get_system_singleton()
                CAMERA_EYE.bind(system=sys)
                if _p607_native_enabled():
                    CAMERA_EYE.start(interval_s=2.0, use_config_manager=True)
                    warmup_logger.info("  ✅ CameraEye 运行中 (2s)")
            except Exception as e:
                warmup_logger.warning("  ⚠️ CameraEye 启动失败: %s", e)

            warmup_logger.info("  启动音频感知双循环...")
            try:
                from common.L4_0_engines.cognitive.perception.loops.audio import (
                    AUDIO_PERCEPTION,
                    ACOUSTIC_PERCEPTION
                )
                sys = _get_system_singleton()
                AUDIO_PERCEPTION.bind(system=sys)
                AUDIO_PERCEPTION.start()
                ACOUSTIC_PERCEPTION.bind(system=sys)
                ACOUSTIC_PERCEPTION.start()
                warmup_logger.info("  ✅ 听觉感知 + 声觉感知 运行中")
            except Exception as e:
                warmup_logger.warning("  ⚠️ 音频感知启动失败: %s", e)

            if get_env_var("AUTO_TASK_ENGINE", "0") == "1":
                warmup_logger.info("  启动 TaskEngine...")
                from common.L4_0_engines.pipelines.tasks.task_engine import TASK_ENGINE
                from common.L4_0_engines.agents.auto.agent import AUTO_AGENT
                from common.L4_0_engines.infra.desktop.loop import DESKTOP_LOOP
                sys = _get_system_singleton()
                TASK_ENGINE.bind(system=sys, desktop_loop=DESKTOP_LOOP,
                                 auto_agent=AUTO_AGENT, state=STATE)
                TASK_ENGINE.start(interval_s=8.0)
                warmup_logger.info("  ✅ TaskEngine 运行中 (8s)")
            else:
                warmup_logger.info("  TaskEngine 自动启动已关闭，HUD中点击 📋管道 可手动启动")
        except Exception as e:
            warmup_logger.warning("  ⚠️  预热失败: %s", e)

    Thread(target=_warm, daemon=True).start()

# ═══════════ 主入口 ═══════════
def _run_main():
    """[修复] 启动入口函数化。

    背景：本模块在父包导入阶段（api.servers 包 __init__ → stream.py → dashboard）
    已被完整加载一次、注册全部路由；`python -m ...dashboard` 时 runpy 会在
    __main__ 命名空间二次 exec 本文件，导致 @app.route 重复注册
    （AssertionError: endpoint frontend_config 已存在）。文件顶部守卫检测到该
    情形会直接委托本函数，避免重复执行顶层路由注册。
    """
    parser = argparse.ArgumentParser(description="Tiandao 流式交互服务")
    parser.add_argument('--port', default=config_get('server', 'port', default=7860), type=int)
    parser.add_argument('--host', default=config_get('server', 'host', default='0.0.0.0'))
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()

    # 模块级赋值（函数内对模块级变量赋值需 global）
    global _server_port
    _server_port = args.port
    # 写入跨进程运行时状态（服务发现用），隧道就绪后 public_url 由隧道管理器补充
    _write_runtime_status(port=args.port)

    # 服务发现：UDP 广播监听（手机端自动发现服务器地址）—— L8 动态激活：失败仅告警不崩溃
    try:
        from common.L5_2_services.api.stream.server.server_discovery import start_discovery
        start_discovery(http_port=args.port)
    except Exception as _discovery_err:  # noqa: BLE001
        print(f"  ⚠️  服务发现监听启动失败(可忽略，手机端可手动输入地址): {_discovery_err}")

    get_logger().setLevel(logging.WARNING)

    print("Tiandao 流式交互服务启动中...")
    print(f"  [1/3] 创建 TiandaoSystem 核心...")
    sys.stdout.flush()
    _get_system_singleton()
    print("  [1/3] TiandaoSystem 就绪")

    print(f"  [2/3] 预热子模块...")
    sys.stdout.flush()
    _warmup_system()

    url = f"http://127.0.0.1:{args.port}/workstation"
    hud_url = f"http://127.0.0.1:{args.port}/hud"
    print(f"  [3/3] Flask 启动: {args.host}:{args.port}")
    print(f"      工作间:      {url}")
    print(f"      后台监控:    {hud_url}")
    print(f"      API Status:  http://127.0.0.1:{args.port}/api/system/status")
    print(f"      WebSocket:   ws://127.0.0.1:{args.port}/ws/realtime")
    print(f"      虚拟屏 WS:   ws://127.0.0.1:{args.port}/ws/screen")
    sys.stdout.flush()

    if not args.no_browser:
        import subprocess as _sp
        import threading as _thr
        def _open_hud():
            import time as _t; _t.sleep(3)
            try:
                import webbrowser as _wb; _wb.open(url)
            except Exception:
                try:
                    _sp.Popen(["cmd", "/c", "start", "", url])
                except Exception as e:
                    logger.debug("_open_hud 操作失败: %s", e)
        _thr.Thread(target=_open_hud, daemon=True).start()

    import logging as _logging
    _logging.getLogger("werkzeug").setLevel(_logging.DEBUG)
    _logging.getLogger("flask.app").setLevel(_logging.DEBUG)
    get_logger().setLevel(_logging.DEBUG)
    get_logger().addHandler(_logging.StreamHandler())
    # 强制打开异常传播并打印到 stdout（sys 用模块顶部全局导入，勿在函数内重复 import）
    _h = _logging.StreamHandler(sys.stdout)
    _h.setLevel(_logging.DEBUG)
    _logging.getLogger().addHandler(_h)
    _logging.getLogger().setLevel(_logging.DEBUG)
    app.config["PROPAGATE_EXCEPTIONS"] = True
    app.config["TRAP_HTTP_EXCEPTIONS"] = True
    app.config["TESTING"] = True  # TESTING 模式会强制传播异常
    app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False)


if __name__ == '__main__':
    _run_main()

# ═══════════ [P405] 加路由，直接返回 client/web/ 下的 HTML 文件 ═══════════
@app.route('/hud')
def hud_page():
    """后台监控页面"""
    import os
    html_path = os.path.join(_find_project_root(), 'client', 'web', 'training_dashboard.html')
    if os.path.exists(html_path):
        return open(html_path, 'r', encoding='utf-8').read()
    return "training_dashboard.html not found", 404

@app.route('/workstation')
def workstation_page():
    """工作间页面"""
    import os
    html_path = os.path.join(_find_project_root(), 'client', 'web', 'workstation.html')
    if os.path.exists(html_path):
        return open(html_path, 'r', encoding='utf-8').read()
    return "workstation.html not found", 404

# P499: 桌宠页面
@app.route('/pet')
def pet_page():
    """桌宠页面"""
    import os
    html_path = os.path.join(_find_project_root(), 'client', 'web', 'desktop_pet.html')
    if os.path.exists(html_path):
        return open(html_path, 'r', encoding='utf-8').read()
    return "desktop_pet.html not found", 404

# P499: 3D 空间壁纸页面
@app.route('/wallpaper3d')
def wallpaper_3d_page():
    """全屏 3D 空间壁纸页面"""
    import os
    html_path = os.path.join(_find_project_root(), 'client', 'web', 'wallpaper_3d.html')
    if os.path.exists(html_path):
        return open(html_path, 'r', encoding='utf-8').read()
    return "wallpaper_3d.html not found", 404

# P499: 获取用户当前壁纸路径
@app.route('/api/wallpaper/current')
def get_current_wallpaper():
    """获取用户当前壁纸路径（从 Windows 注册表读取）"""
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Control Panel\Desktop")
        wallpaper_path, _ = winreg.QueryValueEx(key, "WallPaper")
        winreg.CloseKey(key)
        return jsonify({
            "ok": True,
            "path": wallpaper_path,
            "exists": os.path.exists(wallpaper_path)
        })
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

# P499: 返回壁纸图片（当静态资源用）
@app.route('/api/wallpaper/image')
def get_wallpaper_image():
    """返回用户当前壁纸图片文件"""
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Control Panel\Desktop")
        wallpaper_path, _ = winreg.QueryValueEx(key, "WallPaper")
        winreg.CloseKey(key)
        if os.path.exists(wallpaper_path):
            import mimetypes
            mime_type, _ = mimetypes.guess_type(wallpaper_path)
            with open(wallpaper_path, 'rb') as f:
                return Response(f.read(), mimetype=mime_type or 'image/jpeg')
        return "Wallpaper not found", 404
    except Exception as e:
        return str(e), 500

@app.route('/')
def index_page():
    """首页，重定向到 /hud"""
    return hud_page()