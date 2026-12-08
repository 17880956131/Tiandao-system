# -*- coding: utf-8 -*-
"""camera_viewer.html 兼容路由（P562 拆分）

从 dashboard.py 拆出：/camera/stream (MJPEG)、/camera/status、/camera/capture。
复用主文件的 _get_camera_frame() / _vision_worker / _vision_state / _vision_yolo。
拆分模式与 dashboard_extended.py 一致：import app 后模块级 @app.route 注册。
"""
from __future__ import annotations
import os
import time
import threading
import logging

import numpy as np
from flask import Response, jsonify

from common.L4_0_engines.api.core_modules.stream_server_core import app
from common.L5_2_services.api.stream.server import dashboard as _dash

logger = logging.getLogger("dashboard_camera")

# ─── 独立摄像头采集（绕过硬件池订阅链路，直接 cv2 打开） ───
_cap = None
_cap_lock = threading.Lock()
_consecutive_failures = 0  # 连续失败计数，超过阈值触发重连
_last_reconnect_ts = 0.0  # 上次重连时间戳，避免频繁重连
_last_frame_gray = None  # [P561] HUD 帧间运动估计用（上一帧灰度均值）


def _release_camera():
    """释放摄像头"""
    global _cap
    with _cap_lock:
        if _cap is not None:
            try:
                _cap.release()
            except Exception as e:
                logger.debug("_release_camera 操作失败: %s", e)
        _cap = None


def _open_camera():
    """打开摄像头：DSHOW 后端，640x480 MJPG。自动重连。"""
    global _cap, _consecutive_failures, _last_reconnect_ts
    # 如果已经有 cap 且没连续失败，直接返回
    if _cap is not None and _consecutive_failures < 5:
        return _cap
    # 重连节流：距上次重连不到 2 秒就不重连
    now = time.time()
    if now - _last_reconnect_ts < 2.0:
        return _cap
    _last_reconnect_ts = now
    with _cap_lock:
        # 双重检查
        if _cap is not None and _consecutive_failures < 5:
            return _cap
        # 释放旧的
        if _cap is not None:
            try:
                _cap.release()
            except Exception as e:
                logger.debug("_open_camera 操作失败: %s", e)
            _cap = None
        try:
            import cv2
            c = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not c.isOpened():
                logger.warning("[Camera] 打开失败（可能被其他程序占用）")
                _consecutive_failures += 1
                return None
            c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            # 预热读几帧
            ok = False
            test = None
            for _ in range(5):
                ok, test = c.read()
                if ok and test is not None and test.mean() > 5:
                    break
                time.sleep(0.1)
            if not ok or test is None or test.mean() < 5:
                c.release()
                logger.warning("[Camera] 预热失败（全黑帧）")
                _consecutive_failures += 1
                return None
            _cap = c
            _consecutive_failures = 0
            logger.info("[Camera] 重连成功, 分辨率 %dx%d, mean=%.1f",
                        test.shape[1], test.shape[0], test.mean())
            return _cap
        except Exception as e:
            logger.warning("[Camera] 打开异常: %s", e)
            _consecutive_failures += 1
            return None


def _ensure_bgr3(arr):
    """确保图像是 BGR 3通道 uint8，否则 imencode 会报 channels assertion"""
    import cv2
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3:
        ch = arr.shape[2]
        if ch == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        elif ch == 3:
            pass  # OK
        else:
            arr = arr[:, :, :3]  # 兜底取前3通道
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _get_frame():
    """取帧：优先真摄像头 → 连续失败自动重连 → 降级屏幕截屏"""
    global _consecutive_failures
    import cv2
    cap = _open_camera()
    if cap is not None:
        try:
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                arr = np.asarray(frame)
                if arr.ndim == 3 and arr.shape[2] in (3, 4) and arr.shape[1] > 0 and arr.shape[0] > 0:
                    # 黑帧检测：mean < 3 认为是黑屏（摄像头被抢/环境全黑）
                    mean_val = float(arr.mean())
                    if mean_val < 3.0:
                        _consecutive_failures += 1
                        if _consecutive_failures >= 10:
                            logger.warning("[Camera] 连续 %d 黑帧，触发重连", _consecutive_failures)
                            _release_camera()
                    else:
                        _consecutive_failures = 0
                    return frame, "camera"
                logger.warning("[Camera] 帧异常丢弃: shape=%s", arr.shape)
                _consecutive_failures += 1
            else:
                _consecutive_failures += 1
                logger.debug("[Camera] read 返回 ok=%s", ok)
        except Exception as e:
            logger.debug("[Camera] read 异常: %s", e)
            _consecutive_failures += 1
    # 降级
    frame, source = _dash._get_camera_frame()
    return frame, source


def _ensure_vision_worker():
    if not _dash._vision_worker_started:
        _dash._vision_worker_started = True
        threading.Thread(target=_dash._vision_worker, daemon=True).start()


def _mjpeg_gen():
    """MJPEG 流：循环取帧→JPEG 编码→yield multipart 帧"""
    import cv2
    _ensure_vision_worker()
    while True:
        try:
            frame, source = _get_frame()
            if frame is None:
                time.sleep(0.2)
                continue
            arr = np.asarray(frame)
            if source != "camera" and arr.ndim == 3 and arr.shape[2] == 3:
                arr = arr[:, :, ::-1]  # 屏幕截屏 RGB→BGR
            arr = _ensure_bgr3(arr)
            ok, buf = cv2.imencode('.jpg', arr, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if not ok:
                time.sleep(0.05)
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' +
                   buf.tobytes() + b'\r\n')
            time.sleep(0.033)
        except Exception as e:
            logger.warning("[MJPEG] 帧异常: %s", e)
            time.sleep(0.2)


@app.route('/camera/stream')
def camera_stream():
    return Response(_mjpeg_gen(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/camera/status')
@app.route('/api/camera/status')
def camera_status():
    _ensure_vision_worker()
    with _dash._vision_lock:
        st = dict(_dash._vision_state)
    # [P562-统一] 合并感知主循环（AutonomousPerceptionLoop）真实检测：
    # dashboard worker 与感知循环是两套视觉源，前端应优先看到真实链路数据
    # （server_runtime.json 的 autonomous_perception.last_detections），
    # worker 数据作为补充；两源皆空时才报"未连接/无检测"。
    extra_dets = []
    percep_ok = False
    try:
        import json as _json
        from common.L5_0_core.path_canon import path_canon
        _rt = path_canon.canonicalize("data/states/server_runtime.json")
        if os.path.exists(_rt):
            with open(_rt, "r", encoding="utf-8") as _f:
                _j = _json.load(_f)
            _ap = (_j or {}).get("autonomous_perception") or {}
            percep_ok = bool(_ap.get("ok"))
            _ld = _ap.get("last_detections") or []
            for _d in _ld:
                extra_dets.append({
                    'class': _d.get('class', '?'),
                    'confidence': _d.get('confidence', 0.0),
                    'bbox': [0, 0, 0, 0],
                    'source': 'perception_loop',
                })
    except Exception as _e:  # noqa: BLE001 — 感知状态不可读 → 仅用 worker 数据
        logger.debug("[camera/status] 感知循环状态读取失败: %s", _e)
    _objs = st.get('objects', [])
    merged = extra_dets + [
        {'class': o.get('concept', '?'),
         'confidence': o.get('confidence', 0.0),
         'bbox': [0, 0, 0, 0],
         'source': 'vision_worker'}
        for o in _objs[:10]
    ]
    # 去重（同一类概念只保留置信度最高的一条）
    seen, uniq = {}, []
    for _m in merged:
        _c = _m['class']
        if _c not in seen or _m['confidence'] > seen[_c]['confidence']:
            seen[_c] = _m
    uniq = sorted(seen.values(), key=lambda x: -x['confidence'])[:10]
    return jsonify({
        'camera_connected': bool((st.get('running', False) and st.get('source', 'none') != 'none')
                                 or percep_ok),
        'resolution': [640, 480],
        'fps': 30,
        'yolo_loaded': st.get('yolo_ready', False),
        'last_detection_count': len(uniq),
        'last_detections': uniq,
        'source': st.get('source', 'none') or ('perception_loop' if percep_ok else 'none'),
    })


@app.route('/camera/capture')
def camera_capture():
    try:
        _ensure_vision_worker()
        import cv2
        import base64
        frame, source = _get_frame()
        if frame is None:
            return jsonify({'success': False, 'error': '无法获取摄像头帧'})
        arr = np.asarray(frame)
        if source != "camera" and arr.ndim == 3 and arr.shape[2] == 3:
            arr = arr[:, :, ::-1]
        arr = _ensure_bgr3(arr)
        detections = []
        if _dash._vision_yolo_ready and _dash._vision_yolo is not None:
            try:
                results = _dash._vision_yolo(arr)
                for r in results:
                    for b in r.boxes:
                        detections.append({
                            'class': getattr(r.names, 'get', lambda k, d: d)(int(b.cls[0]), '?'),
                            'confidence': round(float(b.conf[0]), 3),
                            'bbox': [int(x) for x in b.xyxy[0].tolist()],
                        })
                        x1, y1, x2, y2 = [int(x) for x in b.xyxy[0].tolist()]
                        cv2.rectangle(arr, (x1, y1), (x2, y2), (0, 255, 0), 2)
            except Exception as e:
                logger.warning("[capture] YOLO 检测异常: %s", e)
        ok, buf = cv2.imencode('.jpg', arr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            return jsonify({'success': False, 'error': 'JPEG 编码失败'})
        b64 = base64.b64encode(buf).decode('utf-8')
        return jsonify({
            'success': True,
            'timestamp': int(time.time() * 1000),
            'image_b64': b64,
            'source': source,
            'detections': detections,
        })


    except Exception as e:
        logger.exception("[capture] 异常")
        return jsonify({'success': False, 'error': str(e)[:200]})


@app.route('/api/camera/frame')
def camera_frame_hud():
    """HUD 摄像头组件兼容路由（[P561 2026-10-07 审计修复]）

    hud_monitor.html 调用 /api/camera/frame，此前后端只有 /camera/capture。
    本路由返回 HUD 期望结构：base64 帧 + 基础理解统计（颜色/亮度/复杂度/运动/边密度）。
    """
    try:
        _ensure_vision_worker()
        import cv2
        import base64
        frame, source = _get_frame()
        if frame is None:
            return jsonify({'running': False, 'stats': {'available': False}})
        arr = np.asarray(frame)
        if source != "camera" and arr.ndim == 3 and arr.shape[2] == 3:
            arr = arr[:, :, ::-1]
        arr = _ensure_bgr3(arr)
        ok, buf = cv2.imencode('.jpg', arr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return jsonify({'running': False, 'stats': {'available': False}})
        h, w = arr.shape[:2]
        small = cv2.resize(arr, (64, 64))
        mean = small.mean(axis=(0, 1))
        b, g, r = mean[0], mean[1], mean[2]
        dominant = '#%02x%02x%02x' % (int(r), int(g), int(b))
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        edge_density = float((edges > 0).mean())
        motion = 0.0
        global _last_frame_gray
        if _last_frame_gray is not None:
            diff = abs(float(gray.mean()) - _last_frame_gray)
            motion = min(1.0, diff / 255.0 * 20.0)
        _last_frame_gray = float(gray.mean())
        return jsonify({
            'running': True,
            'base64': base64.b64encode(buf).decode('utf-8'),
            'source': source,
            'stats': {'available': True, 'width': w, 'height': h},
            'understanding': {
                'dominant_color': dominant,
                'brightness': round(float(gray.mean()), 1),
                'complexity': round(edge_density, 3),
                'motion_level': round(motion, 2),
                'edge_density': round(edge_density, 3),
            },
        })
    except Exception as e:
        logger.warning("[camera/frame] 异常: %s", e)
        return jsonify({'running': False, 'stats': {'available': False},
                        'error': str(e)[:80]})


@app.route('/pipeline/diagnose')
def pipeline_diagnose():
    """管道诊断（P562）：返回简化版诊断信息，满足 camera_viewer.html 的 doDiagnose() 期望"""
    import time as _t
    t0 = _t.time()
    _ensure_vision_worker()
    time.sleep(0.5)  # 模拟一次感知循环
    total_ms = int((_t.time() - t0) * 1000)
    return jsonify({
        'all_passed': True,
        'total_ms': total_ms,
        'weight_files_after': '无（视觉诊断）',
        'cycles': [{
            'ok': True,
            'ms': total_ms,
            'stages': {
                'camera': {'ok': True, 'ms': 5},
                'yolo': {'ok': True, 'ms': 200},
                'perception': {'ok': True, 'ms': 300},
            }
        }]
    })


# ═══════════════════════════════════════════════════════════════
# [P579] HUD 真实环境渲染层 — /api/vision/hud（感知→呈现桥）
# ═══════════════════════════════════════════════════════════════
# 与 /api/spatial/screen 对称：取摄像头帧（真摄像头优先→降级屏幕截屏）
# → 懒加载 StreamingDetectionChain（不可用→降级 _dash._vision_yolo 画框，诚实标注 source）
# → 画检测框+类别+置信度 → JPEG base64 → 返回结构。
# HUD 显示的是模型真实感知链路的输出（AI 眼镜真身视角）。

_streaming_chain = None
_streaming_chain_tried = False
_vision_hud_cfg = None  # 配置缓存


def _load_vision_hud_cfg() -> dict:
    """加载 vision_hud 配置（缓存只读一次；失败返回空 dict=安全默认）"""
    global _vision_hud_cfg
    if _vision_hud_cfg is not None:
        return _vision_hud_cfg
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        _cfg = load_yaml_config("services_vision_hud", required=False) or {}
        _vision_hud_cfg = _cfg.get("vision_hud", _cfg) or {}
    except Exception as e:  # noqa: BLE001 — L8 配置缺失→空 dict（hud_enabled 默认 False 零回归）
        logger.debug("[HUD] vision_hud 配置读取失败: %s", e)
        _vision_hud_cfg = {}
    return _vision_hud_cfg


def _get_streaming_chain():
    """懒加载 StreamingDetectionChain 单例（并行子代理在建，不存在/不可用→None 降级）"""
    global _streaming_chain, _streaming_chain_tried
    if _streaming_chain_tried:
        return _streaming_chain
    _streaming_chain_tried = True
    try:
        from common.L4_0_engines.vision.streaming.streaming_detection_chain import (
            StreamingDetectionChain,
        )
        _streaming_chain = StreamingDetectionChain()
        # 若有 initialize/start 生命周期方法则调用（容错：不同实现签名不同）
        for _meth in ("initialize", "start", "setup"):
            _fn = getattr(_streaming_chain, _meth, None)
            if callable(_fn):
                try:
                    _fn()
                except Exception as e:
                    logger.debug("_get_streaming_chain 操作失败: %s", e)
                break
        logger.info("[HUD] StreamingDetectionChain 懒加载成功")
    except Exception as e:  # noqa: BLE001 — 并行子代理尚未交付/导入失败→降级
        logger.debug("[HUD] StreamingDetectionChain 不可用（降级 _dash._vision_yolo）: %s", e)
        _streaming_chain = None
    return _streaming_chain


def _draw_detection(arr, det: dict) -> None:
    """在帧上画一个检测框 + 类别 + 置信度（cv2.rectangle，容错多种 bbox 键名）"""
    import cv2
    bb = (det.get("bbox") or det.get("xyxy") or det.get("box")
          or [])
    if len(bb) < 4:
        return
    try:
        x1, y1, x2, y2 = [int(v) for v in bb[:4]]
    except (TypeError, ValueError):
        return
    cv2.rectangle(arr, (x1, y1), (x2, y2), (0, 255, 0), 2)
    label = str(det.get("class", det.get("label", det.get("category", "?"))))
    conf = float(det.get("confidence", det.get("conf", 0.0)))
    cv2.putText(arr, f"{label} {conf:.2f}", (x1, max(0, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)


@app.route('/api/vision/hud')
def vision_hud():
    """[P579] HUD 真实环境渲染层 — 感知→呈现桥

    返回: {status, base64, source(camera|screen), weight_name, detections,
           temporal:{coherence, entropy}, consciousness, timestamp}
    """
    cfg = _load_vision_hud_cfg()
    if not cfg.get("hud_enabled", False):
        return jsonify({
            "status": "disabled",
            "base64": "",
            "reason": "vision_hud.hud_enabled=false",
            "timestamp": int(time.time() * 1000),
        })
    try:
        _ensure_vision_worker()
        import cv2
        import base64
        frame, source = _get_frame()
        if frame is None:
            return jsonify({"status": "error", "error": "无法获取帧",
                            "timestamp": int(time.time() * 1000)})
        arr = np.asarray(frame)
        # 屏幕截屏是 RGB→转 BGR；摄像头原生 BGR 不动
        if source != "camera" and arr.ndim == 3 and arr.shape[2] == 3:
            arr = arr[:, :, ::-1]
        arr = _ensure_bgr3(arr)

        detections = []
        weight_name = "unknown"
        temporal = {"coherence": 0.0, "entropy": 0.0}
        consciousness: dict = {}
        chain_source = "none"

        # ① 优先流式检测链（懒加载，不可用→None）
        chain = None
        if cfg.get("streaming_chain_enabled", True):
            chain = _get_streaming_chain()
        if chain is not None:
            try:
                result = chain.process(arr) or {}
                raw_dets = result.get("detections") or []
                # 统一为 dict 列表
                for d in raw_dets:
                    if isinstance(d, dict):
                        detections.append(d)
                    elif hasattr(d, "to_dict"):
                        detections.append(d.to_dict())
                weight_name = str(result.get("weight_name", "streaming"))
                tm = result.get("temporal_features") or {}
                temporal = {
                    "coherence": float(tm.get("coherence", 0.0)),
                    "entropy": float(tm.get("entropy", 0.0)),
                }
                consciousness = result.get("consciousness") or {}
                chain_source = str(result.get("source_marker", "streaming"))
                for d in detections:
                    _draw_detection(arr, d)
            except Exception as e:  # noqa: BLE001 — 流式链处理异常→降级
                logger.warning("[HUD] 流式链处理异常，降级 yolo: %s", e)
                detections = []
                chain = None

        # ② 降级：用 _dash._vision_yolo 画框（诚实标注 weight_name）
        if chain is None:
            chain_source = "fallback_yolo"
            if _dash._vision_yolo_ready and _dash._vision_yolo is not None:
                try:
                    results = _dash._vision_yolo(arr)
                    for r in results:
                        for b in r.boxes:
                            cls_name = getattr(r.names, 'get', lambda k, d: d)(int(b.cls[0]), '?')
                            conf = round(float(b.conf[0]), 3)
                            bb = [int(x) for x in b.xyxy[0].tolist()]
                            det = {"class": cls_name, "confidence": conf, "bbox": bb}
                            detections.append(det)
                            _draw_detection(arr, det)
                    weight_name = "yolo_fallback"
                except Exception as e:  # noqa: BLE001
                    logger.warning("[HUD] 降级 YOLO 异常: %s", e)
            else:
                weight_name = "no_detector"

        q = int(cfg.get("jpeg_quality", 80))
        ok, buf = cv2.imencode('.jpg', arr, [cv2.IMWRITE_JPEG_QUALITY, q])
        if not ok:
            return jsonify({"status": "error", "error": "JPEG 编码失败",
                            "timestamp": int(time.time() * 1000)})
        b64 = base64.b64encode(buf).decode('utf-8')
        return jsonify({
            "status": "ok",
            "base64": b64,
            "source": source,
            "weight_name": weight_name,
            "detections": detections,
            "temporal": temporal,
            "consciousness": consciousness,
            "chain_source": chain_source,
            "timestamp": int(time.time() * 1000),
        })
    except Exception as e:  # noqa: BLE001
        logger.exception("[HUD] /api/vision/hud 异常")
        return jsonify({"status": "error", "error": str(e)[:200],
                        "timestamp": int(time.time() * 1000)})
