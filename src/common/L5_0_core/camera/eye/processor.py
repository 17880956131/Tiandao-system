"""
CameraEye 处理器模块

包含检测、视觉理解提取、意识注入等功能
"""
from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
import time
from typing import Any, List, Optional

import numpy as np

from common.L5_0_core.camera.eye.types import (
    _HAS_CV2,
    cv2,
    YOLO_CONFIDENCE_THRESH,
    YOLO_NMS_THRESH,
    MOTION_THRESHOLD_LOW,
    MOTION_THRESHOLD_MEDIUM,
    MOTION_THRESHOLD_HIGH,
    EDGE_DENSITY_SIMPLE,
    EDGE_DENSITY_MEDIUM,
    EDGE_DENSITY_COMPLEX,
    COMPLEXITY_SIMPLE,
    COMPLEXITY_MEDIUM,
    COMPLEXITY_COMPLEX,
    COMPLEXITY_VERY_COMPLEX,
    BRIGHTNESS_DARK,
    BRIGHTNESS_BRIGHT,
    COHERENCE_HIGH_THRESH,
    COHERENCE_LOW_THRESH,
    ENTROPY_HIGH_THRESH,
    ENTROPY_LOW_THRESH,
    INTERVAL_MIN,
    INTERVAL_MAX,
    CONFIDENCE_MIN,
    CONFIDENCE_MAX,
    FRAME_HASH_MOD,
)
from common.L1_0_definitions.constants.path_constants import (
    config_get as configuration_get,
    resolve
)
from common.L4_0_engines.vision.yolo.vision.chain import YOLODetectorBackend
from common.L5_0_core.demand_engine import DEMAND_ENGINE
from common.L4_0_engines.cognitive.perception.subscription import get_subscription_manager
from common.L4_1_models.sensory.vision_encoder import VisionEncoderL425
from common.L5_1_system.whole_brain_system import WholeBrainSystem
# 循环依赖: system_orchestrator → system_orchestrator_service → stream_server → stream_server_routes_api → camera_eye → camera_eye_processor
# 循环依赖: stream_server → stream_server_routes_api → camera_eye → camera_eye_processor

_logger = get_logger("camera_eye")


def _init_detector(camera_instance):
    """初始化YOLO检测器"""
    if not _HAS_CV2:
        return
    try:
        import os
        yolo_dir = str(resolve('data_models_dir', 'data/models') / 'yolo' / 'weights')
        model_name = config_get('models', 'default_vision_model', default='yolov8n')
        if not model_name.endswith('.pt'):
            model_name = model_name + '.pt'
        candidates = [os.path.join(yolo_dir, model_name)]
        model_path = ""
        for p in candidates:
            if os.path.exists(p):
                model_path = p
                break

        camera_instance._detector = YOLODetectorBackend(
            model_path=model_path,
            confidence_thresh=YOLO_CONFIDENCE_THRESH,
            nms_thresh=YOLO_NMS_THRESH)
        camera_instance._detector.load_model()
        camera_instance._detector_ready = True
        camera_instance._understanding["detector_ready"] = True
        _logger.info("[CameraEye] YOLO检测器就绪 (%s)", "ultralytics" if model_path else "CV降级")
    except Exception as e:
        _logger.info("[CameraEye] 检测器跳过: %s", e)
        camera_instance._detector_ready = False


def _tick_processor(camera_instance):
    """主处理循环 tick"""
    with camera_instance._frame_lock:
        frame = camera_instance._frame_buffer

    if frame is None:
        camera_instance._generate_noise_frame()
        frame = camera_instance._last_frame
        if frame is not None:
            try:
                _extract_understanding(camera_instance, frame)
            except Exception as e:
                _logger.debug("_tick_processor 操作失败: %s", e)
            try:
                _inject_visual_to_consciousness(camera_instance)
            except Exception as e:
                _logger.debug("_tick_processor 操作失败: %s", e)
        return

    camera_instance._last_frame = frame
    camera_instance._frame_count += 1
    camera_instance._stats["frames_captured"] += 1
    camera_instance._stats["available"] = True

    frame = camera_instance._blend_virtual_screen(frame)

    try:
        t0 = time.time()
        detections = _run_detection(camera_instance, frame)
        _extract_understanding(camera_instance, frame, detections)
        _draw_detection_overlay(camera_instance, frame, detections)
        _inject_visual_to_consciousness(camera_instance, detections)
        camera_instance._stats["last_capture_ms"] = int((time.time() - t0) * 1000)
    except Exception as e:
        camera_instance._stats["capture_errors"] += 1
        _logger.debug("[CameraEye] 抓帧失败: %s", e)


def _run_detection(camera_instance, frame: np.ndarray) -> list:
    """运行目标检测"""
    if not getattr(camera_instance, '_detector_ready', False) or camera_instance._detector is None:
        return []
    try:
        results = camera_instance._detector.detect(frame)
        camera_instance._stats["detections_total"] += len(results)
        return results
    except Exception as e:
        _logger.debug("[CameraEye] 检测失败: %s", e)
        return []


def _draw_detection_overlay(camera_instance, frame: np.ndarray, detections: list):
    """绘制检测结果覆盖层"""
    if not _HAS_CV2 or not detections:
        camera_instance._display_frame = frame
        return
    overlay = frame.copy()
    for det in detections:
        try:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            label = det.label
            conf = det.confidence
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 80), 1)
            text = f"{label} {conf:.0%}"
            cv2.putText(overlay, text, (x1, max(y1 - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 80), 1, cv2.LINE_AA)
        except Exception as e:
            _logger.debug("_draw_detection_overlay 操作失败: %s", e)
    camera_instance._display_frame = overlay


def _extract_understanding(camera_instance, frame: np.ndarray, detections: list = None):
    """提取视觉理解特征"""
    h, w = frame.shape[:2]
    if _HAS_CV2:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame.mean(axis=2).astype(np.uint8)

    mean_bgr = frame.mean(axis=(0, 1)).astype(int)
    r, g, b = int(mean_bgr[2]), int(mean_bgr[1]), int(mean_bgr[0])
    camera_instance._understanding["dominant_rgb"] = [r, g, b]
    camera_instance._understanding["dominant_color"] = f"#{r:02x}{g:02x}{b:02x}"
    camera_instance._understanding["brightness"] = round(float(gray.mean()), 1)

    if _HAS_CV2:
        edges = cv2.Canny(gray, 60, 150)
        camera_instance._understanding["edge_density"] = round(float(edges.mean() / 255.0), 4)

    if camera_instance._last_frame is not None and camera_instance._frame_count > 1 \
            and camera_instance._last_frame.shape == frame.shape:
        if _HAS_CV2:
            prev_gray = cv2.cvtColor(camera_instance._last_frame, cv2.COLOR_BGR2GRAY) \
                if camera_instance._last_frame.shape[-1] == 3 else camera_instance._last_frame
            diff = cv2.absdiff(gray, prev_gray)
        else:
            diff = np.abs(gray.astype(float) - camera_instance._last_frame.mean(axis=2).astype(float))
        mv = float(diff.mean())
        camera_instance._understanding["motion_value"] = round(mv, 2)
        if mv < MOTION_THRESHOLD_LOW:
            camera_instance._understanding["motion_level"] = "静止"
        elif mv < MOTION_THRESHOLD_MEDIUM:
            camera_instance._understanding["motion_level"] = "低"
        elif mv < MOTION_THRESHOLD_HIGH:
            camera_instance._understanding["motion_level"] = "中"
        else:
            camera_instance._understanding["motion_level"] = "高"

    ed = camera_instance._understanding.get("edge_density", 0)
    if ed < EDGE_DENSITY_SIMPLE:
        camera_instance._understanding["complexity"] = COMPLEXITY_SIMPLE
    elif ed < EDGE_DENSITY_MEDIUM:
        camera_instance._understanding["complexity"] = COMPLEXITY_MEDIUM
    elif ed < EDGE_DENSITY_COMPLEX:
        camera_instance._understanding["complexity"] = COMPLEXITY_COMPLEX
    else:
        camera_instance._understanding["complexity"] = COMPLEXITY_VERY_COMPLEX

    hsh = abs(hash(str(mean_bgr) + str(ed))) % FRAME_HASH_MOD
    camera_instance._understanding["frame_hash"] = f"{hsh:08x}"[:8]

    hint = []
    b = camera_instance._understanding["brightness"]
    if b < BRIGHTNESS_DARK:
        hint.append("暗环境")
    elif b > BRIGHTNESS_BRIGHT:
        hint.append("强光")
    if camera_instance._understanding.get("motion_level", "none") in ("中", "高"):
        hint.append("有运动物体")
    if camera_instance._understanding.get("edge_density", 0) > 0.08:
        hint.append("复杂轮廓")
    color = camera_instance._understanding.get("dominant_color", "#000")
    if color.startswith("#") and len(color) == 7:
        rr, gg, bb = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
        if gg > rr and gg > bb:
            hint.append("偏绿")
        elif bb > rr and bb > gg:
            hint.append("偏蓝")
        elif rr > gg and rr > bb:
            hint.append("偏暖")
    camera_instance._understanding["objects_hint"] = hint

    if detections:
        detected_objects = []
        for det in detections:
            detected_objects.append({
                "label": det.label,
                "confidence": round(float(det.confidence), 3),
                "center": [round(float(c), 1) for c in det.center] if det.center else [0, 0],
                "area_pct": round(float(det.area) / (h * w) * 100, 1),
            })
        labels = list(set(d["label"] for d in detected_objects))
        confs = [d["confidence"] for d in detected_objects]
        avg_conf = round(sum(confs) / len(confs), 3) if confs else 0
        camera_instance._understanding["detections"] = detected_objects
        camera_instance._understanding["detection_count"] = len(detected_objects)
        camera_instance._understanding["detection_labels"] = labels
        camera_instance._understanding["detection_avg_conf"] = avg_conf
        for label in labels:
            if label not in hint:
                hint.append(label)
        camera_instance._understanding["objects_hint"] = hint
    else:
        camera_instance._understanding["detections"] = []
        camera_instance._understanding["detection_count"] = 0
        camera_instance._understanding["detection_labels"] = []
        camera_instance._understanding["detection_avg_conf"] = 0


def _get_orchestrator(camera_instance):
    """获取系统编排器 - 多路径查找"""
    if camera_instance._system is not None:
        orch = getattr(camera_instance._system, "_orchestrator", None)
        if orch is not None:
            return orch
        orch = getattr(camera_instance._system, "learn_orchestrator", None)
        if orch is not None:
            return orch

    try:
        # 延迟导入: 循环依赖 (camera_eye_processor <-> system_orchestrator),待重构提取共享部分到更底层
        # 完整链路: system_orchestrator → system_orchestrator_service → stream_server → stream_server_routes_api → camera_eye → camera_eye_processor
        from common.L5_2_services.orchestrators.system_orchestrator import SystemOrchestrator
        orch = getattr(SystemOrchestrator, "_instance", None)
        if orch is not None:
            return orch
    except Exception as e:
        _logger.debug("_get_orchestrator 操作失败: %s", e)

    try:
        # 延迟导入: 循环依赖 (camera_eye_processor <-> stream_server),待重构提取共享部分到更底层
        # 完整链路: stream_server → stream_server_routes_api → camera_eye → camera_eye_processor
        from common.L5_0_core.stream_server import STATE as _ss_state
        orch = _ss_state.get("_orchestrator")
        if orch is not None:
            return orch
    except Exception as e:
        _logger.debug("_get_orchestrator 操作失败: %s", e)

    try:
        # 延迟导入: 循环依赖 (camera_eye_processor <-> stream_server),待重构提取共享部分到更底层
        # 完整链路: stream_server → stream_server_routes_api → camera_eye → camera_eye_processor
        from common.L5_0_core.stream_server import _get_system_singleton as _get_sys
        sys = _get_sys()
        if sys is not None:
            orch = getattr(sys, "_orchestrator", None)
            if orch is not None:
                return orch
            orch = getattr(sys, "learn_orchestrator", None)
            if orch is not None:
                return orch
    except Exception as e:
        _logger.debug("_get_orchestrator 操作失败: %s", e)

    try:
        sys = WholeBrainSystem.get_instance()
        if sys is not None:
            orch = getattr(sys, "_orchestrator", None)
            if orch is not None:
                return orch
    except Exception as e:
        _logger.debug("_get_orchestrator 操作失败: %s", e)

    return None


def _inject_visual_to_consciousness(camera_instance, detections: list = None):
    """
    将视觉特征注入到意识矩阵 - 每帧都执行
    """
    detections = detections or []
    inject_success = False
    error_msg = ""
    consciousness_state = {}

    feature = _frame_to_feature(camera_instance, camera_instance._last_frame) \
        if camera_instance._last_frame is not None \
        else np.zeros(256, dtype=np.float32)

    # 第一阶段：更新需求引擎
    if detections:
        try:
            semantic = np.zeros(256, dtype=np.float32)
            offset = 0
            seen_labels = set()
            for det in detections:
                if det.label in seen_labels:
                    continue
                seen_labels.add(det.label)
                label_hash = abs(hash(det.label)) % 256
                conf = float(det.confidence)
                pos = (offset + label_hash) % 256
                semantic[pos] += min(1.0, conf * 2.0)
                semantic[(pos + 1) % 256] += min(0.5, conf)
                offset = (offset + 47) % 256
            if np.abs(semantic).sum() > 0:
                DEMAND_ENGINE.update(semantic.astype(np.float32))
                camera_instance._stats["detections_injected"] = \
                    camera_instance._stats.get("detections_injected", 0) + 1
                _logger.info("[CameraEye] ✅ 需求引擎注入成功 | 检测到: %s", list(seen_labels))
        except Exception as e:
            error_msg = f"需求引擎注入失败: {e}"
            _logger.warning("[CameraEye] ⚠️ %s", error_msg)

    # 第二阶段：更新意识矩阵
    try:
        orch = _get_orchestrator(camera_instance)

        if orch is None:
            error_msg += " | 无法找到系统编排器（所有路径均失败）"
            # [P494] 无编排器跳过意识更新属正常降级（感知采集不受影响），高频噪音降为 debug
            _logger.debug("[CameraEye] ⚠️ 系统编排器未就绪")
        elif not hasattr(orch, '_consciousness') or orch._consciousness is None:
            error_msg += " | orchestrator._consciousness 未初始化"
            _logger.warning("[CameraEye] ⚠️ 编排器没有意识矩阵")
        else:
            attn = orch._extract_attention_from_model() if hasattr(orch, '_extract_attention_from_model') else None
            stability = orch._get_verification_stability() if hasattr(orch, '_get_verification_stability') else 0.5

            hilbert_sf = stability
            if hasattr(orch, '_hilbert_bridge') and orch._hilbert_bridge is not None:
                try:
                    hib_result = orch._hilbert_bridge.feed(feature, concept_label="camera_frame")
                    hilbert_sf = hib_result.stability_factor
                    _logger.debug("[CameraEye] Hilbert 稳定性因子: %.3f", hilbert_sf)
                except Exception as e:
                    _logger.debug("[CameraEye] Hilbert 桥接失败: %s", e)

            orch._consciousness.update(
                feature,
                attention=attn,
                residual=True,
                residual_weight=hilbert_sf * 0.25
            )
            _apply_consciousness_feedback(camera_instance, orch)

            try:
                cs = orch.get_consciousness_state() if hasattr(orch, 'get_consciousness_state') else {}
                consciousness_state = {
                    "energy": cs.get('energy', 0.0),
                    "entropy": cs.get('entropy', 0.0),
                    "coherence": cs.get('coherence', 0.5),
                    "hilbert_sf": hilbert_sf,
                    "stability": stability,
                }
            except Exception as e:
                _logger.debug("_inject_visual_to_consciousness 操作失败: %s", e)

            inject_success = True
            camera_instance._stats["features_injected"] = \
                camera_instance._stats.get("features_injected", 0) + 1
            if detections:
                _logger.info(
                    "[CameraEye] ✅ 意识矩阵注入成功 | 检测:%d 标签:%s 能量:%.3f 熵:%.3f 一致性:%.3f",
                    len(detections),
                    [d.label for d in detections[:3]],
                    consciousness_state.get('energy', 0),
                    consciousness_state.get('entropy', 0),
                    consciousness_state.get('coherence', 0)
                )
            else:
                _logger.info(
                    "[CameraEye] ✅ 视觉感知注入 | 能量:%.3f 熵:%.3f 一致性:%.3f",
                    consciousness_state.get('energy', 0),
                    consciousness_state.get('entropy', 0),
                    consciousness_state.get('coherence', 0)
                )

            # 触发高置信度检测的学习周期
            if detections and hasattr(orch, 'is_ready') and orch.is_ready():
                high_conf_dets = [d for d in detections
                                  if d.confidence > 0.6 and d.label not in ("person", "background", "object")]
                if high_conf_dets:
                    for d in high_conf_dets[:2]:
                        try:
                            trace = orch.run_learn_cycle(
                                goal=f"检测到: {d.label} (置信度: {d.confidence:.0%})",
                                source_type="explore",
                            )
                            _logger.info(
                                "[CameraEye] 学习周期触发 | 目标:%s 概念:%d 三元组:%d",
                                d.label, trace.total_concepts_learned, trace.total_triples_injected
                            )
                        except Exception as e:
                            _logger.debug("[CameraEye] 学习周期触发失败: %s", e)

    except Exception as e:
        error_msg += f" | 意识注入异常: {e}"
        _logger.error("[CameraEye] ❌ 意识注入异常: %s", e)

    camera_instance._stats["last_inject_time"] = time.time()
    camera_instance._stats["last_inject_success"] = inject_success
    camera_instance._stats["last_inject_error"] = error_msg if error_msg else None
    camera_instance._stats["consciousness_state"] = consciousness_state

    try:
        mgr = get_subscription_manager()
        mgr.record_injection("camera_eye", inject_success)
        mgr.record_message("camera_eye")
    except Exception as e:
        _logger.debug("_inject_visual_to_consciousness 操作失败: %s", e)


def _frame_to_feature(camera_instance, frame: np.ndarray) -> np.ndarray:
    """视觉特征编码"""
    encoded = _try_vision_encoder(camera_instance, frame)
    if encoded is not None:
        return encoded
    h, w = frame.shape[:2]
    step_h = max(1, h // 16)
    step_w = max(1, w // 16)
    small = frame[::step_h, ::step_w, :][:16, :16, :].astype(np.float32) / 255.0
    feature = small.reshape(-1)[:256]
    if feature.shape[0] < 256:
        feature = np.pad(feature, (0, 256 - feature.shape[0]), mode='constant')
    return feature.astype(np.float32)


def _try_vision_encoder(camera_instance, frame: np.ndarray):
    """尝试使用 VisionEncoder 编码"""
    try:
        if not hasattr(camera_instance, '_vision_enc_cache'):
            camera_instance._vision_enc_cache = VisionEncoderL425()
            camera_instance._vision_enc_cache._warm_model()
        ve = camera_instance._vision_enc_cache
        if frame.shape[:2] != (224, 224):
            import cv2
            frame = cv2.resize(frame, (224, 224))
        result = ve.extract_features(frame)
        vf = result.get("visual_features")
        if vf is not None:
            arr = np.asarray(vf, dtype=np.float32).flatten()
            if arr.shape[0] < 256:
                arr = np.pad(arr, (0, 256 - arr.shape[0]))
            return arr[:256].astype(np.float32)
    except Exception as e:
        _logger.debug("_try_vision_encoder 操作失败: %s", e)
    return None


def _apply_consciousness_feedback(camera_instance, orch) -> None:
    """应用意识反馈调节参数"""
    try:
        cs = orch.get_consciousness_state() if hasattr(orch, 'get_consciousness_state') else {}
        coherence = float(cs.get('coherence', 0.5))
        entropy = float(cs.get('entropy', 0.5))
        if coherence > COHERENCE_HIGH_THRESH:
            camera_instance._interval_s = max(INTERVAL_MIN, camera_instance._interval_s - 0.1)
            camera_instance._confidence_threshold = max(CONFIDENCE_MIN,
                                                        getattr(camera_instance, '_confidence_threshold', 0.5) - 0.01)
        elif coherence < COHERENCE_LOW_THRESH:
            camera_instance._interval_s = min(INTERVAL_MAX, camera_instance._interval_s + 0.15)
            camera_instance._confidence_threshold = min(CONFIDENCE_MAX,
                                                         getattr(camera_instance, '_confidence_threshold', 0.5) + 0.03)
        if entropy > ENTROPY_HIGH_THRESH:
            camera_instance._confidence_threshold = min(CONFIDENCE_MAX,
                                                         getattr(camera_instance, '_confidence_threshold', 0.5) + 0.02)
        elif entropy < ENTROPY_LOW_THRESH:
            camera_instance._confidence_threshold = max(CONFIDENCE_MIN,
                                                        getattr(camera_instance, '_confidence_threshold', 0.5) - 0.02)
    except Exception as e:
        _logger.debug("_apply_consciousness_feedback 操作失败: %s", e)
