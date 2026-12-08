from __future__ import annotations
from common.L3_0_base import BaseModule

import base64
import io
import logging
from common.L1_0_definitions.brand import get_logger
import threading
import time
from typing import Any, Dict, Optional

import numpy as np

from common.L1_0_definitions.constants.path_constants import (
    config_get as configuration_get,
    resolve
)
from common.L3_0_base.base.module.system_registry import get_system, get_orchestrator

_logger = get_logger("camera_eye")

try:
    import cv2
    _HAS_CV2 = True
except ImportError as e:
    _logger.debug("camera_eye 执行失败: %s", e)
    _HAS_CV2 = False
    cv2 = None


class CameraEye(BaseModule):
    def __init__(self, width: int = 320, height: int = 240):
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._frame_buffer: Optional[np.ndarray] = None
        self._frame_lock = threading.Lock()
        # [R8-B2 2026-10-27] 帧元数据：写侧同锁记录时间戳/来源（供消费侧新鲜度闸/去重/打标）
        self._frame_ts: float = 0.0
        self._frame_source: str = ""
        self._interval_s = 1.5
        self._width = width
        self._height = height
        self._last_frame: Optional[np.ndarray] = None
        self._frame_count = 0
        self._detector = None
        self._detector_ready = False
        self._display_frame: Optional[np.ndarray] = None
        self._virtual_mode = True
        self._understanding: Dict[str, Any] = {
            "dominant_color": "#000000",
            "dominant_rgb": [0, 0, 0],
            "edge_density": 0.0,
            "motion_level": "none",
            "motion_value": 0.0,
            "complexity": "low",
            "brightness": 0.0,
            "frame_hash": "",
            "objects_hint": [],
            "detections": [],
            "detector_ready": False,
        }
        self._stats = {
            "frames_captured": 0,
            "capture_errors": 0,
            "last_capture_ms": 0,
            "features_injected": 0,
            "available": False,
            "virtual_mode": True,
            "detections_total": 0,
        }
        self._system = None
        self._pool_sub_id = "camera_eye"

        # [P761] 训练预编码槽：后台线程预取桌面截图+64x64归一化+encode_vision(128维)，
        # 训练步直接读槽，不再同步 capture_screen+PIL resize+encode_vision（40-160ms/步）。
        # 失败安全：槽未就绪→训练步降级回原路径截屏编码（不崩）。
        self._p761_precook = None  # dict: images(1,3,64,64)float32 / feat(1,128)tensor / ts / source
        self._p761_precook_lock = threading.Lock()
        self._p761_encoder = None
        self._p761_enabled = True

    def bind(self, system=None):
        self._system = system

    def start(self, interval_s: float = None, use_config_manager: bool = True):
        """
        启动 CameraEye

        Args:
            interval_s: 感知分析间隔
            use_config_manager: 是否使用配置管理器进行订阅（默认True，禁止硬编码）
        """
        if interval_s is None:
            interval_s = configuration_get('perception', 'camera_eye_interval_s', default=2.0)
        if self._running:
            return
        self._interval_s = interval_s

        # [P607 依赖分层] L2 外围原生层默认不加载 ultralytics YOLO：
        # _init_detector() 内部 load_model() 触发 native(ultralytics) 首次加载 →
        # 0xc06d007f(KERNELBASE 0xc483a) 装配期崩溃窗口。enable_native=false 时跳过，
        # _detector_ready=False → 后续 detect() 自动降级为无检测（虚拟/合成帧）。
        # [P502-v10i 原因级解耦] YOLO 装配期首载与 enable_native 解耦：
        # enable_native 仅放开原生取流(cv2/DSHOW)；是否在主进程装配期加载 ultralytics
        # YOLO 由独立开关 enable_native_yolo 决定。二者均真才 _init_detector()，
        # 避免翻 enable_native 总闸后装配期并发 native 首载 → 0xc06d007f 进程级硬崩。
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _lay = (load_yaml_config("component_registry") or {}).get("layering") or {}
            _p607_enabled = bool(_lay.get("enabled", False))
            _p607_native = bool(_lay.get("enable_native", False))
            _p607_yolo = bool(_lay.get("enable_native_yolo", False))
        except Exception as e:  # noqa: BLE001 — 配置不可读走现状（保守加载）
            _logger.warning("start 执行失败: %s", e)
            _p607_enabled, _p607_native, _p607_yolo = False, True, True
        # 仅当「分层生效 ∧ 原生模式 ∧ 显式允许装配期 YOLO」三者全真才加载检测器；
        # enable_native_yolo=false 时主进程装配期绝不 import ultralytics。
        if _p607_enabled and not (_p607_native and _p607_yolo):
            self._detector = None
            self._detector_ready = False
            _logger.info(
                "[P607][L2] CameraEye YOLO 检测器不随启动加载 "
                "(enabled=%s enable_native=%s enable_native_yolo=%s)，"
                "降级为无检测模式；cv2 取流/池帧订阅不受影响",
                _p607_enabled, _p607_native, _p607_yolo)
        else:
            self._init_detector()

        # 配置驱动的订阅方式（推荐）
        if use_config_manager:
            try:
                from common.L4_0_engines.cognitive.perception.subscription import (
                    PerceptionSubscriptionManager, get_subscription_manager
                )
                mgr = get_subscription_manager()
                if mgr._running:
                    # 通过订阅管理器订阅，不直接操作 UnifiedSensorPool
                    status = mgr.get_subscriber_status("camera_eye")
                    if status and status.get("state") == "active":
                        _logger.info("[CameraEye] ✅ 已通过订阅管理器激活")
                    else:
                        _logger.warning("[CameraEye] ⚠️ 订阅管理器中 camera_eye 未就绪")
                else:
                    # [P502-v10i 修正] 订阅管理器未运行 → 不再并发 bootstrap：
                    # 双路初始化订阅管道（camera_eye 自适应 bootstrap 与主 SubscriptionManager
                    # initialize 并发）触发 native 首次加载并发 → 0xc06d007f 装配期崩溃窗口
                    #（实测 11:27:53 崩溃快照：感知循环/订阅/camera_eye YOLO 就绪并发）。
                    # 改为轮询等待主订阅初始化就绪，超时降级直接订阅（不初始化管道）。
                    _waited = 0.0
                    _wait_s = 15.0  # 待配置化（P363）；主订阅初始化装配期约 2-5s
                    while _waited < _wait_s:
                        try:
                            _mgr_t = get_subscription_manager()
                            if _mgr_t._running:
                                _logger.info("[CameraEye] 等待订阅管理器就绪完成 (%.1fs)，走正常订阅", _waited)
                                break
                        except Exception as e:
                            _logger.warning("start 执行失败: %s", e)
                        time.sleep(0.5)
                        _waited += 0.5
                    _mgr2 = get_subscription_manager()
                    if _mgr2._running:
                        _st2 = _mgr2.get_subscriber_status("camera_eye")
                        if _st2 and _st2.get("state") == "active":
                            _logger.info("[CameraEye] ✅ 已通过订阅管理器激活")
                        else:
                            _logger.warning(
                                "[CameraEye] ⚠️ 订阅管理器中 camera_eye 未就绪，降级直接订阅")
                            self._subscribe_directly()
                    else:
                        _logger.warning(
                            "[CameraEye] 订阅管理器等待超时 (%.0fs)，降级直接订阅（不 bootstrap 避免 native 并发）",
                            _wait_s)
                        self._subscribe_directly()
            except Exception as e:
                _logger.warning("[CameraEye] 配置管理器订阅失败: %s，使用直接订阅", e)
                self._subscribe_directly()
        else:
            # 直接订阅模式（仅在配置管理器不可用时使用）
            self._subscribe_directly()

        try:
            from common.L4_0_engines.hardware.unified.hardware.pool import UnifiedHardwarePool
            hw_pool = UnifiedHardwarePool.get_instance()
            self._virtual_mode = hw_pool.is_virtual
            self._stats["virtual_mode"] = self._virtual_mode
            if self._virtual_mode:
                # [规则Q 诚实] 虚拟模式 ≠ 使用噪声帧：无真实摄像头时拒绝生成噪声/合成帧
                # 冒充（见 _tick 禁假分支，累计 virtual_frames_rejected）；训练侧真实视觉源
                # 走 P761 桌面截图预编码槽（真实截屏，非合成）。
                _logger.info(
                    "[CameraEye] 硬件池虚拟模式：无真实摄像头，拒绝生成噪声/合成帧冒充；"
                    "训练真实视觉源走 P761 桌面截图预编码槽")
        except Exception as e:
            _logger.warning("start 执行失败: %s", e)

        def _perceive_interval_scale() -> float:
            """[P515] 感知降帧门控：任务存在时采集间隔放大（活动层降频，不杀）。"""
            try:
                from common.L4_0_engines.infra.activity_task_scheduler import (
                    get_activity_task_scheduler,
                )
                return get_activity_task_scheduler().interval_scale("perceive")
            except Exception as e:  # noqa: BLE001 — L8 降级：调度器不可用不阻断采集
                _logger.debug("_perceive_interval_scale 执行失败: %s", e)
                return 1.0

        def _loop():
            _logger.info("[CameraEye] 感知分析启动 (间隔 %.1fs)", self._interval_s)
            while self._running:
                try:
                    self._tick()
                except Exception as e:
                    _logger.debug("[CameraEye] tick: %s", e)
                # [P515] 感知采集降帧门控：任务存在时采集间隔放大（活动层降频，不杀）
                time.sleep(self._interval_s * _perceive_interval_scale())

        self._running = True
        self._thread = threading.Thread(target=_loop, daemon=True, name="camera-eye")
        self._thread.start()

        # [P761] 独立预取线程：固定节奏刷新桌面截图槽，不乘 P515 perceive 降帧 scale。
        # _loop 睡眠 = interval_s * interval_scale("perceive")，活动任务存在时被放大到
        # 分钟级（py-spy 实证），会使预取停摆、槽过期、P563 视觉训练间歇跳过；故单立线程
        # 固定节奏，预取唯一所有者（_tick 内不再调用 _p761_precook_training_frame）。
        try:
            _precook_interval = float(configuration_get(
                'perception', 'p563_vision_real_source', 'precook_interval_s',
                default=4.0))
        except Exception as e:  # noqa: BLE001 — 配置不可读走默认 4s
            _logger.warning("start 执行失败: %s", e)
            _precook_interval = 4.0

        def _precook_loop():
            while self._running:
                try:
                    self._p761_precook_training_frame()
                except Exception as e:  # noqa: BLE001 — 单轮失败不杀线程
                    _logger.debug("[P761] 预取线程异常: %s", str(e)[:80])
                time.sleep(_precook_interval)

        self._p761_thread = threading.Thread(
            target=_precook_loop, daemon=True, name="p761-precook")
        self._p761_thread.start()

    def _subscribe_directly(self):
        """
        直接订阅到 UnifiedSensorPool（仅在配置管理器不可用时使用）

        ⚠️ 这是向后兼容的降级模式，配置管理器运行时不应使用此方法
        """
        try:
            from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import UnifiedSensorPool
            pool = UnifiedSensorPool.get_instance()
            pool.subscribe("camera/rgb", self._pool_sub_id, self._on_pool_frame)
            _logger.info("[CameraEye] 已直接订阅 UnifiedSensorPool(camera/rgb) [降级模式]")
        except Exception as e:
            _logger.warning("[CameraEye] 直接订阅失败: %s", e)

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        try:
            from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import UnifiedSensorPool
            UnifiedSensorPool.get_instance().unsubscribe(
                "camera/rgb", self._pool_sub_id)
        except Exception as e:
            _logger.warning("stop 执行失败: %s", e)
        _logger.info("[CameraEye] 已停止 | 帧:%d 虚拟:%s", self._frame_count, self._virtual_mode)

    @staticmethod
    def _to_hwc(frame):
        """[2026-10-26 P879-15 适配] CHW(C,H,W)→HWC 归一化。

        真实 4K 帧 (3,2160,3840) 通道在前（CHW），下游 cv2/PIL 均按 (H,W,C) 消费。
        判定 CHW：首维∈{1,3,4} 且次维/末维≥4 且首维≠末维（排除 HWC 常规帧）。
        """
        if frame is not None and getattr(frame, "ndim", 0) == 3:
            try:
                c, h, w = frame.shape[0], frame.shape[1], frame.shape[2]
                if c in (1, 3, 4) and h >= 4 and w >= 4 and c != w:
                    return np.transpose(frame, (1, 2, 0))
            except Exception as e:  # noqa: BLE001
                _logger.warning("_to_hwc 执行失败: %s", e)
        return frame

    def _is_valid_image_shape(self, arr) -> bool:
        """[P879-15] 图像形状闸门：只接受 2D 灰度 (H,W) 或 3D 图像。

        合法 3D 两种布局：
          - HWC (H,W,{1,3,4})：常规帧（BGR/RGB/灰度）
          - CHW ({1,3,4},H,W)：真实 4K 帧 (3,2160,3840) 通道在前（[2026-10-26] 兼容，
            下游消费经 _to_hwc 归一化，闸门不再误判"畸形"）
        根因（P879-15 诊断实锤）：UnifiedSensorPool camera/rgb 曾收到 ndim=3 但
        非图像形状的帧（实测 shape=(1,1,640), dtype=uint8）——`_on_pool_frame`
        无形状校验原样入 `_frame_buffer`，get_frame_jpeg 高频编码（perception-worker
        无节流循环）喂给 PIL 抛 "Cannot handle this data type: (1, 1, 640), |u1"
        每秒十几条刷屏。本闸门拒绝畸形帧：不污染缓冲、不喂 PIL/cv2，诚实降级。
        """
        if arr is None:
            return False
        try:
            if not hasattr(arr, "ndim"):
                arr = np.asarray(arr)
        except Exception as e:  # noqa: BLE001 — 不可 ndarray 化 → 拒收
            _logger.warning("_is_valid_image_shape 执行失败: %s", e)
            return False
        if getattr(arr, "size", 0) == 0:
            return False
        if arr.ndim == 2:
            return arr.shape[0] >= 4 and arr.shape[1] >= 4
        if arr.ndim == 3:
            c, h, w = arr.shape[0], arr.shape[1], arr.shape[2]
            # CHW 通道在前（真实 4K 帧）
            if c in (1, 3, 4) and h >= 4 and w >= 4 and c != w:
                return True
            # HWC 常规
            h, w, c = arr.shape[0], arr.shape[1], arr.shape[2]
            return h >= 4 and w >= 4 and c in (1, 3, 4)
        return False

    def _log_bad_frame(self, caller: str, src, sensor_frame=None) -> None:
        """[P879-15] 畸形帧限频告警（≥1s 至多 1 条），诚实暴露异常源与三源形状。"""
        _now = time.time()
        if _now - getattr(self, "_last_bad_frame_log_ts", 0.0) < 1.0:
            return
        self._last_bad_frame_log_ts = _now
        _logger.warning(
            "[P879-15] %s 拒绝畸形帧: shape=%s dtype=%s source=%s "
            "(display=%s buffer=%s last=%s)",
            caller,
            getattr(src, "shape", None),
            getattr(src, "dtype", None),
            getattr(sensor_frame, "source", "?") if sensor_frame is not None else "?",
            getattr(self._display_frame, "shape", None),
            getattr(self._frame_buffer, "shape", None),
            getattr(self._last_frame, "shape", None))

    def _on_pool_frame(self, sensor_frame):
        try:
            frame = sensor_frame.data
            if frame is None:
                return
            # [R8-B 2026-10-27] 订阅回调到达计数（debug 限频 5s；运行证据看 P563 视觉观测行）
            _now_d = time.time()
            self._pool_cb_count = getattr(self, '_pool_cb_count', 0) + 1
            if _now_d - getattr(self, '_last_pool_cb_log', 0.0) >= 5.0:
                self._last_pool_cb_log = _now_d
                _logger.debug(
                    "[R8-B] _on_pool_frame 收到帧 #%d shape=%s dtype=%s source=%s",
                    self._pool_cb_count, getattr(frame, 'shape', None),
                    getattr(frame, 'dtype', None),
                    getattr(sensor_frame, 'source', '?'))
            # [2026-10-08 帧类型归一化] 订阅/预处理链路可能产出 torch.Tensor
            # （StandardizedFrame.data 为 torch.Tensor）——直接存入 _frame_buffer 会
            # 污染 _last_frame，下游 sensory._get_real_sensory 的 .size/.astype/cv2 全断
            # （learn-1: '>' not supported between builtin_function_or_method and int）。
            # 归一化为 np.ndarray 后再入缓冲。
            import torch
            if isinstance(frame, torch.Tensor):
                frame = frame.detach().cpu().numpy()
            if sensor_frame.preprocessing_done and frame.dtype == np.float32:
                frame = (frame * 255).astype(np.uint8)
            if hasattr(frame, "ndim") and frame.ndim >= 2 \
                    and frame.shape[-1] == 3 and frame.shape[:2] != (self._height, self._width):
                try:
                    frame = cv2.resize(frame, (self._width, self._height))
                except Exception as e:
                    _logger.warning("_on_pool_frame 执行失败: %s", e)
            # [2026-10-26 P879-15 适配] CHW(3,2160,3840)→HWC 归一化（真实 4K 帧）
            frame = self._to_hwc(frame)
            # [P879-15] 形状闸门：畸形帧不入缓冲（诚实记录 source，下次出现即定位推送者）
            if not self._is_valid_image_shape(frame):
                self._log_bad_frame("on_pool_frame", frame, sensor_frame)
                return
            with self._frame_lock:
                self._frame_buffer = frame
                # [R8-B2 2026-10-27] 同锁记录帧元数据：时间戳（新鲜度闸基准）+ 来源
                # （source=rtsp_* 真实网络摄像头帧 / physical 本地帧，L6 门控白名单依据）
                self._frame_ts = time.time()
                self._frame_source = str(getattr(sensor_frame, "source", "") or "")
                # [R8-B 2026-10-27] buffer 写入确认（debug 限频 5s）
                if _now_d - getattr(self, '_last_buf_log', 0.0) >= 5.0:
                    self._last_buf_log = _now_d
                    _logger.debug("[R8-B] buffer 已写 shape=%s dtype=%s",
                                  getattr(frame, 'shape', None), getattr(frame, 'dtype', None))
        except Exception as e:
            _logger.debug("[CameraEye] on_pool_frame: %s", e)

    def get_frame_data(self) -> Dict[str, Any]:
        with self._frame_lock:
            raw = self._frame_buffer

        src = self._display_frame
        if src is None:
            src = raw
        if src is None:
            src = self._last_frame

        b64 = ""
        if src is not None and src.size > 0:
            src = self._to_hwc(src)  # [2026-10-26] CHW→HWC 保险归一化（display 帧可能 CHW）
            if not self._is_valid_image_shape(src):
                # [P879-15] 形状闸门：畸形帧不喂 PIL（诚实降级，不编码不炸屏）
                self._log_bad_frame("get_frame_data", src)
            else:
                try:
                    from PIL import Image
                    h, w = src.shape[:2]
                    rgb = cv2.cvtColor(src, cv2.COLOR_BGR2RGB) if _HAS_CV2 and src.shape[-1] == 3 else src
                    pil = Image.fromarray(rgb)
                    pil = pil.resize((self._width, self._height), Image.LANCZOS)
                    buf = io.BytesIO()
                    pil.save(buf, format="JPEG", quality=60)
                    b64 = base64.b64encode(buf.getvalue()).decode()
                except Exception as e:
                    _logger.debug("[CameraEye] encode error: %s", e)
        return {
            "base64": b64,
            "understanding": dict(self._understanding),
            "stats": dict(self._stats),
        }

    def get_frame_jpeg(self, quality: int = 70) -> Optional[bytes]:
        with self._frame_lock:
            raw = self._frame_buffer

        src = self._display_frame
        if src is None:
            src = raw
        if src is None:
            src = self._last_frame

        if src is None or src.size == 0:
            return None

        src = self._to_hwc(src)  # [2026-10-26] CHW→HWC 保险归一化
        if not self._is_valid_image_shape(src):
            # [P879-15] 形状闸门：畸形帧不喂 PIL（诚实降级，根治高频编码炸屏）
            self._log_bad_frame("get_frame_jpeg", src)
            return None

        try:
            from PIL import Image
            rgb = cv2.cvtColor(src, cv2.COLOR_BGR2RGB) if _HAS_CV2 and src.shape[-1] == 3 else src
            pil = Image.fromarray(rgb)
            pil = pil.resize((self._width, self._height), Image.LANCZOS)
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=quality)
            return buf.getvalue()
        except Exception as e:
            _logger.debug("[CameraEye] jpeg encode error: %s", e)
            return None

    def get_status(self) -> Dict[str, Any]:
        """获取摄像头状态，包含感知注入状态"""
        # 获取意识状态（如果有）
        consciousness_state = self._stats.get("consciousness_state", {})

        return {
            "available": self._stats["available"],
            "frames_captured": self._frame_count,
            "running": self._running,
            "virtual_mode": self._stats.get("virtual_mode", True),
            # 感知注入状态（新增）
            "injection": {
                "last_time": self._stats.get("last_inject_time", 0),
                "success": self._stats.get("last_inject_success", False),
                "error": self._stats.get("last_inject_error"),
                "features_injected": self._stats.get("features_injected", 0),
                "detections_injected": self._stats.get("detections_injected", 0),
            },
            # 意识状态
            "consciousness": {
                "energy": consciousness_state.get("energy", 0.0),
                "entropy": consciousness_state.get("entropy", 0.0),
                "coherence": consciousness_state.get("coherence", 0.0),
                "hilbert_sf": consciousness_state.get("hilbert_sf", 0.0),
                "stability": consciousness_state.get("stability", 0.0),
            },
            # 检测统计
            "detections": {
                "total": self._stats.get("detections_total", 0),
                "count": self._understanding.get("detection_count", 0),
                "labels": self._understanding.get("detection_labels", []),
                "avg_conf": self._understanding.get("detection_avg_conf", 0),
            },
            "stats": dict(self._stats),
            "understanding": dict(self._understanding),
        }

    def _init_detector(self):
        if not _HAS_CV2:
            return
        try:
            import os
            yolo_dir = str(resolve('data_models_dir', 'data/models') / 'yolo' / 'weights')
            model_name = configuration_get('models', 'default_vision_model', default='yolov8n')
            if not model_name.endswith('.pt'):
                model_name = model_name + '.pt'
            candidates = [
                os.path.join(yolo_dir, model_name),
            ]
            model_path = ""
            for p in candidates:
                if os.path.exists(p):
                    model_path = p
                    break

            from common.L4_0_engines.vision.yolo.vision.chain import YOLODetectorBackend
            self._detector = YOLODetectorBackend(
                model_path=model_path, confidence_thresh=0.25, nms_thresh=0.45)
            self._detector.load_model()
            self._detector_ready = True
            self._understanding["detector_ready"] = True
            _logger.info("[CameraEye] YOLO检测器就绪 (%s)", "ultralytics" if model_path else "CV降级")
        except Exception as e:
            _logger.info("[CameraEye] 检测器跳过: %s", e)
            self._detector_ready = False

    def _tick(self):
        with self._frame_lock:
            frame = self._frame_buffer

        if frame is None:
            # [禁假] 数据真实性闸门（P865 禁假原则扩展到视觉侧）：
            # 无真实摄像头帧 → 不生成噪声帧、不注入意识矩阵（拒绝"虚拟帧冒充真实感知"）
            self._stats["virtual_frames_rejected"] = self._stats.get("virtual_frames_rejected", 0) + 1
            _logger.warning(
                "[禁假] 无真实摄像头帧——拒绝生成噪声帧冒充（累计拒绝=%d）",
                self._stats["virtual_frames_rejected"],
            )
            # [禁假] worker 视觉桥：感知 mode=worker 时从 XPU worker 拉真实检测结果
            # （小 JSON，P612 红线帧不跨进程）——真实检测语义注入意识，不伪造帧。
            self._bridge_worker_detections()
            # [P761] 预取已移交独立 p761-precook 线程（固定节奏，不乘 P515 scale），
            # _tick 不再调用，避免双抓。
        return

        self._last_frame = frame
        self._frame_count += 1
        self._stats["frames_captured"] += 1
        self._stats["available"] = True

        frame = self._blend_virtual_screen(frame)

        try:
            t0 = time.time()
            detections = self._run_detection(frame)
            self._extract_understanding(frame, detections)
            self._draw_detection_overlay(frame, detections)
            # 注入视觉特征 + 检测结果（每帧都注入，不依赖detections）
            self._inject_visual_to_consciousness(detections)
            self._stats["last_capture_ms"] = int((time.time() - t0) * 1000)
        except Exception as e:
            self._stats["capture_errors"] += 1
            _logger.debug("[CameraEye] 抓帧失败: %s", e)

        # [P761] 预取已移交独立 p761-precook 线程，_tick 不再调用（单所有者，避免双抓）。

    def _bridge_worker_detections(self):
        """[禁假] worker 视觉桥：感知 mode=worker 时，从 XPU worker 拉真实检测结果
        （小 JSON——P612 红线：帧永不跨进程）→ 真实检测语义注入意识。

        真实判定：worker source 为 dshow*/static*（真实摄像头/真实图片文件）才采信；
        virtual/none/degraded → 不注入（无真实视觉源不产假感知）。
        """
        # 节流：≥1s 拉一次（_tick 本身 2s 间隔，防御性再限）
        _now = time.time()
        if getattr(self, "_last_worker_pull_ts", 0) and (_now - self._last_worker_pull_ts) < 1.0:
            return
        self._last_worker_pull_ts = _now
        # 感知 mode=worker 才走桥（与 dashboard P612 同款配置判定）
        try:
            from common.L3_0_base.config.config_router import load_yaml_config as _lyc
            _mode = (((_lyc("component_registry") or {}).get("layering") or {})
                     .get("perception") or {}).get("mode", "off")
        except Exception as e:  # noqa: BLE001 — 配置不可读 → 不桥接
            _logger.debug("_bridge_worker_detections 执行失败: %s", e)
            return
        if _mode != "worker":
            return
        try:
            from common.L4_0_engines.hardware.unified.hardware.xpu_worker_client import (
                get_xpu_worker_client)
            r = get_xpu_worker_client().get_latest_detections()
        except Exception as e:  # noqa: BLE001 — worker 不可达不阻断感知
            self._stats["worker_bridge_errors"] = self._stats.get("worker_bridge_errors", 0) + 1
            _logger.debug("[CameraEye] worker 视觉桥拉取失败: %s", str(e)[:80])
            return
        src = str(r.get("source", "none"))
        if not (src.startswith("dshow") or src.startswith("static")):
            return  # 非真实视觉源（virtual/none/degraded）——不采信
        self._stats["worker_visual_source"] = src
        self._stats["worker_visual_frames"] = int(r.get("frames", 0))
        self._stats["worker_visual_updated"] = r.get("updated_at", "")
        dets = r.get("detections") or []
        if not dets:
            # 真实视频流存在但无检出——如实（不注入空检测）
            self._stats["worker_visual_empty_frames"] = (
                self._stats.get("worker_visual_empty_frames", 0) + 1)
            return
        # 有真实检测 → 注入检测语义到需求引擎/意识（禁假：真实检测非合成）
        try:
            from common.L5_0_core.demand_engine import DEMAND_ENGINE
        except Exception as e:  # noqa: BLE001
            _logger.debug("[CameraEye] 需求引擎导入失败: %s", str(e)[:80])
            return
        try:
            semantic = np.zeros(256, dtype=np.float32)
            seen_labels = set()
            for d in dets:
                label = str(d.get("label", "") or "")
                if not label or label in seen_labels:
                    continue
                seen_labels.add(label)
                label_hash = abs(hash(label)) % 256
                conf = float(d.get("conf", 0.0))
                pos = label_hash
                semantic[pos] += min(1.0, conf * 2.0)
                semantic[(pos + 1) % 256] += min(0.5, conf)
            if np.abs(semantic).sum() > 0:
                DEMAND_ENGINE.update(semantic.astype(np.float32))
                self._stats["worker_detections_injected"] = (
                    self._stats.get("worker_detections_injected", 0) + 1)
                _logger.info(
                    "[CameraEye] ✅ worker 真实检测注入意识 | source=%s 检出=%s",
                    src, list(seen_labels))
        except Exception as e:  # noqa: BLE001 — 注入失败不阻断
            _logger.debug("[CameraEye] worker 检测注入失败: %s", str(e)[:80])

    def _blend_virtual_screen(self, frame: np.ndarray) -> np.ndarray:
        try:
            from common.L4_1_models.transformer.reflection.closed.loop import _get_virtual_screen
            vs = _get_virtual_screen()
            if vs is None:
                return frame
            canvas = vs.snapshot()
            if canvas is None or canvas.size == 0:
                return frame
            import cv2
            h, w = frame.shape[:2]
            canvas_r = cv2.resize(canvas, (w, h))
            return cv2.addWeighted(frame, 0.85, canvas_r, 0.15, 0)
        except Exception as e:
            _logger.warning("_blend_virtual_screen 执行失败: %s", e)
            return frame

    def _generate_noise_frame(self):
        # 缓变噪声: 保留上一帧的大部分, 只加微小扰动, 避免闪烁
        if self._last_frame is not None and self._last_frame.size > 0:
            noiz = np.random.randint(-8, 9, self._last_frame.shape, dtype=np.int16)
            frame = (self._last_frame.astype(np.int16) + noiz).clip(0, 255).astype(np.uint8)
            # 水平条纹缓慢漂移
            if self._frame_count % 5 == 0:
                drift_y = (self._frame_count // 5) % self._height
                streak = np.random.randint(-15, 16, 3).clip(0, 255)
                if drift_y < self._height:
                    frame[drift_y, :, :] = (frame[drift_y, :, :].astype(np.int16) + streak).clip(0, 255).astype(np.uint8)
        else:
            frame = np.full((self._height, self._width, 3), 64, dtype=np.uint8)
        self._last_frame = frame
        self._display_frame = frame
        self._frame_count += 1
        self._stats["frames_captured"] += 1
        self._stats["available"] = True

    def _run_detection(self, frame: np.ndarray) -> list:
        if not self._detector_ready or self._detector is None:
            return []
        try:
            results = self._detector.detect(frame)
            self._stats["detections_total"] += len(results)
            return results
        except Exception as e:
            _logger.debug("[CameraEye] 检测失败: %s", e)
            return []

    def _draw_detection_overlay(self, frame: np.ndarray, detections: list):
        if not _HAS_CV2 or not detections:
            self._display_frame = frame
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
                _logger.debug("_draw_detection_overlay 执行失败: %s", e)
        self._display_frame = overlay

    def _extract_understanding(self, frame: np.ndarray, detections: list = None):
        h, w = frame.shape[:2]
        if _HAS_CV2:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.mean(axis=2).astype(np.uint8)

        mean_bgr = frame.mean(axis=(0, 1)).astype(int)
        r, g, b = int(mean_bgr[2]), int(mean_bgr[1]), int(mean_bgr[0])
        self._understanding["dominant_rgb"] = [r, g, b]
        self._understanding["dominant_color"] = f"#{r:02x}{g:02x}{b:02x}"
        self._understanding["brightness"] = round(float(gray.mean()), 1)

        if _HAS_CV2:
            edges = cv2.Canny(gray, 60, 150)
            self._understanding["edge_density"] = round(float(edges.mean() / 255.0), 4)

        if self._last_frame is not None and self._frame_count > 1 and self._last_frame.shape == frame.shape:
            if _HAS_CV2:
                prev_gray = cv2.cvtColor(self._last_frame, cv2.COLOR_BGR2GRAY) if self._last_frame.shape[-1] == 3 else self._last_frame
                diff = cv2.absdiff(gray, prev_gray)
            else:
                diff = np.abs(gray.astype(float) - self._last_frame.mean(axis=2).astype(float))
            mv = float(diff.mean())
            self._understanding["motion_value"] = round(mv, 2)
            if mv < 2:
                self._understanding["motion_level"] = "静止"
            elif mv < 8:
                self._understanding["motion_level"] = "低"
            elif mv < 25:
                self._understanding["motion_level"] = "中"
            else:
                self._understanding["motion_level"] = "高"

        ed = self._understanding.get("edge_density", 0)
        if ed < 0.02:
            self._understanding["complexity"] = "简单平面"
        elif ed < 0.06:
            self._understanding["complexity"] = "中等纹理"
        elif ed < 0.15:
            self._understanding["complexity"] = "复杂场景"
        else:
            self._understanding["complexity"] = "极细纹理"

        hsh = abs(hash(str(mean_bgr) + str(ed))) % (2**32)
        self._understanding["frame_hash"] = f"{hsh:08x}"[:8]

        hint = []
        b = self._understanding["brightness"]
        if b < 30:
            hint.append("暗环境")
        elif b > 200:
            hint.append("强光")
        if self._understanding.get("motion_level", "none") in ("中", "高"):
            hint.append("有运动物体")
        if self._understanding.get("edge_density", 0) > 0.08:
            hint.append("复杂轮廓")
        color = self._understanding.get("dominant_color", "#000")
        if color.startswith("#") and len(color) == 7:
            rr, gg, bb = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
            if gg > rr and gg > bb:
                hint.append("偏绿")
            elif bb > rr and bb > gg:
                hint.append("偏蓝")
            elif rr > gg and rr > bb:
                hint.append("偏暖")
        self._understanding["objects_hint"] = hint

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
            self._understanding["detections"] = detected_objects
            self._understanding["detection_count"] = len(detected_objects)
            self._understanding["detection_labels"] = labels
            self._understanding["detection_avg_conf"] = avg_conf
            for label in labels:
                if label not in hint:
                    hint.append(label)
            self._understanding["objects_hint"] = hint
        else:
            self._understanding["detections"] = []
            self._understanding["detection_count"] = 0
            self._understanding["detection_labels"] = []
            self._understanding["detection_avg_conf"] = 0

    def _get_orchestrator(self):
        """
        获取系统编排器 - 优先从注册表获取，其次从绑定的system对象查找
        """
        orch = get_orchestrator()
        if orch is not None:
            return orch

        if self._system is not None:
            orch = getattr(self._system, "_orchestrator", None)
            if orch is not None:
                return orch
            orch = getattr(self._system, "learn_orchestrator", None)
            if orch is not None:
                return orch

        sys = get_system()
        if sys is not None:
            orch = getattr(sys, "_orchestrator", None)
            if orch is not None:
                return orch
            orch = getattr(sys, "learn_orchestrator", None)
            if orch is not None:
                return orch

        return None

    def _inject_visual_to_consciousness(self, detections: list = None):
        """
        将视觉特征注入到意识矩阵 - 每帧都执行（无论是否检测到物体）

        设计目标:
        - 视觉特征始终注入（主模型第一视角感知）
        - 如果有物体检测结果，额外触发需求引擎和学习周期
        - 详细的日志追踪和状态反馈，让用户可以在 HUD 中看到注入状态
        """
        detections = detections or []

        # [禁假] 数据真实性闸门：无真实帧 → 拒绝注入（零特征/虚拟帧注入意识矩阵 = 假感知污染）
        if self._last_frame is None:
            self._stats["consciousness_inject_rejected"] = self._stats.get("consciousness_inject_rejected", 0) + 1
            _logger.warning(
                "[禁假] 无真实摄像头帧——拒绝注入意识矩阵（累计拒绝=%d）",
                self._stats["consciousness_inject_rejected"],
            )
            return

        inject_success = False
        error_msg = ""
        consciousness_state = {}

        # ─── 0. 提取视觉特征（主模型第一视角感知）——[禁假] 闸门已保证 _last_frame 非 None
        feature = self._frame_to_feature(self._last_frame)
        if feature is None:
            _logger.error("[禁假] 视觉特征提取失败——拒绝 zeros 冒充注入意识矩阵")
            return

        # ─── 第一阶段：如果有检测结果，更新需求引擎 ───
        if detections:
            try:
                from common.L5_0_core.demand_engine import DEMAND_ENGINE
            except Exception as e:
                error_msg = f"无法导入 DEMAND_ENGINE: {e}"
                _logger.debug("[CameraEye] 需求引擎导入失败: %s", e)
            else:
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
                        self._stats["detections_injected"] = self._stats.get("detections_injected", 0) + 1
                        _logger.info("[CameraEye] ✅ 需求引擎注入成功 | 检测到: %s", list(seen_labels))
                except Exception as e:
                    error_msg = f"需求引擎注入失败: {e}"
                    _logger.warning("[CameraEye] ⚠️ %s", error_msg)

        # ─── 第二阶段：更新意识矩阵（始终执行，使用多路径编排器查找）───
        try:
            orch = self._get_orchestrator()

            if orch is None:
                error_msg += " | 无法找到系统编排器（所有路径均失败）"
                # [P494] 无编排器时跳过意识矩阵更新属正常降级（感知采集不受影响），
                # 原每帧打 warning 高频噪音 → 降为 debug；感知→意识编排器装配缺口见专项。
                _logger.debug("[CameraEye] ⚠️ 系统编排器未就绪（learn_orchestrator=None或_system._orchestrator=None）")
            elif not hasattr(orch, '_consciousness') or orch._consciousness is None:
                error_msg += " | orchestrator._consciousness 未初始化"
                _logger.warning("[CameraEye] ⚠️ 编排器没有意识矩阵")
            else:
                attn = orch._extract_attention_from_model() if hasattr(orch, '_extract_attention_from_model') else None
                stability = orch._get_verification_stability() if hasattr(orch, '_get_verification_stability') else 0.5

                # 获取 Hilbert 桥接器稳定性因子
                hilbert_sf = stability
                if hasattr(orch, '_hilbert_bridge') and orch._hilbert_bridge is not None:
                    try:
                        hib_result = orch._hilbert_bridge.feed(feature, concept_label="camera_frame")
                        hilbert_sf = hib_result.stability_factor
                        _logger.debug("[CameraEye] Hilbert 稳定性因子: %.3f", hilbert_sf)
                    except Exception as e:
                        _logger.debug("[CameraEye] Hilbert 桥接失败: %s", e)

                # 更新意识矩阵 - 主模型第一视角感知
                # [P494] 编排器 _consciousness 现指向 HilbertConsciousnessSpace（forward 接口，无 update）。
                # update 优先（兼容旧意识组件），forward 兜底（Hilbert 空间投影+门控融合+幺正演化注入）。
                if hasattr(orch._consciousness, 'update'):
                    # [2026-10-04 修复] update 分支此前未做设备对齐（与下方 forward 分支一致）：
                    # feature 为 numpy(cpu)，consciousness 权重可能在 xpu → 每帧注入
                    # "Expected all tensors to be on the same device" 崩溃（高频 146x 次/日志）。
                    # 先把 feature 转 tensor 并移到 consciousness 参数所在设备再注入。
                    import torch as _torch
                    _fu = feature if isinstance(feature, _torch.Tensor) else _torch.as_tensor(
                        feature, dtype=_torch.float32)
                    try:
                        _fu = _fu.to(next(orch._consciousness.parameters()).device)
                    except Exception as e:
                        _logger.warning("_inject_visual_to_consciousness 执行失败: %s", e)
                    orch._consciousness.update(
                        _fu,
                        attention=attn,
                        residual=True,
                        residual_weight=hilbert_sf * 0.25
                    )
                elif hasattr(orch._consciousness, 'forward'):
                    import torch as _torch
                    _fv = feature if isinstance(feature, _torch.Tensor) else _torch.as_tensor(
                        feature, dtype=_torch.float32)
                    # 设备对齐：consciousness 权重可能在 xpu，feature 默认 cpu →
                    # mat1 cpu vs xpu 崩溃；把 _fv 移到 consciousness 权重所在设备。
                    try:
                        _dev = next(orch._consciousness.parameters()).device
                        _fv = _fv.to(_dev)
                    except Exception as e:
                        # P543-包4b: 原裸吞 pass —— 设备探测失败，特征留在 CPU，
                        # 若 consciousness 在 xpu 则 forward 会 device mismatch 崩溃。
                        _logger.warning(
                            "[P543] consciousness 设备探测失败 degraded=feature_stays_cpu impact=forward_may_device_mismatch err=%s",
                            str(e)[:160])
                    orch._consciousness.forward(input_vec=_fv)
                self._apply_consciousness_feedback(orch)

                # 获取意识状态用于 HUD 显示
                try:
                    # [P770-委托层修正] SystemOrchestrator 无 get_consciousness_state() 方法，
                    #   hasattr=False → cs={} → 默认值。fallback：直调 orch._consciousness.get_consciousness_state()。
                    if hasattr(orch, 'get_consciousness_state'):
                        cs = orch.get_consciousness_state()
                    elif hasattr(orch, '_consciousness') and orch._consciousness is not None:
                        cs = orch._consciousness.get_consciousness_state() if hasattr(orch._consciousness, 'get_consciousness_state') else {}
                    else:
                        cs = {}
                    consciousness_state = {
                        "energy": cs.get('energy', 0.0),
                        "entropy": cs.get('entropy', 0.0),
                        "coherence": cs.get('coherence', 0.5),
                        "hilbert_sf": hilbert_sf,
                        "stability": stability,
                    }
                    # [项B] 区分"意识态真实值"与"默认值"：cs 为空 dict 时 energy=0/entropy=0/
                    #   coherence=0.5 是 .get() 默认值，不代表意识矩阵实际状态。日志需标注。
                    _cs_is_default = (not cs) or (
                        consciousness_state.get('energy', 0.0) == 0.0
                        and consciousness_state.get('entropy', 0.0) == 0.0
                        and abs(consciousness_state.get('coherence', 0.5) - 0.5) < 1e-9
                    )
                except Exception as e:
                    _logger.warning("_inject_visual_to_consciousness 执行失败: %s", e)

                inject_success = True
                self._stats["features_injected"] = self._stats.get("features_injected", 0) + 1
                if detections:
                    _logger.info(
                        "[CameraEye] ✅ 意识矩阵注入成功 | 检测:%d 标签:%s 能量:%.3f 熵:%.3f 一致性:%.3f%s",
                        len(detections),
                        [d.label for d in detections[:3]],
                        consciousness_state.get('energy', 0),
                        consciousness_state.get('entropy', 0),
                        consciousness_state.get('coherence', 0),
                        " (意识态默认值)" if _cs_is_default else ""
                    )
                else:
                    # [项B] 意识态默认值标注：区分"帧注入成功"与"意识矩阵有真实状态"
                    _tag = " (意识态默认值)" if _cs_is_default else ""
                    _level = _logger.warning if _cs_is_default else _logger.info
                    _level(
                        "[CameraEye] ✅ 视觉帧注入 | 能量:%.3f 熵:%.3f 一致性:%.3f%s",
                        consciousness_state.get('energy', 0),
                        consciousness_state.get('entropy', 0),
                        consciousness_state.get('coherence', 0),
                        _tag
                    )

                # 触发高置信度检测的学习周期（仅在有检测结果时）
                # [2026-10-08 修复] confidence 可能是方法/非数值（DShow 检测器类型漂移）→
                # float 强转 + 异常兜底，避免 `'>' not supported ... builtin_function_or_method and int`
                # 每帧刷屏拖慢训练主流程。
                if detections and hasattr(orch, 'is_ready') and orch.is_ready():
                    high_conf_dets = []
                    for _d in detections:
                        try:
                            _conf = float(getattr(_d, "confidence", 0) or 0)
                        except (TypeError, ValueError) as e:
                            _logger.warning("_inject_visual_to_consciousness 执行失败: %s", e)
                            _conf = 0.0
                        if _conf > 0.6 and getattr(_d, "label", "") not in ("person", "background", "object"):
                            high_conf_dets.append(_d)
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
            _logger.debug("[CameraEye] 意识注入异常(降噪): %s", e)

        # ─── 第三阶段：更新注入状态统计 ───
        self._stats["last_inject_time"] = time.time()
        self._stats["last_inject_success"] = inject_success
        self._stats["last_inject_error"] = error_msg if error_msg else None
        self._stats["consciousness_state"] = consciousness_state

        # 通知订阅管理器（如果可用）
        try:
            from common.L4_0_engines.cognitive.perception.subscription import get_subscription_manager
            mgr = get_subscription_manager()
            mgr.record_injection("camera_eye", inject_success)
            mgr.record_message("camera_eye", message=feature)
            # [P493] 写入闸门：订阅管道感知 → Hilbert 全局意识态（感知真实写入 state_vec）
            try:
                from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
                from common.L5_2_services.perception.subscription.bridge import inject_to_hilbert
                _reg = ConsciousnessRegistry.get_instance()
                if _reg is not None and getattr(_reg, "global_space", None) is not None:
                    _injected = inject_to_hilbert(_reg.global_space, mgr=mgr)
                    self._stats["hilbert_sensory_injections"] = self._stats.get("hilbert_sensory_injections", 0) + (1 if _injected else 0)
            except Exception as e:
                _logger.warning("_inject_visual_to_consciousness 执行失败: %s", e)
        except Exception as e:
            _logger.warning("_inject_visual_to_consciousness 执行失败: %s", e)

    def _frame_to_feature(self, frame: np.ndarray) -> np.ndarray:
        """视觉特征编码: VisionEncoder优先 → numpy降采样回退"""
        encoded = self._try_vision_encoder(frame)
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

    def _try_vision_encoder(self, frame: np.ndarray):
        try:
            from common.L4_1_models.sensory.vision_encoder import VisionEncoder
            if not hasattr(self, '_vision_enc_cache'):
                # [2026-10-08 修正] VisionEncoder 无 _warm_model（幽灵方法）——旧调用
                # AttributeError 被吞 → CNN 语义特征从未生效，静默 fallback 像素。
                # extract_features 直接可用。
                self._vision_enc_cache = VisionEncoder()
            ve = self._vision_enc_cache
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
            # P543-包4b: 原裸吞 pass —— 视觉编码器特征提取失败，返回 None，
            # 调用方若不判 None 会崩。warning 记录。
            _logger.warning(
                "[P543] 视觉编码器特征提取失败 degraded=vision_feature_none impact=downstream_may_crash err=%s",
                str(e)[:160])
        return None

    def _p761_precook_training_frame(self):
        """[P761] 后台预取训练用桌面帧+视觉编码（预编码槽）。

        在 CameraEye._tick() 末尾调用（2s间隔后台线程），把训练步原来同步做的
        capture_screen + PIL resize 64x64 + UnifiedMultimodalEncoder.encode_vision
        全部挪到后台预取，训练步只读槽，省帧步 40-160ms。

        产出与训练步 P726/P731 路径完全一致（同编码器同参数同形状）：
          - images: (1,3,64,64) float32 归一化帧
          - feat:   (1,128) torch tensor（encode_vision 输出；编码失败为 None，
                    消费端走同步编码路径，不补零冒充）
        失败安全：取帧异常→跳过本轮；编码异常→只丢 feat，真实帧仍落槽；不崩后台线程。
        """
        if not self._p761_enabled:
            return
        # [方案A 2026-11-16] 总开关门控：enabled=false 时后台线程不截屏，
        # 从源头消除桌面捕获原生调用（线程仍存活但空转，恢复 true 即继续）。
        try:
            from common.L1_0_definitions.constants.path_constants import (
                config_get as _cfg_a)
            if not bool((_cfg_a(
                    'perception', 'p563_vision_real_source', default={}) or {}
                    ).get('enabled', True)):
                return
        except Exception as e:
            _logger.warning("_p761_precook_training_frame 执行失败: %s", e)
        try:
            import numpy as _np
            import torch as _torch

            # 1) 获取桌面帧（与训练步 P726 同 capture_screen 源）
            _batch_img = None
            _img_source = "main"
            try:
                from common.L4_0_engines.vision.visual.virtual_screen.offscreen_workspace import (
                    get_offscreen_hub)
                _hub = get_offscreen_hub()
                if _hub.has_active():
                    _batch_img = _hub.capture_active_batch(out_size=64)
                    _img_source = "offscreen"
            except Exception as e:
                _logger.warning("_p761_precook_training_frame 执行失败: %s", e)
            if _batch_img is None:
                from common.L2_0_tools.vision.io import capture_screen
                from PIL import Image as _PILImage
                _frame = capture_screen()
                if _frame is None:
                    return
                _pil = _PILImage.fromarray(_frame).convert("RGB").resize((64, 64))
                _arr = _np.asarray(_pil, dtype=_np.float32) / 255.0
                _batch_img = _np.transpose(_arr, (2, 0, 1))[None]  # (1,3,64,64)

            # 2) 先落真实帧槽（images/ts/source）——取帧与编码解耦：
            #    encode_vision 维度/骨干异常（禁假显式报错）不得连累真实帧落槽；
            #    feat 编码成功才填，失败置 None（消费端 None 安全：走同步编码路径，
            #    绝不补零/截断冒充特征）。
            with self._p761_precook_lock:
                self._p761_precook = {
                    "images": _batch_img,
                    "feat": None,
                    "ts": time.time(),
                    "source": _img_source,
                }

            # 3) 视觉编码（与训练步 P731 同 UnifiedMultimodalEncoder(latent_dim=128)），
            #    独立 try：失败只丢 feat，不回滚已落槽的真实帧。
            try:
                if self._p761_encoder is None:
                    from common.L4_1_models.integrations.unified_multimodal_encoder import (
                        get_unified_encoder)
                    self._p761_encoder = get_unified_encoder(latent_dim=128)
                _enc = self._p761_encoder
                _img_u8 = _np.clip(
                    _np.transpose(_batch_img[0], (1, 2, 0)) * 255.0, 0, 255
                ).astype(_np.uint8)
                _feat_np = _enc.encode_vision(_img_u8)  # (128,)
                _feat_t = _torch.from_numpy(_feat_np).float().unsqueeze(0)  # (1,128)
                with self._p761_precook_lock:
                    if self._p761_precook is not None:
                        self._p761_precook["feat"] = _feat_t
            except Exception as _ee:
                _logger.debug("[P761] feat 编码跳过（真实帧已落槽）: %s", str(_ee)[:80])
        except Exception as e:
            _logger.debug("[P761] 预编码槽更新失败: %s", str(e)[:80])

    def get_p761_precook(self, max_age_s: float = 5.0):
        """[P761] 训练步读取预编码槽。

        Args:
            max_age_s: 槽最大新鲜度（秒）。超时→返回 None（训练步降级回原路径）。

        Returns:
            dict(images, feat, ts, source) 或 None（未就绪/过期/异常）。
        """
        try:
            with self._p761_precook_lock:
                _slot = self._p761_precook
            if _slot is None:
                return None
            if time.time() - _slot["ts"] > max_age_s:
                return None
            return _slot
        except Exception as e:
            _logger.warning("get_p761_precook 执行失败: %s", e)
            return None

    def _apply_consciousness_feedback(self, orch) -> None:
        try:
            # [P770-委托层修正] 与 L714-717 同构 fallback：SystemOrchestrator 无 get_consciousness_state()，
            #   直调 orch._consciousness.get_consciousness_state() 拿真实值。
            if hasattr(orch, 'get_consciousness_state'):
                cs = orch.get_consciousness_state()
            elif hasattr(orch, '_consciousness') and orch._consciousness is not None:
                cs = orch._consciousness.get_consciousness_state() if hasattr(orch._consciousness, 'get_consciousness_state') else {}
            else:
                cs = {}
            coherence = float(cs.get('coherence', 0.5))
            entropy = float(cs.get('entropy', 0.5))
            if coherence > 0.85:
                self._interval_s = max(0.5, self._interval_s - 0.1)
                self._confidence_threshold = max(0.25, self._confidence_threshold - 0.01)
            elif coherence < 0.30:
                self._interval_s = min(3.0, self._interval_s + 0.15)
                self._confidence_threshold = min(0.85, self._confidence_threshold + 0.03)
            if entropy > 1.2:
                self._confidence_threshold = min(0.85, self._confidence_threshold + 0.02)
            elif entropy < 0.6:
                self._confidence_threshold = max(0.25, self._confidence_threshold - 0.02)
        except Exception as e:
            _logger.warning("_apply_consciousness_feedback 执行失败: %s", e)


CAMERA_EYE = CameraEye()
