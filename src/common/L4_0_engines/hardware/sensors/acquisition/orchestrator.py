# -*- coding: utf-8 -*-
"""
SensorAcquisitionOrchestrator — 物理传感器采集编排器

职责:
  1. 启动 MultimodalSensorHub（摄像头 + 麦克风 + 鼠标/触摸板）
  2. 后台线程持续采集并推入 UnifiedSensorPool
  3. 统一管理各传感器的采集帧率和资源占用
  4. 支持优雅启停 + 状态查询

架构定位:
  L4 引擎层 — 硬件传感器采集编排
  向上对接 UnifiedSensorPool
  向下对接 MultimodalSensorHub

用法:

    from common.L4_0_engines.hardware.sensors.acquisition.orchestrator import SensorAcquisitionOrchestrator

    orch = SensorAcquisitionOrchestrator(camera_fps=10, audio_chunk=0.1)
    orch.start()
    # ... 训练循环从 UnifiedSensorPool 取数据 ...
    orch.stop()
"""
from __future__ import annotations

import time
import threading
import logging
from typing import Dict, Optional, Any

import numpy as np

_logger = logging.getLogger("SensorAcquisition")
_l = logging.getLogger(__name__)


class SensorAcquisitionOrchestrator:
    """(P37 审计：项目共61个Orchestrator类。SensorAcquisitionOrchestrator是物理传感器采集编排器，MultimodalSensorHub数据持续推入UnifiedSensorPool，管理摄像头+音频采集。)

    物理传感器采集编排器

    把 MultimodalSensorHub 的数据持续推入 UnifiedSensorPool。
    每个传感器独立帧率控制，硬件不可用时自动降级。
    """

    def __init__(
        self,
        camera_id: int = 0,
        camera_fps: float = 10.0,
        audio_chunk_duration: float = 0.1,
        touch_poll_hz: float = 20.0,
        enable_camera: bool = True,
        enable_microphone: bool = True,
        enable_touchpad: bool = True,
        buffer_size: int = 200,
    ):
        self._camera_id = camera_id
        self._camera_fps = camera_fps
        self._audio_chunk_dur = audio_chunk_duration
        self._touch_hz = touch_poll_hz
        self._enable_camera = enable_camera
        self._enable_microphone = enable_microphone
        self._enable_touchpad = enable_touchpad
        self._buffer_size = buffer_size

        self._sensor_hub = None
        self._pool = None
        self._threads: Dict[str, threading.Thread] = {}
        self._stop_event = threading.Event()
        self._running = False
        self._stats: Dict[str, Any] = {
            "camera_frames": 0,
            "audio_chunks": 0,
            "touch_samples": 0,
            "start_time": 0.0,
        }

    # ── 生命周期 ──

    def start(self) -> bool:
        """启动所有采集线程"""
        if self._running:
            _logger.warning("采集器已在运行")
            return False

        self._stop_event.clear()
        self._stats["start_time"] = time.time()

        try:
            from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
                UnifiedSensorPool,
            )
            self._pool = UnifiedSensorPool.get_instance(max_buffer=self._buffer_size)
        except Exception as e:
            _logger.error("初始化 UnifiedSensorPool 失败: %s", e)
            return False

        # [P607/P608] enable_native=false（默认）时原生传感器禁入（cv2 被 native-gate 拦）——
        # 跳过 MultimodalSensorHub 原生初始化，虚拟采集由 UnifiedHardwarePool 兜底。
        # enable_native=true 才走原生摄像头/麦克风路径。
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _lay = (load_yaml_config("component_registry") or {}).get("layering") or {}
            _enable_native = bool(_lay.get("enable_native", False))
        except Exception as e:
            _logger.warning("start 执行失败: %s", e)
            _enable_native = False

        if not _enable_native:
            _logger.info(
                "[P607] enable_native=false 原生传感器禁入——跳过 MultimodalSensorHub 原生初始化"
                "（虚拟采集由硬件池兜底）"
            )
            self._sensor_hub = None
        else:
            try:
                from common.L4_1_models.sensory import get_sensor_class
                MultimodalSensorHub = get_sensor_class("multimodal_sensor_hub")
                self._sensor_hub = MultimodalSensorHub(
                    camera_id=self._camera_id,
                    use_microphone=self._enable_microphone,
                    use_touchpad=self._enable_touchpad,
                    # [P502-v10i 原因级] dshow index 由 UnifiedHardwarePool 独占持有并推
                    # camera/rgb；本 hub 不二次 open 同一 index（DSHOW 独占冲突治理），
                    # 相机帧复用池帧（CameraCapture.capture_frame 已 pool-first）。
                    # 不禁主相机路径——UnifiedHardwarePool 仍为唯一 dshow 持有者。
                    open_dshow_camera=False,
                )
                self._sensor_hub.start_all()
            except Exception as e:
                _logger.error("初始化 MultimodalSensorHub 失败: %s", e)
                return False

        if self._enable_camera:
            self._threads["camera"] = threading.Thread(
                target=self._camera_loop, name="sensor-camera", daemon=True
            )
            self._threads["camera"].start()

        if self._enable_microphone:
            self._threads["audio"] = threading.Thread(
                target=self._audio_loop, name="sensor-audio", daemon=True
            )
            self._threads["audio"].start()

        if self._enable_touchpad:
            self._threads["touch"] = threading.Thread(
                target=self._touch_loop, name="sensor-touch", daemon=True
            )
            self._threads["touch"].start()

        self._running = True
        _logger.info(
            "传感器采集启动: camera=%s audio=%s touch=%s",
            self._enable_camera,
            self._enable_microphone,
            self._enable_touchpad,
        )
        return True

    def stop(self):
        """停止所有采集线程，释放硬件资源"""
        if not self._running:
            return

        self._stop_event.set()
        for name, t in self._threads.items():
            t.join(timeout=2.0)
            if t.is_alive():
                _logger.warning("采集线程 %s 未在2秒内退出", name)

        if self._sensor_hub:
            try:
                self._sensor_hub.stop_all()
            except Exception as e:
                _logger.debug("关闭 sensor hub 时出错: %s", e)

        self._threads.clear()
        self._running = False
        elapsed = time.time() - self._stats["start_time"]
        _logger.info(
            "传感器采集停止: 运行 %.1fs, 相机%d帧, 音频%d块, 触摸%d样本",
            elapsed,
            self._stats["camera_frames"],
            self._stats["audio_chunks"],
            self._stats["touch_samples"],
        )

    # ── 采集循环 ──

    def _camera_loop(self):
        from common.L4_0_engines.hardware.sensors.sensor.pool._types import SensorType

        interval = 1.0 / max(self._camera_fps, 1.0)
        next_time = time.time()

        while not self._stop_event.is_set():
            try:
                if self._sensor_hub is None:
                    # [P607] 原生禁入——虚拟采集由硬件池兜底，本线程仅等待
                    time.sleep(1.0)
                    continue
                frame = self._sensor_hub.camera.capture_frame()
                if frame is not None and isinstance(frame, np.ndarray):
                    self._pool.push(
                        topic="camera/rgb",
                        data=frame,
                        source=f"camera_{self._camera_id}",
                        sensor_type=SensorType.CAMERA_RGB,
                        metadata={"shape": list(frame.shape)},
                    )
                    self._stats["camera_frames"] += 1
            except Exception as e:
                _l.debug("相机采集错误: %s", e)
                time.sleep(0.5)

            next_time += interval
            sleep_dur = next_time - time.time()
            if sleep_dur > 0:
                time.sleep(sleep_dur)
            else:
                next_time = time.time()

    def _audio_loop(self):
        from common.L4_0_engines.hardware.sensors.sensor.pool._types import SensorType

        while not self._stop_event.is_set():
            try:
                audio = self._sensor_hub.microphone.read(duration=self._audio_chunk_dur)
                if audio is not None and len(audio) > 0:
                    self._pool.push(
                        topic="audio/raw",
                        data=audio.astype(np.float32),
                        source="microphone_0",
                        sensor_type=SensorType.AUDIO_RAW,
                        metadata={
                            "sample_rate": self._sensor_hub.microphone.sample_rate,
                            "length": len(audio),
                        },
                    )
                    self._stats["audio_chunks"] += 1
            except Exception as e:
                _l.debug("音频采集错误: %s", e)
                time.sleep(0.1)

    def _touch_loop(self):
        from common.L4_0_engines.hardware.sensors.sensor.pool._types import SensorType

        interval = 1.0 / max(self._touch_hz, 1.0)
        next_time = time.time()

        while not self._stop_event.is_set():
            try:
                pos = self._sensor_hub.touchpad.get_position()
                gesture = self._sensor_hub.touchpad.get_gesture()
                if pos is not None:
                    self._pool.push(
                        topic="touch/coord",
                        data=np.array(pos, dtype=np.float32),
                        source="touchpad_0",
                        sensor_type=SensorType.TOUCH_COORD,
                        metadata={"gesture": gesture},
                    )
                    self._stats["touch_samples"] += 1
            except Exception as e:
                _l.debug("触摸采集错误: %s", e)
                time.sleep(0.1)

            next_time += interval
            sleep_dur = next_time - time.time()
            if sleep_dur > 0:
                time.sleep(sleep_dur)
            else:
                next_time = time.time()

    # ── 状态查询 ──

    @property
    def running(self) -> bool:
        return self._running

    def get_stats(self) -> Dict[str, Any]:
        stats = dict(self._stats)
        if self._running and stats["start_time"] > 0:
            stats["elapsed"] = time.time() - stats["start_time"]
        if self._pool:
            try:
                pool_stats = self._pool.get_stats()
                stats["pool"] = pool_stats
            except Exception as e:
                _logger.warning("get_stats 执行失败: %s", e)
        return stats

    def get_sensor_status(self) -> Dict[str, bool]:
        if not self._sensor_hub:
            return {}
        try:
            st = self._sensor_hub.get_status()
            return {
                "camera": st.get("camera_ok", False),
                "microphone": st.get("microphone_ok", False),
                "touchpad": st.get("touchpad_ok", False),
            }
        except Exception as e:
            _logger.warning("get_sensor_status 执行失败: %s", e)
            return {}
