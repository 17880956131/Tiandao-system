# -*- coding: utf-8 -*-
"""UnifiedHardwarePool — 统一硬件池(单例) — 系统唯一直连硬件的入口

设计原则:
  消除多组件争抢同一摄像头/麦克风 → 一个池持有硬件 → 推入UnifiedSensorPool → 所有消费者订阅

架构:
  UnifiedHardwarePool (唯一摄像头持有者)
    ├── 后台线程: read → preprocess → push("camera/rgb", frame)
    ├── 后台线程: listen → preprocess   → push("audio/raw", chunk)
    └── DeviceManager → 设备发现/健康检查
                    ↓
  UnifiedSensorPool (环形缓冲 + pub-sub + 预处理管道)
    ├── topic: "camera/rgb"  → CameraEye, PerceptionBridge, BrainFluid
    ├── topic: "audio/raw"   → AudioPerceptionLoop
    └── topic: "health/camera" → DeviceManager

消费者 (从UnifiedSensorPool订阅, 绝不直接打开硬件):
  CameraEye        → subscribe("camera/rgb", on_frame) → YOLO detect → consciousness
  PerceptionBridge → subscribe("camera/rgb", on_frame) → feature extraction
  AudioPerception  → subscribe("audio/raw", on_chunk)  → STT
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import os
from common.L1_0_definitions.brand import get_env_var
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from common.L1_0_definitions.constants.path_constants import config_get as configuration_get
from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
    SensorType, UnifiedSensorPool,
)

logger = logging.getLogger("UnifiedHardwarePool")

try:
    import cv2
    _HAS_CV2 = True
except ImportError as e:
    logger.debug("pool 执行失败: %s", e)
    _HAS_CV2 = False
    cv2 = None


class UnifiedHardwarePool(BaseModule):
    _instance: Optional["UnifiedHardwarePool"] = None
    _instance_lock = threading.RLock()

    def __init__(self):
        raise RuntimeError("使用 get_instance() 获取单例")

    @classmethod
    def get_instance(cls) -> "UnifiedHardwarePool":
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    inst = object.__new__(cls)
                    inst._cap = None
                    inst._caps: Dict[int, Any] = {}          # [P0-1] 多路: idx → VideoCapture
                    inst._capture_threads: Dict[int, threading.Thread] = {}
                    inst._camera_topics: Dict[int, str] = {}  # [P0-3] idx → 语义 topic
                    inst._camera_ids: List[int] = []
                    inst._rtsp_threads: Dict[str, threading.Thread] = {}  # [P913] rtsp 源 → 拉流线程
                    inst._rtsp_caps: Dict[str, Any] = {}                 # [P913] rtsp 源 → VideoCapture
                    inst._running = False
                    inst._capture_thread = None
                    inst._pool = None
                    inst._width = 320
                    inst._height = 240
                    inst._fps = 15
                    inst._interval = 1.0 / 15.0
                    inst._frame_count = 0
                    inst._rtsp_frame_count = 0  # [R8-D 2026-10-27] RTSP 独立计数（与本地 DSHOW 拆分，防共享计数制造"虚拟模式却出帧"假象）
                    inst._capture_errors = 0
                    inst._virtual_mode = False
                    inst._audio_stream = None
                    inst._audio_chunk_size = 1024
                    inst._audio_sample_rate = 16000
                    inst._lock = threading.RLock()
                    inst._initialized = False  # 防止重复初始化
                    inst._started = False
                    inst._sensor_registry_threads: Dict[str, Any] = {}  # [P45] 注册表采集线程
                    inst._sensor_type_map: Dict[str, Any] = {}          # [P45] sensor_type 动态映射
                    # [2026-11-10] 昼夜分时切换状态
                    inst._schedule_enabled = False
                    inst._schedule_window = None        # "day" / "night"
                    inst._schedule_last_check = 0.0
                    inst._schedule_patrol_interval = 60.0
                    inst._schedule_day_source = {"kind": "dshow", "index": 0}
                    inst._schedule_night_source = {"kind": "rtsp", "url": ""}
                    inst._schedule_fail_policy = "degraded"
                    inst._schedule_verify_max_attempts = 3
                    inst._camera_degraded = False       # 夜间源不可达时置 True，停止出帧
                    inst._camera_source_label = "dshow:0"  # 当前活跃源标签（日志用）
                    # [路由修复] 唯一/首选物理相机镜像到遗留 camera/rgb 通道；记录承担镜像的 idx，避免多路重复推送。
                    # 原值(回退基准): 无该字段，非 0 路相机只进 camera/rgb/{idx}，遗留 camera/rgb 消费者收不到帧。
                    inst._legacy_rgb_idx: Optional[int] = None
                    cls._instance = inst
        return cls._instance

    @classmethod
    def reset_instance(cls):
        with cls._instance_lock:
            if cls._instance is not None:
                try:
                    cls._instance.stop()
                except Exception as e:
                    logger.warning("reset_instance 执行失败: %s", e)
            cls._instance = None

    def initialize(self, width: int = None, height: int = None, fps: int = None,
                   camera_config: Dict[str, Any] = None,
                   camera_ids: Optional[List[int]] = None) -> bool:
        # 防止重复初始化
        if getattr(self, '_initialized', False):
            logger.info("[HardwarePool] initialize已跳过 (已初始化)")
            return True

        self._pool = UnifiedSensorPool.get_instance()
        self._audio_stream = None
        self._audio_chunk_size = 1024
        self._audio_sample_rate = 16000

        # 优先使用 DeviceManager 提供的相机配置 (设备发现→分配权)
        if camera_config and camera_config.get("shape"):
            dm_shape = camera_config["shape"]
            h, w = dm_shape[0], dm_shape[1]
            self._width, self._height = w, h
            self._fps = camera_config.get("fps", 15)
            self._interval = 1.0 / self._fps
            logger.info("[HardwarePool] 已从 DeviceManager 获取相机配置: %s idx=%d %dx%d@%dfps",
                        camera_config.get("device_id", "?"),
                        camera_config.get("device_index", 0),
                        w, h, self._fps)
        else:
            if width is None:
                width = configuration_get('camera', 'default_width', default=320)
            if height is None:
                height = configuration_get('camera', 'default_height', default=240)
            if fps is None:
                fps = configuration_get('camera', 'default_fps', default=15)
            self._width, self._height, self._fps = width, height, fps
            self._interval = 1.0 / fps

        self._pool.add_rgb_pipeline(resize=(self._width, self._height), normalize=True)

        if not _HAS_CV2:
            logger.warning("[HardwarePool] OpenCV未安装 — [禁假] 虚拟模式=无视觉输入（拒绝合成帧冒充）")
            self._virtual_mode = True
            self._initialized = True
            return True

        # ── [P0-1] 多路摄像头初始化 ──
        # 解析要打开的摄像头 idx 列表（不硬编码, 动态扫描）
        resolved_ids = self._resolve_camera_ids(camera_config, camera_ids)
        self._camera_ids = resolved_ids

        try:
            from common.L1_0_definitions.config.camera_config import (
                register_camera_owner,
                open_camera_silently
            )
            register_camera_owner("UnifiedHardwarePool")
        except Exception as e:
            logger.warning("initialize 执行失败: %s", e)

        opened_count = 0
        for idx in resolved_ids:
            try:
                cap = open_camera_silently(idx)
                if cap is not None and cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        self._caps[idx] = cap
                        # [P0-1] 默认 topic 按路分流: camera/rgb/{idx}（第0路兼容 camera/rgb）
                        topic = f"camera/rgb/{idx}" if idx != 0 else "camera/rgb"
                        self._camera_topics[idx] = topic
                        backend = camera_config.get("backend", "DSHOW") if camera_config else "DSHOW"
                        logger.info("[HardwarePool] 摄像头%d 就绪 (%s %dx%d) topic=%s",
                                    idx, backend, frame.shape[1], frame.shape[0], topic)
                        opened_count += 1
                    else:
                        try: cap.release()
                        except Exception as _release_err:
                            logger.debug("[HardwarePool] cap.release 失败: %s", _release_err)
                else:
                    if cap is not None:
                        try: cap.release()
                        except Exception as e:
                            logger.warning("initialize 执行失败: %s", e)
            except Exception as e:
                logger.info("[HardwarePool] 摄像头%d 打开异常: %s", idx, e)

        # 兼容单路: 保留 _cap 引用（既有调用方可能直接读 _cap）
        if 0 in self._caps:
            self._cap = self._caps[0]
        elif self._caps:
            self._cap = self._caps[list(self._caps.keys())[0]]

        if opened_count == 0:
            logger.warning("[HardwarePool] ⚠️ 物理摄像头不可用 — [禁假] 虚拟模式=无视觉输入（拒绝随机噪声冒充）")
            logger.warning("[HardwarePool]    请检查: 摄像头是否连接/驱动是否正常/权限是否允许")
            self._virtual_mode = True
        else:
            logger.info("[HardwarePool] 摄像头持有中: %d 路, 将在 start() 后开始采集", opened_count)

        # 设置分辨率（仅对已打开的摄像头生效）
        for idx, cap in self._caps.items():
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
                cap.set(cv2.CAP_PROP_FPS, self._fps)
            except Exception as e:
                logger.warning("initialize 执行失败: %s", e)

        # [2026-11-10] 读取昼夜分时切换配置（从 camera.schedule 段，与 black_frame_std 同源）
        try:
            _sched = configuration_get('camera', 'schedule', default={}) or {}
            self._schedule_enabled = bool(_sched.get('enabled', False))
            if self._schedule_enabled:
                self._schedule_day_source = _sched.get('day_source', {"kind": "dshow", "index": 0})
                self._schedule_night_source = _sched.get('night_source', {"kind": "rtsp", "url": ""})
                self._schedule_patrol_interval = float(_sched.get('patrol_interval_s', 60.0))
                self._schedule_fail_policy = str(_sched.get('fail_policy', "degraded"))
                self._schedule_verify_max_attempts = int(_sched.get('verify', {}).get('max_attempts', 3))
                self._schedule_window = self._get_time_window()
                logger.info("[HardwarePool] 昼夜分时切换已启用: 时段=%s day=%s night=%s patrol=%.0fs",
                            self._schedule_window, self._schedule_day_source, self._schedule_night_source,
                            self._schedule_patrol_interval)
        except Exception as e:  # noqa: BLE001
            self._schedule_enabled = False
            logger.warning("[HardwarePool] 读取切换配置失败（禁用切换）: %s", str(e)[:80])

        self._initialized = True
        return True

    def _resolve_camera_ids(self, camera_config: Dict[str, Any] = None,
                            camera_ids: Optional[List[int]] = None) -> List[int]:
        """解析要打开的摄像头 idx 列表（动态, 不硬编码）

        优先级:
          1. 显式 camera_ids 参数
          2. camera_config 中声明的 device_index
          3. 扫描 0..4 探测全部可用 idx
        """
        # [P607 依赖分层] L2 外围原生层默认不进启动链：enable_native=false 时
        # 不扫描/不打开物理 DSHOW 摄像头（obsensor/ffmpeg DLL 加载/周期性 read
        # 状态损坏 → KERNELBASE 0xc06d007f，Python try 拦不住）。强制虚拟模式，
        # _capture_virtual 喂合成帧，感知管线降级但不崩。
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _lay = (load_yaml_config("component_registry") or {}).get("layering") or {}
            _p607_on = bool(_lay.get("enabled", False))
            _p607_native = bool(_lay.get("enable_native", False))
        except Exception as e:  # noqa: BLE001 — 配置不可读走现状（物理扫描）
            logger.warning("_resolve_camera_ids 执行失败: %s", e)
            _p607_on, _p607_native = False, True
        if _p607_on and not _p607_native:
            self._virtual_mode = True
            logger.warning("[P607][L2] UnifiedHardwarePool 跳过物理摄像头扫描 "
                          "(enable_native=false) — [禁假] 虚拟模式=无视觉输入（拒绝合成帧冒充）")
            return []

        if camera_ids is not None and len(camera_ids) > 0:
            return list(dict.fromkeys(int(i) for i in camera_ids))

        if camera_config and camera_config.get("device_index") is not None:
            return [int(camera_config["device_index"])]

        # 动态扫描全部可用 idx（[P494] 复用 P490 加固：禁止主线程裸 cv2 遍历——
        # obsensor/ffmpeg DLL 加载失败会进程级崩溃 0xc06d007f，Python try/except
        # 捕获不了。Windows 用 PnP 预检确定摄像头数量，再对存在的索引用
        # open_camera_silently（带 owner guard + stderr 抑制）试开确认。）
        found: List[int] = []
        try:
            import sys as _sys
            from common.L1_0_definitions.config.camera_config import open_camera_silently
            from common.L0_0_adapters.hardware.camera.config import _CAMERA_ACCESS_LOCK
            n_max = 5
            if _sys.platform == "win32":
                import subprocess
                r = subprocess.run(
                    ["powershell", "-NoProfile", "-Command",
                     "Get-PnpDevice -Class Camera -Status OK | Measure-Object | Select -Expand Count"],
                    capture_output=True, text=True, timeout=10,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # [P879] 弹窗治理：PnP 摄像头预检 powershell 不闪黑窗
                n_max = int((r.stdout or "0").strip() or "0")
            # [P502-v10i] 扫描全程持摄像头锁：试开+read+release 与采集打开互斥
            # （Windows DSHOW 摄像头独占冲突 → 0xC0000374 堆损坏治理）
            # 帧有效性闸门阈值：仅"能打开+read 返回 True"不足以判定可用，
            # 黑帧设备（如 XiaoMi）也能 ret=True，必须再校验画面标准差。
            min_frame_std = float(
                configuration_get("camera", "min_frame_std", default=6.0))
            probe_frames = int(
                configuration_get("camera", "probe_frames", default=15))
            min_valid_ratio = float(
                configuration_get("camera", "min_valid_frame_ratio", default=0.6))
            with _CAMERA_ACCESS_LOCK:
                for idx in range(min(n_max, 5)):
                    cap = None
                    try:
                        cap = open_camera_silently(idx)
                        if cap is not None and cap.isOpened():
                            # 多帧采样 + 稳健判据：不能只取最大 std——部分缺陷设备
                            # （如 XiaoMi）开机前几帧会吐出高 std 噪点帧，稳定后持续黑帧。
                            # 改用：采样 probe_frames 帧，要求达标帧占比≥min_valid_frame_ratio
                            # 且 std 中位数也达标，瞬时噪点无法靠单帧骗过闸门。
                            std_samples: List[float] = []
                            for _probe_i in range(probe_frames):
                                ret, probe_frame = cap.read()
                                if not ret or probe_frame is None:
                                    continue
                                try:
                                    std_samples.append(float(probe_frame.std()))
                                except Exception:
                                    continue
                            if std_samples:
                                _sorted = sorted(std_samples)
                                _mid = len(_sorted) // 2
                                median_std = (
                                    _sorted[_mid] if len(_sorted) % 2
                                    else 0.5 * (_sorted[_mid - 1] + _sorted[_mid]))
                                valid_count = sum(
                                    1 for s in std_samples if s >= min_frame_std)
                                valid_ratio = valid_count / len(std_samples)
                            else:
                                median_std = None
                                valid_ratio = 0.0
                            if (median_std is not None
                                    and median_std >= min_frame_std
                                    and valid_ratio >= min_valid_ratio):
                                found.append(idx)
                                logger.info(
                                    "[HardwarePool] 摄像头%d 通过有效性闸门 "
                                    "median_std=%.2f 达标占比=%.2f (n=%d)",
                                    idx, median_std, valid_ratio, len(std_samples))
                            else:
                                logger.warning(
                                    "[HardwarePool] 摄像头%d 黑帧/无效（median_std=%s，"
                                    "达标占比=%.2f，阈值%s，n=%d），扫描剔除",
                                    idx, median_std, valid_ratio,
                                    min_frame_std, len(std_samples))
                    except Exception as e:
                        logger.warning("_resolve_camera_ids 执行失败: %s", e)
                        continue
                    finally:
                        if cap is not None:
                            try:
                                cap.release()
                            except Exception as e:
                                logger.warning("_resolve_camera_ids release 失败: %s", e)
            if not found:
                # 回退: 单路 0
                found = [0]
        except Exception as e:
            logger.debug("[HardwarePool] 摄像头扫描失败, 回退 idx=0: %s", e)
            found = [0]
        logger.info("[HardwarePool] 动态扫描摄像头 idx: %s", found)
        return found

    def start(self):
        # 防止重复启动
        if getattr(self, '_started', False):
            logger.info("[HardwarePool] start已跳过 (已启动)")
            return
        if self._running:
            return
        if self._pool is None:
            raise RuntimeError("先调用 initialize()")

        self._running = True
        self._started = True
        # [P490] 摄像头流周期刷新（obsensor/ffmpeg DLL 长时间持续 read 会状态损坏，
        # 运行约8分钟触发 KERNELBASE 0xc06d007f 进程级崩溃——Python try 拦不住）
        # [修复 20261106] 原实现单实例共享 _last_reopen_time：cam0/cam1 两采集线程
        # 共用同一时间戳，cam1 每次刷新都会重置它 → cam0 永远进不去 180s 窗口，
        # 实测 07:52:59/07:55:59/07:58:59 仅 cam1 刷新、cam0 零次，最终 cam0
        # 07:57:15 起读帧失败 frames 停滞。改为按 camera_idx 独立记录。
        self._pool_capture_start_time = time.time()
        self._last_reopen_time = {}
        self._reopen_interval = 180  # 每 180 秒释放重开 cap，刷新 DLL 状态

        # [P0-1] 每路摄像头独立采集线程（并行）
        if self._camera_ids:
            for idx in self._camera_ids:
                t = threading.Thread(
                    target=self._capture_loop, args=(idx,),
                    daemon=True, name=f"hardware-pool-cam{idx}")
                self._capture_threads[idx] = t
                t.start()
        else:
            # 无显式多路: 兼容旧单线程入口
            self._capture_thread = threading.Thread(
                target=self._capture_loop, args=(0,), daemon=True, name="hardware-pool")
            self._capture_thread.start()
        # [2026-10-26] RTSP 常驻视觉源（P913）：device_manager.yaml 中 backend=rtsp 的
        # 摄像头设备 → 独立拉流线程推 camera/rgb（训练感知流真实源，禁假清零）。
        # 独立于 idx/DSHOW 机制，不动 owner 白名单（走 UnifiedSensorPool.push API）。
        self._start_rtsp_sources()
        logger.info("[HardwarePool] 采集循环启动 %.1ffps %d路 %s",
                    self._fps, len(self._camera_ids) or 1,
                    "虚拟" if self._virtual_mode else "物理")
        # [P45-P0] 采集器注册表：启动注册的新传感器采集线程（L8 失败回退原采集）
        try:
            from common.L4_0_engines.hardware.unified.hardware.acquisition_registry import (
                start_registry_acquisition)
            start_registry_acquisition(self)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("[P45] 注册表采集启动降级: %s", str(e)[:80])
        # [P502-v10i] 多摄像头统筹：多路聚合器（配置驱动，L8 失败降级不阻断）
        try:
            _mf = configuration_get('camera', 'multi_fusion', default=None) or {}
            if _mf.get("enabled", False):
                from common.L4_0_engines.hardware.sensors.preprocessing.multi_camera_fusion import (
                    MultiCameraFusion)
                self._fusion = MultiCameraFusion(
                    self._pool, self._camera_ids,
                    sync_window_ms=int(_mf.get("sync_window_ms", 50)),
                    output_topic=_mf.get("output_topic", "camera/rgb/merged"),
                    min_quality=float(_mf.get("min_quality", 0.6)),
                    min_sources=int(_mf.get("min_sources", 2)),
                )
                self._fusion.start()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("[HardwarePool] 多摄像头聚合启动降级: %s", str(e)[:80])

    def stop(self):
        self._running = False
        # [P45-P0] 停止注册表采集线程
        try:
            from common.L4_0_engines.hardware.unified.hardware.acquisition_registry import (
                stop_registry_acquisition)
            stop_registry_acquisition(self)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("[P45] 注册表采集停止降级: %s", str(e)[:80])
        if self._capture_thread:
            self._capture_thread.join(timeout=3)
        for t in self._capture_threads.values():
            try:
                t.join(timeout=3)
            except Exception as e:
                logger.warning("stop 执行失败: %s", e)
        # [P913] 停止 RTSP 拉流线程 + 释放 cap
        for _name, _t in list(getattr(self, "_rtsp_threads", {}).items()):
            try:
                _t.join(timeout=3)
            except Exception as e:
                logger.warning("stop 执行失败: %s", e)
        for _name, _cap in list(getattr(self, "_rtsp_caps", {}).items()):
            try:
                if _cap is not None:
                    _cap.release()
            except Exception as e:
                logger.warning("stop 执行失败: %s", e)
        self._rtsp_caps.clear()
        self._rtsp_threads.clear()
        with self._lock:
            for idx, cap in list(self._caps.items()):
                try:
                    if cap.isOpened():
                        cap.release()
                except Exception as e:
                    logger.warning("stop 执行失败: %s", e)
            self._caps.clear()
            if self._cap is not None:
                try:
                    if self._cap.isOpened():
                        self._cap.release()
                except Exception as e:
                    logger.warning("stop 执行失败: %s", e)
                self._cap = None
        # [P502-v10i] 多摄像头聚合器停止
        try:
            if getattr(self, '_fusion', None) is not None:
                self._fusion.stop()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("[HardwarePool] 多摄像头聚合停止降级: %s", str(e)[:80])
        logger.info("[HardwarePool] 已停止 | 帧:%d 错误:%d",
                    self._frame_count, self._capture_errors)

    # ── [P913-dyn 2026-11-04] RTSP 动态地址发现 ─────────────────────────
    # 摄像头走 DHCP，断网重连后 IP 可能变化（曾 192.168.8.110 ARP Incomplete 失联），
    # 固定 url 会永久失联。失联时并发扫描本网段常见 RTSP 端口重新发现设备。
    # 仅本机回环 + 家庭局域网只读探测（用户网络边界内合规），不写任何系统状态。
    def _tcp_port_open(self, host: str, port: int, timeout: float) -> bool:
        import socket
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except Exception as e:
            logger.warning("_tcp_port_open 执行失败: %s", e)
            return False

    def _rtsp_probe(self, host: str, port: int, timeout: float) -> bool:
        """RTSP OPTIONS 握手验证：端口开放≠RTSP 服务（8000 端口可能只是 SDK/管理面）。
        OPTIONS 多数服务器不需认证，401 也属 RTSP 服务（响应头含 RTSP/1.0）。"""
        import socket
        try:
            with socket.create_connection((host, port), timeout=timeout) as s:
                s.settimeout(timeout)
                s.sendall(b"OPTIONS rtsp://%s:%d/ RTSP/1.0\r\nCSeq: 1\r\n\r\n"
                          % (host.encode(), port))
                data = s.recv(256)
                return b"RTSP/1.0" in data
        except Exception as e:
            logger.debug("_rtsp_probe 执行失败: %s", e)
            return False

    def _scan_subnet_ips(self, subnet: str) -> List[str]:
        """由 "a.b.c.0/24" 生成候选 IP 列表（主机位 .1-.254）。"""
        import ipaddress
        try:
            net = ipaddress.ip_network(subnet, strict=False)
            return [str(ip) for ip in net.hosts()]
        except Exception as e:
            logger.warning("_scan_subnet_ips 执行失败: %s", e)
            return []

    def _local_subnet(self) -> str:
        """本机主接口局域网网段（UDP connect 取本地地址 → /24）。"""
        import socket
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("192.168.8.1", 1))  # 家庭局域网网关探测（网关不在线不影响取址）
            ip = s.getsockname()[0]
            s.close()
            return ip.rsplit(".", 1)[0] + ".0/24"
        except Exception as e:
            logger.warning("_local_subnet 执行失败: %s", e)
            return "192.168.8.0/24"

    def _local_subnets(self) -> List[str]:
        """本机全部物理接口 IPv4 网段（过滤虚拟网卡）。

        [P913-dyn v2 2026-11-04] 摄像头换 IP 时网段也可能漂移（8.x → 123.x 实测），
        单网段扫描失效 → auto 模式枚举本机所有可达网段逐个扫。
        """
        import socket
        try:
            import psutil
            addrs = psutil.net_if_addrs()
        except Exception as e:
            logger.warning("_local_subnets 执行失败: %s", e)
            return [self._local_subnet()]
        subnets: List[str] = []
        for iface, snics in addrs.items():
            _n = iface.lower()
            if any(k in _n for k in ("vethernet", "letstap", "loopback", "docker", "wsl", "tap")):
                continue  # 虚拟交换机/隧道网卡无真实摄像头
            for snic in snics:
                if snic.family != socket.AF_INET:
                    continue
                ip = snic.address
                if ip.startswith("127.") or ip.startswith("169.254."):
                    continue
                subnets.append(ip.rsplit(".", 1)[0] + ".0/24")
        return sorted(set(subnets)) or [self._local_subnet()]

    def _discover_rtsp_endpoints(self, dev_cfg: Dict[str, Any]) -> List[str]:
        """并发扫描网段 RTSP 端口 → 候选 rtsp url 列表（不含固定 url，调用方自行并入）。

        配置 discovery: {enabled, subnet(auto|a.b.c.0/24), ports, timeout_ms, max_workers}
        （P363 配置化，不硬编码）。凭据/路径从固定 url 继承，端口/子码流按发现端口对齐。
        """
        disc = dev_cfg.get("discovery", {}) or {}
        if not disc.get("enabled", False):
            return []
        # subnet 支持：auto（本机全部物理接口网段）/ 单网段字符串 / 网段列表
        _sub = disc.get("subnet", "auto") or "auto"
        if _sub == "auto":
            subnets = self._local_subnets()
        elif isinstance(_sub, (list, tuple)):
            subnets = [str(s) for s in _sub]
        else:
            subnets = [str(_sub)]
        ports = [int(p) for p in (disc.get("ports") or [554, 8554, 8000, 37777])]
        timeout = float(disc.get("timeout_ms", 250)) / 1000.0
        workers = int(disc.get("max_workers", 32))
        import re
        import concurrent.futures as _cf
        ips: List[str] = []
        for s in subnets:
            ips.extend(self._scan_subnet_ips(s))
        ips = sorted(set(ips))
        if not ips:
            logger.warning("[P913-dyn] 网段解析失败: %s — 跳过动态发现", subnets)
            return []
        open_map: Dict[str, List[int]] = {}
        with _cf.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(self._tcp_port_open, ip, p, timeout): (ip, p)
                    for ip in ips for p in ports}
            for fut in _cf.as_completed(futs):
                ip, p = futs[fut]
                try:
                    if fut.result():
                        open_map.setdefault(ip, []).append(p)
                except Exception as e:
                    logger.warning("_discover_rtsp_endpoints 执行失败: %s", e)
                    continue
        # 凭据/路径从固定 url 继承（rtsp://user:pass@ip:port/path）
        fixed_url = dev_cfg.get("url", "") or ""
        prefix, port_part, path_part = "rtsp://", ":554", "/stream2"
        if fixed_url:
            _m = re.match(r"rtsp://([^@]+@)?([^:/]+)(:\d+)?(/.*)?$", fixed_url)
            if _m:
                if _m.group(1):
                    prefix = "rtsp://" + _m.group(1)
                port_part = _m.group(3) or ":554"
                path_part = _m.group(4) or "/stream2"
        urls: List[str] = []
        for ip in sorted(open_map):
            for p in sorted(open_map[ip]):
                # [P913-dyn v2] RTSP OPTIONS 验证：仅保留真 RTSP 服务（过滤 8000 等非 RTSP 开放端口）
                if not self._rtsp_probe(ip, p, min(timeout + 0.25, 1.0)):
                    logger.debug("[P913-dyn] %s:%d 端口开放但非 RTSP，过滤", ip, p)
                    continue
                urls.append(f"{prefix}{ip}{port_part if p == 554 else f':{p}'}"
                            f"{path_part if p == 554 else '/stream2'}")
        if urls:
            logger.info("[P913-dyn] RTSP 动态发现 %d 个候选: %s", len(urls),
                        ", ".join(u.split("@")[-1] for u in urls))
        return urls

    def _start_rtsp_sources(self):
        """[P913] 启动 device_manager.yaml 中 backend=rtsp 的摄像头拉流线程。

        独立于 idx/DSHOW 机制：RTSP 是网络流（URL），不走 P502 本地 DSHOW 互斥，
        也不占用本地摄像头。推流走 UnifiedSensorPool.push("camera/rgb", ...)——
        训练 tick（serve_train_coordinator）get_latest("camera/rgb") 直接消费。
        配置缺失/加载失败 → L8 降级不阻断主采集（保持现状：dshow 无帧则禁假拒绝）。
        [P913-dyn] dynamic_discovery=true 时固定 url 为优先候选，失联后扫描网段
        重新发现（DHCP IP 漂移治理，禁假纪律不变：无真实帧不推合成）。
        """
        if not _HAS_CV2:
            logger.warning("[P913] OpenCV 缺失，RTSP 源跳过（保持禁假拒绝路径）")
            return
        rtsp_devs: List[Dict[str, Any]] = []
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _dm = load_yaml_config("device_manager", required=False) or {}
            _devices = _dm.get("devices", {}) or {}
            for _name, _dev in _devices.items():
                if _dev.get("type") == "camera" and _dev.get("backend") == "rtsp" \
                        and _dev.get("status") not in ("disabled",):
                    _url = _dev.get("url", "")
                    _dyn = bool((_dev.get("discovery", {}) or {}).get("enabled", False))
                    if not _url and not _dyn:
                        continue
                    urls: List[str] = []
                    if _url:
                        urls.append(_url)
                    if _dyn:
                        urls.extend(u for u in self._discover_rtsp_endpoints(_dev)
                                    if u not in urls)
                    if not urls:
                        logger.warning("[P913] %s 无可用 RTSP 地址（固定 url 为空且动态发现无果）— 禁假：不推合成帧",
                                       _name)
                        continue
                    rtsp_devs.append({"name": _name, "urls": urls, "cfg": _dev,
                                      "width": (_dev.get("params", {}) or {}).get("width", 640),
                                      "height": (_dev.get("params", {}) or {}).get("height", 480)})
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("[P913] RTSP 设备配置读取失败（降级，维持现状）: %s", str(e)[:80])
            return
        for _d in rtsp_devs:
            try:
                t = threading.Thread(
                    target=self._rtsp_loop, args=(_d["name"], _d["urls"],
                                                  _d["width"], _d["height"], _d["cfg"]),
                    daemon=True, name=f"hardware-pool-rtsp-{_d['name']}")
                self._rtsp_threads[_d["name"]] = t
                t.start()
                _shown = ", ".join(u.split("@")[-1] for u in _d["urls"])
                logger.info("[P913] RTSP 常驻视觉源启动: %s 候选[%d]: %s topic=camera/rgb", _d["name"], len(_d["urls"]), _shown)
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("[P913] RTSP 源 %s 启动失败（降级）: %s", _d["name"], str(e)[:80])

    def _rtsp_loop(self, src_name: str, urls: List[str], width: int, height: int,
                   dev_cfg: Dict[str, Any] = None):
        """[P913] RTSP 拉流循环：cv2 拉流 push camera/rgb；断线重连、多候选轮换、
        候选耗尽动态源周期重扫（DHCP IP 漂移治理），禁假纪律只推真实帧。"""
        logger.info("[P913] RTSP 采集线程启动 src=%s 候选=%d", src_name, len(urls))
        cap = None
        fail_count = 0
        pushed_count = 0
        url_idx = 0
        last_rescan = 0.0
        _fail_thresh = 4  # 单候选连续失败 4 次（约 20s）→ 切换下一候选
        while getattr(self, "_running", False):
            try:
                if cap is None or not cap.isOpened():
                    _dyn = bool((dev_cfg.get("discovery", {}) or {}).get("enabled", False)) \
                        if dev_cfg else False
                    _iv = float(((dev_cfg.get("discovery", {}) or {}).get("rescan_interval_s", 300))
                                if dev_cfg else 300)
                    if not urls:
                        # 无候选（配置无固定 url 且启动扫描无果）：动态源周期重扫
                        if _dyn and time.time() - last_rescan >= _iv:
                            last_rescan = time.time()
                            _new = self._discover_rtsp_endpoints(dev_cfg or {})
                            if _new:
                                urls = list(dict.fromkeys(_new))
                                url_idx = 0
                                logger.info("[P913-dyn] %s 重扫发现 %d 候选", src_name, len(urls))
                        fail_count += 1
                        if fail_count == 1 or fail_count % 20 == 0:
                            logger.warning("[P913] RTSP %s 无可用候选（累计 %d 次，每 %ds 重扫）",
                                           src_name, fail_count, int(_iv))
                        time.sleep(5)
                        continue
                    if url_idx >= len(urls):
                        # 候选耗尽 → 动态源周期重扫；固定源回首候选
                        if _dyn and time.time() - last_rescan >= _iv:
                            last_rescan = time.time()
                            _new = self._discover_rtsp_endpoints(dev_cfg or {})
                            if _new:
                                urls = list(dict.fromkeys(_new))
                                logger.info("[P913-dyn] %s 候选耗尽，重扫发现 %d 候选",
                                            src_name, len(urls))
                        url_idx = 0
                        fail_count = 0
                    url = urls[url_idx]
                    _host, _port = url.split("@")[-1].split("/")[0].rsplit(":", 1)
                    # [P913-dyn v3] TCP 预检防黑洞地址卡死 cv2（cv2 构造即发起连接）
                    if self._tcp_port_open(_host, int(_port), timeout=0.8):
                        try:
                            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
                            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000)  # [P913-fix] 显式超时防 read 阻塞
                            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000)
                        except Exception as e:
                            logger.warning("_rtsp_loop 执行失败: %s", e)
                            cap = None
                    else:
                        cap = None
                    if cap is None or not cap.isOpened():
                        fail_count += 1
                        if fail_count == 1 or fail_count % 20 == 0:
                            logger.warning("[P913] RTSP %s 候选 %s 连接失败（累计 %d 次，5s 后重试）",
                                           src_name, url.split("@")[-1].split("/")[0], fail_count)
                        if cap is not None:
                            try:
                                cap.release()
                            except Exception as e:
                                logger.warning("_rtsp_loop 执行失败: %s", e)
                            cap = None
                        if fail_count >= _fail_thresh:
                            url_idx += 1
                            fail_count = 0
                            logger.info("[P913-dyn] %s 切换候选 %d/%d",
                                        src_name, min(url_idx + 1, len(urls)), len(urls))
                        time.sleep(5)
                        continue
                    fail_count = 0
                    logger.info("[P913] RTSP %s 已连接 (%s)", src_name, url.split("@")[-1].split("/")[0])
                ret, frame = cap.read()
                if not ret or frame is None:
                    fail_count += 1
                    if fail_count == 1 or fail_count % 20 == 0:
                        logger.warning("[P913] RTSP %s 无帧（累计 %d 次），重连中", src_name, fail_count)
                    try:
                        cap.release()
                    except Exception as e:
                        logger.warning("_rtsp_loop 执行失败: %s", e)
                    cap = None
                    if fail_count >= _fail_thresh:
                        url_idx += 1
                        fail_count = 0
                        logger.info("[P913-dyn] %s 切换候选 %d/%d",
                                    src_name, min(url_idx + 1, len(urls)), len(urls))
                    time.sleep(5)
                    continue
                fail_count = 0
                pushed_count += 1
                try:
                    self._pool.push("camera/rgb", frame,
                                    source=f"rtsp_{src_name}",
                                    sensor_type=SensorType.CAMERA_RGB)
                except Exception as e:  # noqa: BLE001
                    logger.debug("[P913] push 失败: %s", str(e)[:60])
                if pushed_count <= 3 or pushed_count % 300 == 0:
                    logger.info("[P913] RTSP %s 已推 %d 帧", src_name, pushed_count)
                self._frame_count += 1
                self._rtsp_frame_count += 1  # [R8-D] RTSP 独立累加（本地虚拟循环不加此计数）
            except Exception as e:  # noqa: BLE001 — L8 循环兜底
                fail_count += 1
                if fail_count == 1 or fail_count % 20 == 0:
                    logger.warning("[P913] RTSP %s 采集异常（累计 %d 次）: %s",
                                   src_name, fail_count, str(e)[:80])
                try:
                    if cap is not None:
                        cap.release()
                except Exception as e:
                    logger.warning("_rtsp_loop 执行失败: %s", e)
                cap = None
                if fail_count >= _fail_thresh:
                    url_idx += 1
                    fail_count = 0
                time.sleep(5)
        if cap is not None:
            try:
                cap.release()
            except Exception as e:
                logger.warning("_rtsp_loop 执行失败: %s", e)
        logger.info("[P913] RTSP %s 拉流线程退出（共推 %d 帧）", src_name, pushed_count)

    def _capture_loop(self, camera_idx: int = 0):
        logger.info("[HardwarePool] 采集线程启动 camera_idx=%d (virtual=%s)",
                    camera_idx, self._virtual_mode)
        frame_log_count = 0
        audio_log_count = 0
        touch_log_count = 0
        last_stat_time = time.time()
        while self._running:
            try:
                if self._virtual_mode:
                    # [禁假] 视觉侧数据真实性闸门（P865 禁音频虚拟扩展到摄像头）：
                    # 虚拟模式 = 无真实摄像头 → 不产任何合成帧（拒绝随机噪声冒充视觉）
                    self._virtual_frames_rejected = getattr(self, "_virtual_frames_rejected", 0) + 1
                    if self._virtual_frames_rejected <= 3 or self._virtual_frames_rejected % 100 == 0:
                        logger.warning(
                            "[禁假] 虚拟模式拒绝合成帧推池（累计拒绝=%d）——无真实摄像头则不产假视觉",
                            self._virtual_frames_rejected)
                    # 触觉/IMU 合成同样不推（禁假——虚拟=无输入）
                    frame_log_count += 1
                else:
                    success = self._capture_real(camera_idx)
                    if success:
                        frame_log_count += 1
                    else:
                        if self._capture_errors > 0 and self._capture_errors <= 3:
                            logger.warning("[HardwarePool] 摄像头%d 采集失败 (errors=%d), 考虑切换虚拟模式",
                                           camera_idx, self._capture_errors)
                    # [P865+] 主进程永远不直接采集音频（P608/P610 禁入 sounddevice）——
                    # 真实音频统一由 WorkerAudioPump（worker 子进程）注入 audio/raw——禁虚拟回退
                    if camera_idx == 0 and frame_log_count % 2 == 0:
                        audio_log_count += 1
                    # [禁假] 触觉/IMU 合成输入停推——无真实触摸屏/IMU 则不产假输入
                    # （get_latest 消费者已 None-safe：无输入→模态特征不写——如实降级）
                    if camera_idx == 0 and frame_log_count % 3 == 0:
                        touch_log_count += 1
                # 每15秒打印一次采集统计
                now = time.time()
                if now - last_stat_time >= 15:
                    _mode = "虚拟" if self._virtual_mode else ("降级" if getattr(self, '_camera_degraded', False) else "物理")
                    logger.info("[HardwarePool] 采集状态 cam%d: 模式=%s source=%s frames=%d rtsp_frames=%d audio=%d touch=%d errors=%d",
                                camera_idx, _mode, getattr(self, '_camera_source_label', 'dshow:0'),
                                self._frame_count, self._rtsp_frame_count, audio_log_count,
                                touch_log_count, self._capture_errors)
                    last_stat_time = now
                # [P490] 摄像头流周期刷新：释放重开 cap，避免 obsensor/ffmpeg
                # DLL 状态累积导致的进程级崩溃（见 _maybe_reopen_camera 注释）
                self._maybe_reopen_camera(camera_idx)
                # [2026-11-10] 昼夜分时切换巡检
                self._check_schedule_switch(camera_idx)
            except Exception as e:
                self._capture_errors += 1
                if self._capture_errors <= 3:
                    logger.warning("[HardwarePool] 采集异常 cam%d: %s", camera_idx, e)
            time.sleep(self._interval)

    def _maybe_reopen_camera(self, camera_idx: int = 0):
        """[P490] 摄像头流周期刷新。

        实证：cv2.VideoCapture 长时间持续 read（约 8 分钟）会触发
        obsensor/ffmpeg DLL 状态损坏 → KERNELBASE 0xc06d007f 进程级崩溃
        （Python try/except 拦不住——原生崩溃）。通过周期释放 cap 并
        经 open_camera_silently（隔离路径）重开，刷新 DLL 状态。
        """
        if self._virtual_mode:
            return
        # [2026-11-10] degraded 状态下不重开 dshow（夜间源不可达时禁止偷偷摸设备）
        if getattr(self, '_camera_degraded', False):
            return
        # [2026-11-10] schedule 生效且当前时段不是 dshow 源时也不重开
        if getattr(self, '_schedule_enabled', False):
            _win = getattr(self, '_schedule_window', 'day')
            _day_kind = (getattr(self, '_schedule_day_source', {}) or {}).get('kind', 'dshow')
            if _win != 'day' and _day_kind == 'dshow':
                return
        if time.time() - self._last_reopen_time.get(
                camera_idx, self._pool_capture_start_time) < self._reopen_interval:
            return
        self._last_reopen_time[camera_idx] = time.time()
        try:
            cap = self._caps.get(camera_idx)
            if cap is not None:
                try:
                    cap.release()
                except Exception as e:
                    logger.warning("_maybe_reopen_camera 执行失败: %s", e)
            from common.L1_0_definitions.config.camera_config import open_camera_silently
            new_cap = open_camera_silently(camera_idx)
            if new_cap is not None and new_cap.isOpened():
                self._caps[camera_idx] = new_cap
                if camera_idx == 0:
                    self._cap = new_cap
                try:
                    new_cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
                    new_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
                    new_cap.set(cv2.CAP_PROP_FPS, self._fps)
                except Exception as e:
                    logger.warning("_maybe_reopen_camera 执行失败: %s", e)
                logger.info("[HardwarePool] 摄像头%d 周期刷新完成 (释放重开, 防DLL累积崩溃)",
                            camera_idx)
            else:
                logger.warning("[HardwarePool] 摄像头%d 周期重开失败，保持原采集状态",
                               camera_idx)
        except Exception as e:
            logger.warning("[HardwarePool] 摄像头%d 周期刷新跳过: %s", camera_idx, str(e)[:100])

    # ──────────────────────────────────────────────
    # [2026-11-10] 昼夜分时摄像头切换
    # ──────────────────────────────────────────────
    def _get_time_window(self) -> str:
        """根据当前时间判断白天/夜间。读 camera.schedule.day_window 配置。"""
        import datetime as _dt
        now = _dt.datetime.now()
        cur_minutes = now.hour * 60 + now.minute
        try:
            _sched = configuration_get('camera', 'schedule', default={}) or {}
            _dw = _sched.get('day_window', {})
            day_start_str = str(_dw.get('start', "07:00"))
            day_end_str = str(_dw.get('end', "19:00"))
            def _parse(s):
                h, m = s.split(":")
                return int(h) * 60 + int(m)
            ds = _parse(day_start_str)
            de = _parse(day_end_str)
            if ds <= de:
                return "day" if ds <= cur_minutes < de else "night"
            else:
                return "day" if cur_minutes >= ds or cur_minutes < de else "night"
        except Exception as e:
            logger.warning("_get_time_window 执行失败: %s", e)
            return "day"  # 默认白天（保守：不切到不可达的夜间源）

    def _open_source_with_verify(self, source: dict, camera_idx: int = 0):
        """打开指定源并校验首帧非黑。返回 (cap, label) 或 (None, None)。

        source 格式:
          {"kind": "dshow", "index": 0}
          {"kind": "rtsp", "url": "rtsp://..."}
        """
        black_std = float(configuration_get('camera', 'black_frame_std', default=6.0))
        try:
            if source.get("kind") == "dshow":
                idx = int(source.get("index", 0))
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    try: cap.release()
                    except Exception as e:
                        logger.warning("_open_source_with_verify 执行失败: %s", e)
                    return None, None
                # 读缓冲 + 测试帧
                for _ in range(3):
                    cap.read()
                ok, frame = cap.read()
                if not ok or frame is None:
                    try: cap.release()
                    except Exception as e:
                        logger.warning("_open_source_with_verify 执行失败: %s", e)
                    return None, None
                fstd = float(frame.std()) if frame.size else 0.0
                fmean = float(frame.mean()) if frame.size else 0.0
                if fstd < black_std:
                    logger.warning("[schedule] DSHOW idx=%d 首帧黑(std=%.1f<%.1f mean=%.1f) — 校验失败",
                                   idx, fstd, black_std, fmean)
                    try: cap.release()
                    except Exception as e:
                        logger.warning("_open_source_with_verify 执行失败: %s", e)
                    return None, None
                label = "dshow:%d" % idx
                logger.info("[schedule] DSHOW idx=%d 校验通过: std=%.1f mean=%.1f shape=%s",
                            idx, fstd, fmean, frame.shape)
                return cap, label
            elif source.get("kind") == "rtsp":
                url = str(source.get("url", ""))
                if not url:
                    return None, None
                # TCP 预检防黑洞地址卡死
                try:
                    from urllib.parse import urlparse
                    parsed = urlparse(url)
                    host = parsed.hostname
                    port = parsed.port or 554
                    import socket as _sock
                    _s = _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM)
                    _s.settimeout(1.0)
                    _tcp_ok = _s.connect_ex((host, port)) == 0
                    _s.close()
                    if not _tcp_ok:
                        logger.warning("[schedule] RTSP %s:%d TCP 不可达 — 放弃建连", host, port)
                        return None, None
                except Exception as e:
                    logger.warning("[schedule] RTSP TCP 预检异常: %s", str(e)[:80])
                    return None, None
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
                if not cap.isOpened():
                    try: cap.release()
                    except Exception as e:
                        logger.warning("_open_source_with_verify 执行失败: %s", e)
                    return None, None
                for _ in range(5):
                    cap.read()
                ok, frame = cap.read()
                if not ok or frame is None:
                    try: cap.release()
                    except Exception as e:
                        logger.warning("_open_source_with_verify 执行失败: %s", e)
                    return None, None
                fstd = float(frame.std()) if frame.size else 0.0
                fmean = float(frame.mean()) if frame.size else 0.0
                if fstd < black_std:
                    logger.warning("[schedule] RTSP 首帧黑(std=%.1f<%.1f mean=%.1f) — 校验失败",
                                   fstd, black_std, fmean)
                    try: cap.release()
                    except Exception as e:
                        logger.warning("_open_source_with_verify 执行失败: %s", e)
                    return None, None
                label = "rtsp"
                logger.info("[schedule] RTSP 校验通过: std=%.1f mean=%.1f shape=%s",
                            fstd, fmean, frame.shape)
                return cap, label
            else:
                logger.warning("[schedule] 未知源类型: %s", source.get("kind"))
                return None, None
        except Exception as e:
            logger.warning("[schedule] 打开源异常: %s", str(e)[:100])
            return None, None

    def _check_schedule_switch(self, camera_idx: int = 0):
        """巡检：检查时间窗是否变化，若变化则切换采集源。"""
        if not self._schedule_enabled:
            return
        now = time.time()
        if now - self._schedule_last_check < self._schedule_patrol_interval:
            return
        self._schedule_last_check = now
        current_window = self._get_time_window()
        if current_window == self._schedule_window:
            return  # 同段内不动作
        # 跨边界，执行切换
        old_window = self._schedule_window
        old_label = self._camera_source_label
        new_source = self._schedule_day_source if current_window == "day" else self._schedule_night_source
        logger.info("[schedule] 时段切换: %s → %s, 准备切换源 %s → %s",
                    old_window, current_window, old_label, new_source)
        # 先关后开：释放旧句柄
        old_cap = self._caps.get(camera_idx)
        if old_cap is not None:
            try:
                old_cap.release()
                logger.info("[schedule] 已释放旧句柄 %s", old_label)
            except Exception as e:
                logger.warning("[schedule] 释放旧句柄异常: %s", str(e)[:60])
            self._caps[camera_idx] = None
        # 打开新源并校验
        new_cap, new_label = self._open_source_with_verify(new_source, camera_idx)
        if new_cap is not None:
            self._caps[camera_idx] = new_cap
            self._camera_source_label = new_label
            self._camera_degraded = False
            self._frame_count = 0  # 重置计数，与新句柄状态一致
            self._schedule_window = current_window
            # [2026-11-10] 换源成功后重置重开计时，避免刚换完就被 P490 立刻释放重开
            self._last_reopen_time[camera_idx] = time.time()
            logger.info("[schedule] 切换成功: from=%s to=%s period=%s — frames 已重置，开始新计数",
                        old_label, new_label, current_window)
        else:
            # 新源不可达
            logger.warning("[schedule] 新源 %s 不可达 — 按 fail_policy=%s 处理",
                           new_source, self._schedule_fail_policy)
            if self._schedule_fail_policy == "degraded":
                # 停止出帧，不回落 dshow 冒充夜间源
                self._camera_degraded = True
                self._caps[camera_idx] = None
                self._camera_source_label = "degraded"
                self._schedule_window = current_window
                logger.warning("[schedule] 状态=degraded: 夜间源不可达，停止出帧（不静默回落 dshow）")
            else:
                # 其他策略（保留原句柄，理论上不应走到这里——旧句柄已 release）
                logger.warning("[schedule] fail_policy=%s 未实现，保持降级状态", self._schedule_fail_policy)
                self._camera_degraded = True

    def _capture_real(self, camera_idx: int = 0) -> bool:
        # [2026-11-10] 降级状态：夜间源不可达时停止出帧，不静默回落
        if getattr(self, '_camera_degraded', False):
            return False
        cap = self._caps.get(camera_idx)
        if cap is None or not cap.isOpened():
            if not hasattr(self, '_cap_checked') or not self._cap_checked:
                logger.warning("[HardwarePool] 摄像头%d 未打开，无法采集", camera_idx)
                self._cap_checked = True
            return False
        ret, frame = cap.read()
        if not ret or frame is None:
            self._capture_errors += 1
            if self._capture_errors <= 3:
                logger.warning("[HardwarePool] 摄像头%d 帧读取失败 (error=%d)",
                               camera_idx, self._capture_errors)
            return False

        # [P512-HUD] 黑帧检测：部分 UVC 摄像头（如 XiaoMi WebCam）在 DirectShow
        # 路径下驱动兼容缺陷导致持续黑帧（实测均值~5/255、std~3，MF/相机 App 正常）。
        # 黑帧若照常 push，会污染视觉训练（P277 真实优先吃到黑帧分布）与 HUD 画面。
        # 策略：std 低于阈值视为黑帧 → 跳过推送、计数并诚实告警（前 3 次），
        # 由上层（HUD/装配）走诚实降级；阈值走配置（camera.black_frame_std）。
        try:
            _black_std = float(configuration_get(
                'camera', 'black_frame_std', default=6.0))
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_capture_real 执行失败: %s", e)
            _black_std = 6.0
        _std = float(frame.std()) if frame.size else 0.0
        if _std < _black_std:
            if not hasattr(self, '_black_frame_count'):
                self._black_frame_count = 0
            self._black_frame_count += 1
            if self._black_frame_count <= 3:
                logger.warning(
                    "[HardwarePool] 摄像头%d DShow 输出黑帧(std=%.1f<%.1f) — 驱动兼容问题，"
                    "已跳过推送（MF/相机App正常；可接入 DShow 兼容摄像头或换采集路径）",
                    camera_idx, _std, _black_std)
            return False

        try:
            frame = cv2.resize(frame, (self._width, self._height))
        except Exception as e:
            logger.warning("[HardwarePool] 帧缩放失败: %s", e)
            return False

        self._frame_count += 1
        if self._frame_count <= 3:
            logger.info("[HardwarePool] 首帧推送 cam%d (count=%d)", camera_idx, self._frame_count)

        # [P0-1] topic 按路分流（第0路默认 camera/rgb, 其他 camera/rgb/{idx}）
        topic = self._camera_topics.get(camera_idx, f"camera/rgb/{camera_idx}")
        self._pool.push(topic, frame,
                         source=f"hardware-pool-cam{camera_idx}",
                         sensor_type=SensorType.CAMERA_RGB)

        # [路由修复] 遗留 camera/rgb 通道镜像：既有消费者（camera_eye/P563、coordinator、
        # physical trainer、perception adapter 等）只订阅/读取 camera/rgb，而非 0 路物理相机
        # 默认进 camera/rgb/{idx} 会被路由隔离。把首个成功出帧的物理相机镜像到 camera/rgb，
        # 同一真实帧、source 仍标 hardware-pool-cam{idx}，不合成、不回放。
        # 回退: 删除本块即恢复“非 0 路只进 camera/rgb/{idx}”原行为。
        try:
            _legacy_mirror = bool(configuration_get("camera", "legacy_primary_mirror", default=True))
        except Exception:
            _legacy_mirror = True
        if _legacy_mirror and topic != "camera/rgb":
            if self._legacy_rgb_idx is None:
                self._legacy_rgb_idx = camera_idx
            if self._legacy_rgb_idx == camera_idx:
                self._pool.push("camera/rgb", frame,
                                 source=f"hardware-pool-cam{camera_idx}",
                                 sensor_type=SensorType.CAMERA_RGB)

        # 兼容旧 topic camera/rgb_bgr（仅第0路, 既有消费者 CameraEye/PerceptionBridge 订阅）
        if camera_idx == 0:
            self._pool.push("camera/rgb_bgr", frame,
                             source=f"hardware-pool-cam{camera_idx}",
                             sensor_type=SensorType.CAMERA_RGB)
        return True

    def _capture_virtual(self, camera_idx: int = 0):
        """[禁假] 已禁用（不再被调用——禁假）：虚拟摄像头帧是随机噪声冒充视觉输入。
        无真实摄像头 → 不产假帧（感知降级为无视觉）。保留定义防外部引用断裂。"""
        raise RuntimeError("[禁假] 虚拟摄像头帧已禁用——无真实摄像头则不产假视觉")

    def _capture_imu_virtual(self):
        """[禁假] 已禁用（不再被调用——禁假）：IMU 合成数据（随机 accel/gyro）冒充真实运动传感。
        无真实 IMU → 不产假输入（get_latest 消费者已 None-safe：无输入→模态特征不写）。
        保留定义防外部引用断裂。"""
        raise RuntimeError("[禁假] 虚拟 IMU 帧已禁用——无真实 IMU 则不产假输入")

    def _capture_audio_virtual(self):
        """[P865+] 已禁用（不再被调用——禁假）：虚拟音频会污染 audio/raw 使感知产生
        假阳性（speech 判定）。真实音频由 WorkerAudioPump 注入。保留定义防外部引用断裂。"""
        raise RuntimeError("[P865+] 虚拟音频已禁用——真实音频由 WorkerAudioPump 注入")

    def _capture_audio_real(self) -> bool:
        """[P865+] 主进程真实麦克风采集已禁用——P608/P610 主进程开 sounddevice 流
        触发 0xc06d007f 崩溃。真实音频统一由 WorkerAudioPump（worker 子进程录音→推池）
        注入 audio/raw。本方法恒返回 False（不再尝试开流——避免进程级崩溃）。"""
        return False

    def _capture_touch_virtual(self):
        """[禁假] 已禁用（不再被调用——禁假）：合成触摸坐标/压感图/屏幕捕获均冒充真实输入。
        无真实触摸屏/屏幕捕获 → 不产假输入（get_latest 消费者已 None-safe）。
        保留定义防外部引用断裂。"""
        raise RuntimeError("[禁假] 虚拟触摸/屏幕合成帧已禁用——无真实输入则不产假")

    @property
    def is_virtual(self) -> bool:
        return self._virtual_mode

    @property
    def frame_count(self) -> int:
        return self._frame_count

    def get_status(self) -> Dict[str, Any]:
        return {
            "running": self._running,
            "virtual_mode": self._virtual_mode,
            "frame_count": self._frame_count,
            "capture_errors": self._capture_errors,
            "width": self._width,
            "height": self._height,
            "fps": self._fps,
            "camera_ids": list(self._camera_ids),
            "camera_topics": dict(self._camera_topics),
            "active_cameras": list(self._caps.keys()),
            "pool_stats": self._pool._stats if self._pool else {},
            "sensor_registry": self._registry_status() if hasattr(self, "_registry_status") else {},
        }

    def _registry_status(self) -> Dict[str, Any]:
        """[P45-P0] 采集器注册表状态（L13 审计）"""
        try:
            from common.L4_0_engines.hardware.unified.hardware.acquisition_registry import (
                registry_status)
            return registry_status(self)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_registry_status 执行失败: %s", e)
            return {}

    # ── [P0-3] 用途动态分配支持 ──

    def set_camera_topic(self, camera_idx: int, topic: str) -> bool:
        """将某路摄像头重映射到语义 topic（如 camera/screen、camera/space）

        由用途动态分配器调用; 后续采集线程按新 topic 推送。
        """
        with self._lock:
            if camera_idx not in self._caps:
                logger.warning("[HardwarePool] set_camera_topic: 摄像头%d 未打开, 忽略", camera_idx)
                return False
            self._camera_topics[camera_idx] = topic
            logger.info("[HardwarePool] 摄像头%d topic → %s", camera_idx, topic)
            return True

    def get_camera_topic_map(self) -> Dict[int, str]:
        """返回 idx → 语义 topic 映射（供桥接层聚合/激活报告）"""
        return dict(self._camera_topics)

def get_unified_hardware_pool():
    pool = UnifiedHardwarePool.get_instance()
    if not getattr(pool, '_initialized', False):
        # 摄像头驱动不稳定时，允许强制虚拟模式跳过物理设备探测
        if get_env_var("SKIP_HW_POOL"):
            pool._pool = UnifiedSensorPool.get_instance()
            pool._virtual_mode = True
            pool._initialized = True
            logger.info("[HardwarePool] 强制虚拟模式 (TIANDAO_SKIP_HW_POOL=1)")
            return pool
        camera_config = _query_device_manager()
        pool.initialize(camera_config=camera_config)
    if not getattr(pool, '_started', False) and not pool._running:
        pool.start()
    return pool


def _query_device_manager() -> Dict[str, Any]:
    """从 DeviceManager 获取最佳相机配置 (发现权 → 分配权 → 所有权)

    等待 DM 完成探测 (depth=0 并行), 超时后返回空配置由 HW Pool 自行决定。
    """
    import time as _time
    deadline = _time.time() + 5.0
    while _time.time() < deadline:
        try:
            dm = _get_device_manager_safe()
            if dm is not None and getattr(dm, '_ready', False):
                cfg = dm.get_best_camera_config()
                if cfg:
                    logger.info("[HardwarePool] 从 DeviceManager 获取配置: %s (%dx%d)",
                                cfg.get("device_id"), cfg.get("shape", (0, 0))[1],
                                cfg.get("shape", (0, 0))[0])
                    return cfg
        except Exception as e:
            logger.warning("_query_device_manager 执行失败: %s", e)
        _time.sleep(0.5)
    logger.info("[HardwarePool] DeviceManager 未就绪 (超时5s), 使用默认配置")
    return {}


def _get_device_manager_safe():
    """安全获取已注册的 DeviceManager 单例, 不触发 import"""
    import sys
    pdt_mod = sys.modules.get('common.L5_0_core.manager.device')
    if pdt_mod is None:
        return None
    dm = getattr(pdt_mod, '_device_manager', None)
    if dm is not None:
        return dm
    return getattr(pdt_mod, 'get_device_manager', lambda: None)()
