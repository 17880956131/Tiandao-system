# -*- coding: utf-8 -*-
"""P83 — 摄像头真实视频流接入：传感器池真实帧 → 持续视频理解 → 意识空间

用户诉求（2026-08-11）：
  "接入真实的视频流，把摄像头接进来"

回答：摄像头真实帧流持续喂入 ContinuousVideoUnderstanding
（CNN mobilenet_v2 + 光流 + LSTM + 希尔伯特意识空间），模型真实"看"物理世界：
- 后台采集线程从传感器池 camera/rgb（UnifiedHardwarePool 物理采集）取真实帧，
  兜底 get_real_sensory("vision")（_SensorBridge 摄像头句柄保持打开，不释放）；
- 复用 VideoKnowledgeChannel.feed_camera_frame（复用管道，零重造）逐帧理解，
  产出运动强度/时序/意识空间概念，供 HUD/魂感知 + L13 报告。

硬约束：
- L8 优雅降级：无摄像头/管道不可用 → 状态标记降级，不 crash，其他通路不受影响；
- 配置驱动：camera_video_stream.yaml（enabled/interval_s/camera_topic）；
- 摄像头资源不释放（持续采集，只读池子不新建句柄）；
- L10 诚实：真实帧带 source=physical 标注；帧无效/无摄像头时如实降级；
- 复用不重造：管道/摘要/概念读取全部走 VideoKnowledgeChannel。
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, Optional

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("CameraVideoStream")

try:
    import yaml  # 配置驱动（L8：缺 yaml 用缺省）
except Exception as e:  # noqa: BLE001
    logger.warning("camera_video_stream 执行失败: %s", e)
    yaml = None

_DEFAULT_TOPIC = "camera/rgb"


def _load_config() -> Dict[str, Any]:
    try:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
        path = os.path.join(root, "configs", "camera_video_stream.yaml")
        # P327: 优先走配置路由（配置文件已迁移到 configs/cognitive/）；
        # 路由不可用时降级为根目录默认路径（L8 自护，不崩）。
        try:
            from common.L3_0_base.config.config_router import (
                get_config_path as _get_cfg,
            )
            _routed = _get_cfg("camera_video_stream", required=False)
            if _routed:
                path = _routed
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
            logger.debug("_load_config 执行失败: %s", e)
        if os.path.exists(path) and yaml is not None:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("camera_video_stream", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("摄像头视频理解配置加载失败(用缺省): %s", e)
    return {}


class CameraVideoStream(BaseSingleton):
    """摄像头真实视频流 → ContinuousVideoUnderstanding 持续理解"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = bool(cfg.get("enabled", True))
        self.interval_s = float(cfg.get("interval_s", 0.5))
        self.camera_topic = str(cfg.get("camera_topic", _DEFAULT_TOPIC))
        self._channel: Any = None
        self._pool: Any = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._frame_source: str = ""
        self._stats: Dict[str, Any] = {
            "frames": 0, "ok_frames": 0, "degraded": 0, "last_error": None}
        # 动态激活：视频理解管道可用才启动（L8 懒加载）
        try:
            from common.L4_0_engines.cognitive.video_knowledge import (
                VideoKnowledgeChannel)
            self._channel = VideoKnowledgeChannel.get_instance()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("摄像头视频理解通道不可用(降级): %s", e)
            self._channel = None
        self._init_pool()
        if self.ok and self._channel is not None and getattr(
                self._channel, "_pipeline", None) is not None:
            self.start()
            logger.info("摄像头视频理解激活: topic=%s interval=%.1fs",
                        self.camera_topic, self.interval_s)
        else:
            self.ok = False
            logger.warning("摄像头视频理解未激活（管道不可用/配置关闭），如实降级")

    def _init_pool(self) -> None:
        """连接统一传感器池（UnifiedHardwarePool 物理帧所在）"""
        try:
            from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
                UnifiedSensorPool)
            self._pool = UnifiedSensorPool.get_instance()
        except Exception as e:  # noqa: BLE001 — L8
            self._pool = None
            logger.debug("传感器池不可用(兜底 sensory_bridge): %s", str(e)[:80])

    # ── 生命周期 ──

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._collect_loop,
                                        daemon=True, name="camera-video-stream")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None

    # ── 采集循环 ──

    def _collect_loop(self) -> None:
        while self._running:
            try:
                frame = self._next_frame()
                if frame is None:
                    self._stats["degraded"] += 1
                    time.sleep(self.interval_s)
                    continue
                self._stats["frames"] += 1
                state = self._channel.feed_camera_frame(frame)
                if state is not None:
                    self._stats["ok_frames"] += 1
            except Exception as e:  # noqa: BLE001 — L8 单帧失败不阻塞循环
                self._stats["degraded"] += 1
                self._stats["last_error"] = str(e)[:120]
            time.sleep(self.interval_s)

    def _next_frame(self) -> Any:
        """取一帧：传感器池 camera/rgb（物理帧优先）→ sensory_bridge 兜底"""
        if self._pool is not None:
            try:
                f = self._pool.get_latest(self.camera_topic)
                if f is not None and getattr(f, "data", None) is not None:
                    src = getattr(f, "source", "") or ""
                    self._frame_source = f"pool:{src}" if src else "pool"
                    return f.data
            except Exception as e:  # noqa: BLE001
                logger.warning("_next_frame 执行失败: %s", e)
        try:
            from whole_brain.sensory_bridge import get_real_sensory
            frame = get_real_sensory("vision")
            if frame is not None:
                self._frame_source = "sensory_bridge"
                return frame
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["last_error"] = str(e)[:120]
        return None

    # ── 状态 / 报告 ──

    def get_status(self) -> Dict[str, Any]:
        cam = {}
        if self._channel is not None:
            try:
                cam = self._channel.get_camera_status() or {}
            except Exception as e:  # noqa: BLE001
                logger.warning("get_status 执行失败: %s", e)
                cam = {}
        return {
            "ok": self.ok and self._stats["ok_frames"] > 0,
            "topic": self.camera_topic,
            "frame_source": self._frame_source,
            "running": self._running,
            "stats": dict(self._stats),
            "camera": cam,
        }

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "CameraVideoStream (P83 摄像头真实视频流接入)",
            "activation": {
                "ok": self.ok,
                "error": (self._stats.get("last_error")
                          if not self._stats["ok_frames"] else None),
            },
            "config": {
                "enabled": self.ok, "interval_s": self.interval_s,
                "camera_topic": self.camera_topic,
            },
            "status": self.get_status(),
        }


__all__ = ["CameraVideoStream"]
