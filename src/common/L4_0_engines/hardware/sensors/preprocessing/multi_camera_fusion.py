# -*- coding: utf-8 -*-
"""
多摄像头帧聚合器 — 多路统筹统一处理（P502-v10i 多摄像头统筹）
============================================================

订阅多路摄像头 topic（camera/rgb/{idx}），按时间窗口对齐各路最新帧，
聚合为统一帧包推送 camera/rgb/merged——归一化与并发统一处理。

设计约束（项目规则）:
  - 复用 SensorPool 订阅机制（不建独立模块——本组件是预处理域扩展组件）
  - 纯 Python 聚合（不碰摄像头 native——无并发崩溃面，与摄像头锁正交）
  - 配置驱动（sync_window_ms / min_quality / output_topic 全部可配）
  - 帧数据复用 push 预处理管线标准化结果（float32 [0,1] CHW + quality_score）

并发模型:
  N 路采集线程并行（native 读帧）→ 本聚合器回调内锁串行聚合（最新帧策略，
  窗口过滤，不插值——实时系统低开销）→ 统一推送 merged → 消费端统一消费。

归一化统一协议（聚合帧包）:
  {"sync_ts": float秒, "frames": {idx: {"data": ndarray, "ts": float秒,
  "quality": float}}} —— 每路帧已统一分辨率/float32[0,1]/CHW（pool 层完成）。
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Dict, List

from common.L4_0_engines.hardware.sensors.sensor.pool._types import (
    SensorFrame,
    SensorType,
)

_logger = logging.getLogger(__name__)


class MultiCameraFusion:
    """多摄像头帧聚合器（SensorPool 订阅者）。

    Args:
        pool: UnifiedSensorPool 实例（订阅/推送接口）。
        camera_ids: 参与聚合的摄像头 idx 列表（实际已打开的）。
        sync_window_ms: 同步窗口（毫秒）——各路最新帧与基准帧时间差在此窗口内才打包。
        output_topic: 聚合帧推送 topic（默认 camera/rgb/merged）。
        min_quality: 质量分阈值（复用 push 预处理质量门禁，低于则丢弃该路帧）。
        min_sources: 窗口内最少参与路数（默认 2——单路无聚合意义直接不推）。
    """

    def __init__(
        self,
        pool: Any,
        camera_ids: List[int],
        sync_window_ms: int = 50,
        output_topic: str = "camera/rgb/merged",
        min_quality: float = 0.6,
        min_sources: int = 2,
    ) -> None:
        self._pool = pool
        self._camera_ids = list(camera_ids)
        self._sync_window_s = float(sync_window_ms) / 1000.0
        self._output_topic = output_topic
        self._min_quality = min_quality
        self._min_sources = max(2, int(min_sources))
        self._latest: Dict[int, tuple] = {}
        self._lock = threading.Lock()
        self._running = False
        self._stats: Dict[str, int] = {
            "frames": 0, "pushes": 0,
            "dropped_quality": 0, "dropped_unsync": 0,
        }

    # ── 生命周期 ──

    def start(self) -> None:
        """订阅各摄像头路 topic（camera/rgb/{idx}，第 0 路兼容 camera/rgb）。"""
        if self._running:
            return
        self._running = True
        for idx in self._camera_ids:
            topic = f"camera/rgb/{idx}" if idx != 0 else "camera/rgb"
            try:
                self._pool.subscribe(
                    topic, f"multi-cam-fusion-{idx}", self._make_callback(idx))
            except Exception as e:  # noqa: BLE001 — L8 订阅失败不阻断
                _logger.warning("[MultiCameraFusion] 订阅 %s 失败: %s", topic, e)
        _logger.info(
            "[MultiCameraFusion] 已订阅 %d 路摄像头 → 聚合推送 %s（窗口=%dms, 最低%02d路）",
            len(self._camera_ids), self._output_topic,
            int(self._sync_window_s * 1000), self._min_sources)

    def stop(self) -> None:
        """退订所有路并清空缓存。"""
        self._running = False
        try:
            for idx in self._camera_ids:
                topic = f"camera/rgb/{idx}" if idx != 0 else "camera/rgb"
                self._pool.unsubscribe(topic, f"multi-cam-fusion-{idx}")
        except Exception as e:  # noqa: BLE001
            _logger.warning("stop 执行失败: %s", e)
        with self._lock:
            self._latest.clear()

    # ── 内部 ──

    def _make_callback(self, idx: int) -> Callable[[SensorFrame], None]:
        def _cb(frame: SensorFrame) -> None:
            if not self._running:
                return
            # 复用 push 预处理质量门禁（preprocessing.quality_score）
            q = float(frame.metadata.get("preprocessing", {}).get(
                "quality_score", 1.0) or 1.0)
            if q < self._min_quality:
                with self._lock:
                    self._stats["dropped_quality"] += 1
                return
            with self._lock:
                self._latest[idx] = (frame.timestamp, frame.data, q)
                self._stats["frames"] += 1
                self._try_push_locked()
        return _cb

    def _try_push_locked(self) -> None:
        """窗口聚合（持锁调用）：以最新帧时间戳为基准，其余路在同步窗口内才打包。

        最新帧策略——不插值重采样（实时系统低开销）；质量已过滤。
        """
        if len(self._latest) < self._min_sources:
            return
        base_ts = max(ts for ts, _, _ in self._latest.values())
        bundle: Dict[str, Dict[str, Any]] = {}
        for idx, (ts, data, q) in self._latest.items():
            if abs(ts - base_ts) <= self._sync_window_s:
                bundle[str(idx)] = {"data": data, "ts": ts, "quality": q}
        if len(bundle) < self._min_sources:
            self._stats["dropped_unsync"] += 1
            return
        payload = {"sync_ts": base_ts, "frames": bundle}
        try:
            self._pool.push(
                self._output_topic, payload,
                source="multi-camera-fusion", sensor_type=SensorType.CAMERA_RGB)
            self._stats["pushes"] += 1
        except Exception as e:  # noqa: BLE001 — L8 推送失败降级
            _logger.debug("[MultiCameraFusion] 推送失败: %s", e)

    # ── 观测 ──

    def get_stats(self) -> Dict[str, Any]:
        """聚合统计（帧数/推送数/丢弃数）。"""
        with self._lock:
            return {
                "camera_count": len(self._camera_ids),
                "active_sources": len(self._latest),
                **dict(self._stats),
            }


__all__ = ["MultiCameraFusion"]
