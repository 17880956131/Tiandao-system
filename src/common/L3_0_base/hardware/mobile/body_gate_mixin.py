# -*- coding: utf-8 -*-
"""P196 BodyGateMixin — 身体传感器门控与状态消费者

按P168 Mixin扩展模式，为MobileBodyAPI补充三个核心接口：

  1. register_world_consumer(cb) — 注册世界状态消费者（感知→认知接线）
  2. set_sensor_gate(...)        — 传感器门控（认知调度器模式切换时调整，
                                    低功耗模式关摄像头/降采样，省电核心）
  3. capture_world_state()       — 采集当前世界状态（通讯上报/任务回传用）

依赖：MobileBodyAPI的_world_state/_running/_last_sensor_update。
创建：2026-09-07
"""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional

from .body_states import WorldState

_logger = logging.getLogger(__name__)


class BodyGateMixin:
    """身体门控与消费者Mixin（接入MobileBodyAPI）"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._world_consumers: List[Callable[[WorldState], None]] = []
        # 传感器门控状态（默认全开）
        self._gate = {"camera": True, "microphone": True,
                      "imu": True, "gps": True}

    # ── 世界状态消费者 ──

    def register_world_consumer(
        self, callback: Callable[[WorldState], None]) -> None:
        """注册世界状态消费者（每次采集后调用，感知→认知接线）"""
        if callback not in self._world_consumers:
            self._world_consumers.append(callback)

    def _notify_world_consumers(self, ws: WorldState) -> None:
        """通知所有消费者（新世界状态）"""
        for cb in self._world_consumers:
            try:
                cb(ws)
            except Exception as exc:
                _logger.debug("世界状态消费者异常: %s", exc)

    # ── 传感器门控（省电） ──

    def set_sensor_gate(self, camera: Optional[bool] = None,
                        microphone: Optional[bool] = None,
                        imu: Optional[bool] = None,
                        gps: Optional[bool] = None) -> None:
        """设置传感器门控开关（认知调度器模式切换时调用）

        Args:
            camera: 是否启用摄像头采集
            microphone: 是否启用麦克风采集
            imu: 是否启用IMU采集
            gps: 是否启用GPS采集
        """
        if camera is not None:
            self._gate["camera"] = camera
        if microphone is not None:
            self._gate["microphone"] = microphone
        if imu is not None:
            self._gate["imu"] = imu
        if gps is not None:
            self._gate["gps"] = gps
        _logger.info("传感器门控: %s", self._gate)

    def get_sensor_gate(self) -> Dict[str, bool]:
        """当前门控状态"""
        return dict(self._gate)

    def is_sensor_enabled(self, name: str) -> bool:
        """指定传感器是否启用（采集前检查）"""
        return self._gate.get(name, True)

    # ── 世界状态采集 ──

    def capture_world_state(self) -> WorldState:
        """采集当前世界状态（带门控过滤）并通知消费者

        Returns:
            最新WorldState（供通讯上报/任务回传）
        """
        if self._running:
            self.update()
        ws = self._world_state
        # 门控过滤：未启用的传感器数据清零（省电+隐私）
        if not self._gate["camera"]:
            try:
                ws.sensor.camera_frame = b""
            except Exception as e:
                _logger.debug("capture_world_state 操作失败: %s", e)
        if not self._gate["microphone"]:
            try:
                ws.sensor.microphone_audio = b""
            except Exception as e:
                _logger.debug("capture_world_state 操作失败: %s", e)
        self._notify_world_consumers(ws)
        self._last_sensor_update = time.time()
        return ws
