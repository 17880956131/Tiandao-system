# -*- coding: utf-8 -*-
"""P195 手机具身智能 - Mobile Body API（具身身体接口）

这是五个核心接口的第一个：
  1. Mobile Body API    — 传感器采集 + 状态读取 + Action执行（本文件）
  2. Sensor State       — 五层状态数据结构（body_states.py）
  3. World State        — 统一状态容器（body_states.WorldState）
  4. Cognitive Matrix   — 认知意识矩阵（已有，天道核心）
  5. Action Interface   — 执行器接口（本文件中的ActionExecutor）

设计原则：
  - 平台无关的抽象基类，具体实现由平台层提供（Android/PC模拟）
  - 不直接操作认知模型，只负责"身体"层面：感知+状态+行动
  - 与认知调度器对接，根据调度器的模式配置调整传感器采样率
  - 所有方法有默认实现（返回空状态），缺失硬件时不报错
  - PC端有模拟实现，用于在笔记本上开发和测试完整闭环

创建：2026-09-07
"""
from __future__ import annotations
import time
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from common.L1_0_definitions.brand import get_logger
from .body_states import (
    ActionState, ActionStatus, CognitiveMode, DeviceState,
    EnvironmentState, IMUData, LocationData, OSState, SensorState,
    WorldState,
)
from .cognitive_scheduler import CognitiveScheduler, SensorEvent
from .body_gate_mixin import BodyGateMixin

_logger = get_logger("mobile_body_api")


# ═══════════════════════════════════════════════════════════════
# Action 执行器抽象接口
# ═══════════════════════════════════════════════════════════════
class ActionExecutor(ABC):
    """执行器抽象接口 — 对应人脑运动皮层/小脑

    平台相关实现：
      - Android: Accessibility Service 执行点击/滑动/输入
      - PC模拟: 打印日志，不实际执行
      - 机器人: 电机控制
    """

    @abstractmethod
    def tap(self, x: float, y: float) -> bool:
        """点击屏幕坐标（x,y为0-1比例）"""
        ...

    @abstractmethod
    def swipe(self, x1: float, y1: float, x2: float, y2: float,
              duration_ms: int = 300) -> bool:
        """滑动（坐标为0-1比例）"""
        ...

    @abstractmethod
    def input_text(self, text: str) -> bool:
        """输入文本"""
        ...

    @abstractmethod
    def press_key(self, key: str) -> bool:
        """按键（home/back/volume_up/volume_down/power等）"""
        ...

    @abstractmethod
    def open_app(self, package_name: str) -> bool:
        """打开应用"""
        ...

    @abstractmethod
    def vibrate(self, duration_ms: int = 100) -> bool:
        """震动反馈"""
        ...

    @abstractmethod
    def play_sound(self, audio_data: Any, sample_rate: int = 16000) -> bool:
        """播放声音（TTS输出）"""
        ...

    def execute_action(self, action_type: str, **kwargs) -> Tuple[bool, str]:
        """统一动作执行入口

        Args:
            action_type: 动作类型（tap/swipe/input_text/press_key/open_app/...）
            **kwargs: 动作参数

        Returns:
            (success, message)
        """
        try:
            if action_type == "tap":
                ok = self.tap(kwargs.get("x", 0.5), kwargs.get("y", 0.5))
                return ok, "tap executed" if ok else "tap failed"
            elif action_type == "swipe":
                ok = self.swipe(
                    kwargs.get("x1", 0.5), kwargs.get("y1", 0.3),
                    kwargs.get("x2", 0.5), kwargs.get("y2", 0.7),
                    kwargs.get("duration_ms", 300),
                )
                return ok, "swipe executed" if ok else "swipe failed"
            elif action_type == "input_text":
                ok = self.input_text(kwargs.get("text", ""))
                return ok, "input executed" if ok else "input failed"
            elif action_type == "press_key":
                ok = self.press_key(kwargs.get("key", "home"))
                return ok, "key pressed" if ok else "key failed"
            elif action_type == "open_app":
                ok = self.open_app(kwargs.get("package_name", ""))
                return ok, "app opened" if ok else "open failed"
            elif action_type == "vibrate":
                ok = self.vibrate(kwargs.get("duration_ms", 100))
                return ok, "vibrated" if ok else "vibrate failed"
            else:
                return False, f"unknown action_type: {action_type}"
        except Exception as e:
            _logger.error("Action execution failed: %s", e)
            return False, str(e)


# ═══════════════════════════════════════════════════════════════
# Mobile Body API 抽象基类
# ═══════════════════════════════════════════════════════════════
class MobileBodyAPI(BodyGateMixin, ABC):
    """Mobile Body API — 具身身体接口的抽象基类

    职责：
      1. 传感器采集（根据认知调度器的模式配置调整采样率）
      2. 设备状态读取（电量/温度/负载/网络/屏幕）
      3. 五层状态的统一采集和更新
      4. Action执行（委托给ActionExecutor）
      5. 事件检测（运动/音频/视觉变化等），触发认知调度器
      [P196] 6. 传感器门控（省电）+ 世界状态消费者（感知→认知接线）

    不直接操作认知模型，只负责"身体"层面。
    认知模型从WorldState读取数据，处理后通过ActionExecutor执行。
    """

    def __init__(
        self,
        scheduler: Optional[CognitiveScheduler] = None,
        action_executor: Optional[ActionExecutor] = None,
    ):
        super().__init__()
        self._scheduler = scheduler or CognitiveScheduler()
        self._action_executor = action_executor
        self._world_state = WorldState()
        self._event_callbacks: List[Callable[[SensorEvent, Dict[str, Any]], None]] = []
        self._running = False
        self._last_sensor_update = 0.0

        _logger.info("MobileBodyAPI initialized, mode=%s",
                     self._scheduler.current_mode.value)

    # ── 公共接口 ──

    @property
    def world_state(self) -> WorldState:
        return self._world_state

    @property
    def scheduler(self) -> CognitiveScheduler:
        return self._scheduler

    @property
    def is_running(self) -> bool:
        return self._running

    def register_event_callback(
        self, callback: Callable[[SensorEvent, Dict[str, Any]], None]
    ):
        """注册事件回调（认知模型可以订阅传感器事件）"""
        self._event_callbacks.append(callback)

    def update(self) -> WorldState:
        """更新一次世界状态（采集传感器+读取设备状态+检测事件）

        调用频率由认知调度器决定：
          - 低功耗模式：1-5Hz
          - 正常模式：10-20Hz
          - 活跃模式：30Hz+
        """
        now = time.time()
        config = self._scheduler.current_config

        # 采集传感器（根据模式配置）
        if "imu" in self._scheduler.active_sensors:
            self._update_imu()
        if "microphone" in self._scheduler.active_sensors:
            self._update_microphone()
        if "camera" in self._scheduler.active_sensors:
            self._update_camera()
        if "gps" in self._scheduler.active_sensors:
            self._update_location()
        self._update_environment_sensors()

        # 读取设备状态
        self._update_device_state()

        # 读取OS状态（如果有权限）
        self._update_os_state()

        # 检测事件
        self._detect_events()

        # 调度器定期检查
        scheduler_decision = self._scheduler.tick(self._world_state)
        if scheduler_decision.get("alert"):
            _logger.warning("Scheduler alert: %s", scheduler_decision["alert"])

        # 更新时间戳
        self._world_state.update_timestamp()
        self._last_sensor_update = now

        return self._world_state

    def execute_action(self, action_type: str, **kwargs) -> Tuple[bool, str]:
        """执行一个动作，并更新ActionState"""
        if not self._action_executor:
            _logger.warning("No action executor, action skipped: %s", action_type)
            return False, "no action executor"

        # 记录动作开始
        self._world_state.action.record_action(
            action=action_type,
            action_type=action_type,
            target=kwargs.get("package_name") or kwargs.get("text") or "",
        )
        self._world_state.action.action_status = ActionStatus.EXECUTING.value
        self._world_state.action.action_progress = 0.3

        # 执行
        success, message = self._action_executor.execute_action(action_type, **kwargs)

        # 更新动作结果
        self._world_state.action.action_progress = 1.0
        self._world_state.action.action_status = (
            ActionStatus.COMPLETED.value if success else ActionStatus.FAILED.value
        )
        self._world_state.action.actual_result = message
        self._world_state.action.result_feedback = 1.0 if success else -1.0

        return success, message

    def start(self):
        """启动Body（平台相关实现可能启动后台采集线程）"""
        self._running = True
        _logger.info("MobileBodyAPI started")

    def stop(self):
        """停止Body"""
        self._running = False
        _logger.info("MobileBodyAPI stopped")

    # ── 抽象方法（平台相关实现） ──

    @abstractmethod
    def _update_imu(self):
        """更新IMU数据（加速度/陀螺仪/磁力计）"""
        ...

    @abstractmethod
    def _update_microphone(self):
        """更新麦克风音频数据"""
        ...

    @abstractmethod
    def _update_camera(self):
        """更新摄像头帧"""
        ...

    @abstractmethod
    def _update_location(self):
        """更新位置数据"""
        ...

    @abstractmethod
    def _update_environment_sensors(self):
        """更新环境传感器（光线/距离/气压/湿度）"""
        ...

    @abstractmethod
    def _update_device_state(self):
        """更新设备状态（电量/温度/负载/网络/屏幕）"""
        ...

    @abstractmethod
    def _update_os_state(self):
        """更新OS状态（当前App/通知/剪贴板）"""
        ...

    # ── 内部方法 ──

    def _detect_events(self):
        """检测传感器事件，触发调度器和回调"""
        events_to_emit: List[Tuple[SensorEvent, Dict[str, Any]]] = []

        # 运动事件检测
        imu = self._world_state.sensor.imu
        if imu:
            accel_mag = (imu.acceleration[0]**2
                         + imu.acceleration[1]**2
                         + imu.acceleration[2]**2) ** 0.5
            # 减去重力（约9.8），得到运动加速度
            motion_mag = abs(accel_mag - 9.8)
            if motion_mag > 1.5:
                events_to_emit.append((
                    SensorEvent.MOTION,
                    {"acceleration_magnitude": motion_mag, "raw_magnitude": accel_mag},
                ))

        # 音频事件检测
        audio = self._world_state.sensor.microphone_audio
        if audio is not None:
            try:
                import numpy as np
                rms = float(np.sqrt(np.mean(np.array(audio) ** 2)))
                if rms > 0.01:
                    events_to_emit.append((
                        SensorEvent.AUDIO,
                        {"rms_energy": rms},
                    ))
            except Exception as e:
                _logger.debug("_detect_events 操作失败: %s", e)

        # 屏幕状态变化
        device = self._world_state.device
        if device.screen_on and not hasattr(self, "_prev_screen_on"):
            self._prev_screen_on = False
        if device.screen_on != getattr(self, "_prev_screen_on", False):
            if device.screen_on:
                events_to_emit.append((SensorEvent.SCREEN_ON, {}))
            else:
                events_to_emit.append((SensorEvent.SCREEN_OFF, {}))
            self._prev_screen_on = device.screen_on

        # 充电状态变化
        is_charging = device.power_source != "battery"
        if is_charging != getattr(self, "_prev_charging", False):
            if is_charging:
                events_to_emit.append((SensorEvent.CHARGING_START, {}))
            else:
                events_to_emit.append((SensorEvent.CHARGING_STOP, {}))
            self._prev_charging = is_charging

        # 低电量/过热
        if device.battery_level < 0.2 and device.power_source == "battery":
            events_to_emit.append((SensorEvent.LOW_BATTERY, {"level": device.battery_level}))
        if device.temperature > 45.0:
            events_to_emit.append((SensorEvent.OVERHEATING, {"temperature": device.temperature}))

        # 通知事件
        if self._world_state.os.notification_count > getattr(self, "_prev_notif_count", 0):
            events_to_emit.append((
                SensorEvent.NOTIFICATION,
                {"count": self._world_state.os.notification_count},
            ))
        self._prev_notif_count = self._world_state.os.notification_count

        # 触发调度器和回调
        for event, data in events_to_emit:
            decision = self._scheduler.on_sensor_event(event, self._world_state, data)
            if decision.get("mode_changed"):
                _logger.info(
                    "Mode changed to %s due to event %s",
                    decision["new_mode"].value, event.value,
                )
            for callback in self._event_callbacks:
                try:
                    callback(event, data)
                except Exception as e:
                    _logger.error("Event callback failed: %s", e)


# ═══════════════════════════════════════════════════════════════
# PC端模拟实现（用于在笔记本上开发测试）
# ═══════════════════════════════════════════════════════════════
class PCMockActionExecutor(ActionExecutor):
    """PC端模拟执行器 — 只打印日志，不实际执行"""

    def tap(self, x: float, y: float) -> bool:
        _logger.info("[MOCK] tap at (%.2f, %.2f)", x, y)
        return True

    def swipe(self, x1, y1, x2, y2, duration_ms=300) -> bool:
        _logger.info("[MOCK] swipe (%.2f,%.2f)->(%.2f,%.2f) %dms",
                     x1, y1, x2, y2, duration_ms)
        return True

    def input_text(self, text: str) -> bool:
        _logger.info("[MOCK] input_text: %s", text[:50])
        return True

    def press_key(self, key: str) -> bool:
        _logger.info("[MOCK] press_key: %s", key)
        return True

    def open_app(self, package_name: str) -> bool:
        _logger.info("[MOCK] open_app: %s", package_name)
        return True

    def vibrate(self, duration_ms: int = 100) -> bool:
        _logger.info("[MOCK] vibrate: %dms", duration_ms)
        return True

    def play_sound(self, audio_data: Any, sample_rate: int = 16000) -> bool:
        _logger.info("[MOCK] play_sound: %d samples @ %dHz",
                     len(audio_data) if hasattr(audio_data, '__len__') else 0, sample_rate)
        return True


class PCMockMobileBody(MobileBodyAPI):
    """PC端模拟Body — 使用笔记本的摄像头/麦克风模拟手机传感器

    用于在笔记本上开发和测试完整的具身认知闭环。
    实际部署到Android时，替换为AndroidNativeMobileBody。
    """

    def __init__(self, scheduler: Optional[CognitiveScheduler] = None):
        super().__init__(
            scheduler=scheduler,
            action_executor=PCMockActionExecutor(),
        )
        self._cap = None
        self._audio_stream = None
        self._prev_accel = (0.0, 0.0, 9.8)  # 模拟静止时的重力

    def _update_imu(self):
        # PC没有IMU，模拟静止状态（只有重力）
        self._world_state.sensor.imu = IMUData(
            acceleration=(0.0, 0.0, 9.8),
            gyroscope=(0.0, 0.0, 0.0),
            magnetometer=(0.0, 0.0, 0.0),
            orientation=(0.0, 0.0, 0.0),
        )

    def _update_microphone(self):
        # PC端尝试用sounddevice采集（与P193验证相同的方式）
        try:
            import sounddevice as sd
            audio = sd.rec(int(0.5 * 16000), samplerate=16000, channels=1, dtype='float32')
            sd.wait()
            self._world_state.sensor.microphone_audio = audio.flatten()
            self._world_state.sensor.audio_sample_rate = 16000
        except Exception as e:
            _logger.debug("Microphone capture failed: %s", e)

    def _update_camera(self):
        # PC端用OpenCV采集（与P192验证相同的方式）
        try:
            if self._cap is None:
                import cv2
                self._cap = cv2.VideoCapture(1)
                if not self._cap.isOpened():
                    self._cap = cv2.VideoCapture(0)
            ret, frame = self._cap.read()
            if ret:
                import cv2
                frame = cv2.resize(frame, (160, 120))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self._world_state.sensor.camera_frame = frame
                self._world_state.sensor.camera_resolution = (160, 120)
        except Exception as e:
            _logger.debug("Camera capture failed: %s", e)

    def _update_location(self):
        # PC没有GPS，模拟固定位置
        self._world_state.sensor.location = LocationData(
            latitude=0.0, longitude=0.0, altitude=0.0,
            accuracy=0.0, speed=0.0, bearing=0.0,
        )

    def _update_environment_sensors(self):
        # PC没有环境传感器，留空
        pass

    def _update_device_state(self):
        # PC端读取基本系统状态
        ds = self._world_state.device
        ds.battery_level = 1.0  # PC插电，满电
        ds.power_source = "ac"
        ds.screen_on = True
        ds.screen_orientation = "landscape"
        ds.network_type = "wifi"
        try:
            import psutil
            ds.cpu_load = psutil.cpu_percent(interval=0.1) / 100.0
            ds.memory_used_mb = psutil.virtual_memory().used / (1024 * 1024)
            ds.memory_total_mb = psutil.virtual_memory().total / (1024 * 1024)
            ds.memory_available_mb = psutil.virtual_memory().available / (1024 * 1024)
        except Exception as e:
            _logger.debug("_update_device_state 操作失败: %s", e)
        ds.cognitive_mode = self._scheduler.current_mode.value

    def _update_os_state(self):
        # PC端不读取OS状态（需要平台相关API）
        pass

    def stop(self):
        super().stop()
        if self._cap:
            self._cap.release()
            self._cap = None
