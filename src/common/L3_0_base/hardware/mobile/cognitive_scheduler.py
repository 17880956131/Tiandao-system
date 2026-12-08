# -*- coding: utf-8 -*-
"""P195 手机具身智能 - 认知调度器（Cognitive Scheduler）

对应人脑的：丘脑（感觉门控）+ 蓝斑（警觉调节）+ 网状激活系统（唤醒水平）

核心职责：
  1. 事件驱动的感知门控 — 决定哪些传感器数据需要处理，哪些可以忽略
  2. 认知模式切换 — 低功耗/正常/活跃/高负载四种模式
  3. 调用自适应维度层数扩展机制 — 根据模式切换模型维度/层数/量化精度
  4. 训练调度 — 决定什么时候训练、训练多久、用多少算力
  5. 功耗和温度监控 — 防止过热和过度耗电

设计原则：
  - 不直接操作模型，只输出"模式建议"和"感知门控信号"
  - 由Mobile Body API或认知引擎根据调度器的建议执行实际切换
  - 所有阈值可配置，不硬编码
  - 事件驱动，不轮询（由传感器事件触发调度器评估）

创建：2026-09-07
"""
from __future__ import annotations
import time
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set
from enum import Enum

from common.L1_0_definitions.brand import get_logger
from .body_states import (
    CognitiveMode, DeviceState, SensorState, WorldState,
)

_logger = get_logger("cognitive_scheduler")


# ═══════════════════════════════════════════════════════════════
# 事件类型
# ═══════════════════════════════════════════════════════════════
class SensorEvent(Enum):
    """传感器事件类型（触发调度器评估）"""
    MOTION = "motion"                    # 运动事件（加速度变化超阈值）
    AUDIO = "audio"                      # 音频事件（检测到声音/语音）
    VISUAL_MOTION = "visual_motion"      # 视觉运动（画面变化超阈值）
    TOUCH = "touch"                      # 触摸事件
    NOTIFICATION = "notification"        # 通知事件
    LOCATION_CHANGE = "location_change"  # 位置变化
    SCREEN_ON = "screen_on"              # 屏幕点亮
    SCREEN_OFF = "screen_off"            # 屏幕熄灭
    CHARGING_START = "charging_start"    # 开始充电
    CHARGING_STOP = "charging_stop"      # 停止充电
    OVERHEATING = "overheating"          # 过热警告
    LOW_BATTERY = "low_battery"          # 低电量警告
    USER_SPEECH = "user_speech"          # 用户说话（语音识别触发）
    ANOMALY = "anomaly"                  # 异常事件（任何传感器异常）


# ═══════════════════════════════════════════════════════════════
# 模式配置
# ═══════════════════════════════════════════════════════════════
@dataclass
class ModeConfig:
    """认知模式配置 — 每种模式对应的模型参数和感知策略"""
    mode: CognitiveMode
    d_model: int = 128
    num_layers: int = 1
    num_heads: int = 4
    quantization_bits: int = 8           # 推理时量化精度
    train_precision: str = "fp16"        # 训练时精度
    camera_enabled: bool = False
    camera_fps: float = 0.0
    microphone_enabled: bool = False
    microphone_sample_rate: int = 0
    imu_enabled: bool = True
    imu_sample_rate: int = 10             # Hz（低功耗时降低采样率）
    gps_enabled: bool = False
    cognitive_energy_target: float = 0.3  # 目标认知能量（0-1）
    max_train_steps_per_session: int = 0  # 每次最多训练步数（0=不训练）
    description: str = ""


# 四种模式的默认配置
DEFAULT_MODE_CONFIGS: Dict[CognitiveMode, ModeConfig] = {
    CognitiveMode.LOW_POWER: ModeConfig(
        mode=CognitiveMode.LOW_POWER,
        d_model=128, num_layers=1, num_heads=4,
        quantization_bits=8, train_precision="fp16",
        camera_enabled=False, camera_fps=0,
        microphone_enabled=True, microphone_sample_rate=8000,
        imu_enabled=True, imu_sample_rate=5,
        gps_enabled=False,
        cognitive_energy_target=0.2,
        max_train_steps_per_session=0,
        description="低功耗模式：仅IMU+低功耗麦克风监听，模型最小化，不训练",
    ),
    CognitiveMode.NORMAL: ModeConfig(
        mode=CognitiveMode.NORMAL,
        d_model=256, num_layers=2, num_heads=4,
        quantization_bits=8, train_precision="fp16",
        camera_enabled=True, camera_fps=5,
        microphone_enabled=True, microphone_sample_rate=16000,
        imu_enabled=True, imu_sample_rate=50,
        gps_enabled=False,
        cognitive_energy_target=0.5,
        max_train_steps_per_session=10,
        description="正常模式：摄像头低帧率+麦克风+IMU，模型中等，少量训练",
    ),
    CognitiveMode.ACTIVE: ModeConfig(
        mode=CognitiveMode.ACTIVE,
        d_model=512, num_layers=4, num_heads=8,
        quantization_bits=8, train_precision="fp16",
        camera_enabled=True, camera_fps=15,
        microphone_enabled=True, microphone_sample_rate=22050,
        imu_enabled=True, imu_sample_rate=100,
        gps_enabled=True,
        cognitive_energy_target=0.75,
        max_train_steps_per_session=50,
        description="活跃模式：全传感器+高采样率，模型较大，积极训练",
    ),
    CognitiveMode.HIGH_LOAD: ModeConfig(
        mode=CognitiveMode.HIGH_LOAD,
        d_model=512, num_layers=6, num_heads=8,
        quantization_bits=16, train_precision="fp32",
        camera_enabled=True, camera_fps=30,
        microphone_enabled=True, microphone_sample_rate=44100,
        imu_enabled=True, imu_sample_rate=200,
        gps_enabled=True,
        cognitive_energy_target=0.9,
        max_train_steps_per_session=100,
        description="高负载模式：临时提升维度/层数/精度，全功率运行（异常事件/紧急任务）",
    ),
}


# ═══════════════════════════════════════════════════════════════
# 调度阈值配置
# ═══════════════════════════════════════════════════════════════
@dataclass
class SchedulerThresholds:
    """调度器阈值配置 — 决定何时切换模式"""
    # 运动阈值（加速度变化量，m/s²）
    motion_wake_threshold: float = 1.5     # 超过此值触发从低功耗唤醒
    motion_active_threshold: float = 5.0   # 超过此值切换到活跃模式

    # 音频阈值（RMS能量）
    audio_wake_threshold: float = 0.01      # 超过此值触发音频唤醒
    audio_speech_threshold: float = 0.05    # 超过此值认为是语音

    # 温度阈值（℃）
    overheating_threshold: float = 45.0     # 超过此值触发过热保护
    thermal_throttle_threshold: float = 50.0  # 超过此值强制降频

    # 电量阈值（0-1）
    low_battery_threshold: float = 0.2      # 低于此值触发低电量
    critical_battery_threshold: float = 0.1  # 低于此值强制低功耗

    # 视觉运动阈值（帧间差异比例）
    visual_motion_threshold: float = 0.1    # 帧间差异超过10%触发视觉运动

    # 模式持续时间（秒）— 防止模式频繁切换
    min_mode_duration: float = 10.0         # 模式切换后至少保持10秒
    high_load_max_duration: float = 60.0    # 高负载模式最多持续60秒


# ═══════════════════════════════════════════════════════════════
# 认知调度器
# ═══════════════════════════════════════════════════════════════
class CognitiveScheduler:
    """认知调度器 — 手机具身智能的"丘脑+网状激活系统"

    职责：
      1. 接收传感器事件，评估是否需要切换认知模式
      2. 输出当前模式配置（维度/层数/量化精度/传感器开关）
      3. 监控功耗和温度，触发保护机制
      4. 决定训练时机（充电时/夜间/高负载后恢复时）
      5. 输出感知门控信号（哪些传感器数据需要传给认知模型）

    不直接操作模型，只输出建议和信号。
    """

    def __init__(
        self,
        mode_configs: Optional[Dict[CognitiveMode, ModeConfig]] = None,
        thresholds: Optional[SchedulerThresholds] = None,
        on_mode_change: Optional[Callable[[CognitiveMode, CognitiveMode], None]] = None,
    ):
        self._mode_configs = mode_configs or DEFAULT_MODE_CONFIGS
        self._thresholds = thresholds or SchedulerThresholds()
        self._on_mode_change = on_mode_change

        self._current_mode: CognitiveMode = CognitiveMode.LOW_POWER
        self._last_mode_change_time: float = 0.0
        self._high_load_start_time: float = 0.0
        self._last_event_time: float = 0.0
        self._event_history: List[Dict[str, Any]] = []

        # 感知门控 — 当前应该处理的传感器类型
        self._active_sensors: Set[str] = set()
        self._update_active_sensors()  # 初始化时设置初始活跃传感器

        # 训练窗口标志
        self._training_window_open: bool = False
        self._last_train_time: float = 0.0

        _logger.info(
            "CognitiveScheduler initialized, mode=%s",
            self._current_mode.value,
        )

    # ── 公共接口 ──

    @property
    def current_mode(self) -> CognitiveMode:
        return self._current_mode

    @property
    def current_config(self) -> ModeConfig:
        return self._mode_configs[self._current_mode]

    @property
    def active_sensors(self) -> Set[str]:
        return self._active_sensors

    @property
    def training_window_open(self) -> bool:
        return self._training_window_open

    def on_sensor_event(
        self,
        event: SensorEvent,
        world_state: WorldState,
        event_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """接收传感器事件，评估并可能切换模式

        Args:
            event: 传感器事件类型
            world_state: 当前世界状态（用于评估）
            event_data: 事件附加数据（如加速度值、音频能量等）

        Returns:
            调度决策字典：
              - mode_changed: bool
              - new_mode: CognitiveMode
              - config: ModeConfig
              - active_sensors: Set[str]
              - should_train: bool
              - alert: Optional[str]
        """
        now = time.time()
        self._last_event_time = now
        self._record_event(event, event_data)

        decision = {
            "mode_changed": False,
            "new_mode": self._current_mode,
            "config": self.current_config,
            "active_sensors": self._active_sensors,
            "should_train": False,
            "alert": None,
        }

        # 检查是否需要强制保护（过热/低电量）— CRITICAL时绕过min_duration
        protection_alert = self._check_protection(world_state.device)
        if protection_alert:
            decision["alert"] = protection_alert
            is_critical = ("CRITICAL" in protection_alert)
            if world_state.device.is_overheating() or is_critical:
                # 强制切换到低功耗，CRITICAL时绕过min_duration限制
                if is_critical:
                    self._last_mode_change_time = 0  # 重置，允许立即切换
                self._switch_mode(CognitiveMode.LOW_POWER, now, "critical_protection")
                decision["mode_changed"] = True
                decision["new_mode"] = self._current_mode
                decision["config"] = self.current_config
            return decision

        # 根据事件类型评估模式切换
        new_mode = self._evaluate_event(event, world_state, event_data)
        if new_mode != self._current_mode:
            if self._can_switch_mode(now):
                self._switch_mode(new_mode, now, f"event_{event.value}")
                decision["mode_changed"] = True
                decision["new_mode"] = self._current_mode
                decision["config"] = self.current_config
            else:
                _logger.debug(
                    "Mode switch suppressed (min duration), event=%s",
                    event.value,
                )

        # 高负载模式超时检查
        if self._current_mode == CognitiveMode.HIGH_LOAD:
            if now - self._high_load_start_time > self._thresholds.high_load_max_duration:
                self._switch_mode(CognitiveMode.ACTIVE, now, "high_load_timeout")
                decision["mode_changed"] = True
                decision["new_mode"] = self._current_mode
                decision["config"] = self.current_config

        # 更新感知门控
        self._update_active_sensors()
        decision["active_sensors"] = self._active_sensors

        # 评估训练窗口
        decision["should_train"] = self._evaluate_training_window(world_state.device)

        return decision

    def tick(self, world_state: WorldState) -> Dict[str, Any]:
        """定期检查（无事件时也调用，用于超时/保护检查）

        建议调用频率：1-5Hz，不要太高。
        """
        now = time.time()
        decision = {
            "mode_changed": False,
            "new_mode": self._current_mode,
            "config": self.current_config,
            "active_sensors": self._active_sensors,
            "should_train": False,
            "alert": None,
        }

        # 保护检查
        protection_alert = self._check_protection(world_state.device)
        if protection_alert:
            decision["alert"] = protection_alert
            if world_state.device.is_overheating() and self._current_mode != CognitiveMode.LOW_POWER:
                self._switch_mode(CognitiveMode.LOW_POWER, now, "tick_overheating")
                decision["mode_changed"] = True
                decision["new_mode"] = self._current_mode
                decision["config"] = self.current_config

        # 屏幕熄灭且无事件一段时间后，自动降回低功耗
        if (not world_state.device.screen_on
                and self._current_mode != CognitiveMode.LOW_POWER
                and now - self._last_event_time > 30.0):
            if self._can_switch_mode(now):
                self._switch_mode(CognitiveMode.LOW_POWER, now, "idle_timeout")
                decision["mode_changed"] = True
                decision["new_mode"] = self._current_mode
                decision["config"] = self.current_config

        # 高负载超时
        if (self._current_mode == CognitiveMode.HIGH_LOAD
                and now - self._high_load_start_time > self._thresholds.high_load_max_duration):
            self._switch_mode(CognitiveMode.ACTIVE, now, "tick_high_load_timeout")
            decision["mode_changed"] = True
            decision["new_mode"] = self._current_mode
            decision["config"] = self.current_config

        self._update_active_sensors()
        decision["active_sensors"] = self._active_sensors
        decision["should_train"] = self._evaluate_training_window(world_state.device)

        return decision

    def get_status(self) -> Dict[str, Any]:
        """获取调度器状态（用于日志/调试）"""
        return {
            "current_mode": self._current_mode.value,
            "current_d_model": self.current_config.d_model,
            "current_layers": self.current_config.num_layers,
            "active_sensors": list(self._active_sensors),
            "training_window_open": self._training_window_open,
            "last_event_time": self._last_event_time,
            "last_mode_change": self._last_mode_change_time,
            "event_count": len(self._event_history),
            "uptime_since_mode_change": time.time() - self._last_mode_change_time,
        }

    # ── 内部方法 ──

    def _evaluate_event(
        self,
        event: SensorEvent,
        world_state: WorldState,
        event_data: Optional[Dict[str, Any]],
    ) -> CognitiveMode:
        """根据事件评估应该切换到什么模式"""
        th = self._thresholds
        device = world_state.device

        # 强制低功耗的情况
        if event == SensorEvent.OVERHEATING:
            return CognitiveMode.LOW_POWER
        if event == SensorEvent.LOW_BATTERY and device.power_source == "battery":
            return CognitiveMode.LOW_POWER
        if event == SensorEvent.SCREEN_OFF:
            return CognitiveMode.LOW_POWER

        # 高负载的情况（异常事件/用户直接交互）
        if event == SensorEvent.ANOMALY:
            return CognitiveMode.HIGH_LOAD
        if event == SensorEvent.USER_SPEECH:
            return CognitiveMode.HIGH_LOAD

        # 活跃模式的情况
        if event == SensorEvent.SCREEN_ON:
            return CognitiveMode.ACTIVE
        if event == SensorEvent.TOUCH:
            return CognitiveMode.ACTIVE
        if event == SensorEvent.NOTIFICATION:
            return CognitiveMode.NORMAL  # 通知只升到正常，不打扰用户

        # 运动事件 — 根据运动强度决定
        if event == SensorEvent.MOTION:
            motion_val = (event_data or {}).get("acceleration_magnitude", 0.0)
            if motion_val > th.motion_active_threshold:
                return CognitiveMode.ACTIVE
            elif motion_val > th.motion_wake_threshold:
                return CognitiveMode.NORMAL

        # 音频事件
        if event == SensorEvent.AUDIO:
            audio_val = (event_data or {}).get("rms_energy", 0.0)
            if audio_val > th.audio_speech_threshold:
                return CognitiveMode.ACTIVE
            elif audio_val > th.audio_wake_threshold:
                return CognitiveMode.NORMAL

        # 视觉运动
        if event == SensorEvent.VISUAL_MOTION:
            return CognitiveMode.NORMAL

        # 位置变化
        if event == SensorEvent.LOCATION_CHANGE:
            return CognitiveMode.NORMAL

        # 充电时 — 可以升到正常（允许训练）
        if event == SensorEvent.CHARGING_START:
            return CognitiveMode.NORMAL

        # 默认保持当前模式
        return self._current_mode

    def _check_protection(self, device: DeviceState) -> Optional[str]:
        """检查是否需要触发保护机制"""
        th = self._thresholds
        if device.temperature > th.thermal_throttle_threshold:
            return f"CRITICAL: temperature={device.temperature:.1f}℃, force low power"
        if device.temperature > th.overheating_threshold:
            return f"WARNING: temperature={device.temperature:.1f}℃, reduce load"
        if (device.battery_level < th.critical_battery_threshold
                and device.power_source == "battery"):
            return f"CRITICAL: battery={device.battery_level:.2f}, force low power"
        return None

    def _can_switch_mode(self, now: float) -> bool:
        """检查是否允许切换模式（防止频繁切换）"""
        return (now - self._last_mode_change_time
                >= self._thresholds.min_mode_duration)

    def _switch_mode(self, new_mode: CognitiveMode, now: float, reason: str):
        """执行模式切换"""
        old_mode = self._current_mode
        self._current_mode = new_mode
        self._last_mode_change_time = now
        if new_mode == CognitiveMode.HIGH_LOAD:
            self._high_load_start_time = now

        _logger.info(
            "Mode switch: %s -> %s (reason=%s, d_model=%d, layers=%d)",
            old_mode.value, new_mode.value, reason,
            self.current_config.d_model, self.current_config.num_layers,
        )

        if self._on_mode_change:
            try:
                self._on_mode_change(old_mode, new_mode)
            except Exception as e:
                _logger.error("on_mode_change callback failed: %s", e)

    def _update_active_sensors(self):
        """根据当前模式更新活跃传感器集合"""
        config = self.current_config
        sensors = set()
        if config.imu_enabled:
            sensors.add("imu")
        if config.microphone_enabled:
            sensors.add("microphone")
        if config.camera_enabled:
            sensors.add("camera")
        if config.gps_enabled:
            sensors.add("gps")
        # 光线/距离传感器在所有模式下都启用（低功耗，用于唤醒）
        sensors.add("light")
        sensors.add("proximity")
        self._active_sensors = sensors

    def _evaluate_training_window(self, device: DeviceState) -> bool:
        """评估是否应该打开训练窗口"""
        config = self.current_config
        if config.max_train_steps_per_session == 0:
            self._training_window_open = False
            return False

        now = time.time()
        # 训练条件：充电中 + 温度正常 + 屏幕熄灭或正常模式 + 距上次训练超过5分钟
        is_charging = device.power_source != "battery"
        temp_ok = device.temperature < self._thresholds.overheating_threshold
        time_ok = now - self._last_train_time > 300.0  # 5分钟间隔

        if is_charging and temp_ok and time_ok:
            self._training_window_open = True
            self._last_train_time = now
            return True

        self._training_window_open = False
        return False

    def _record_event(self, event: SensorEvent, data: Optional[Dict[str, Any]]):
        """记录事件历史（只保留最近100个）"""
        self._event_history.append({
            "event": event.value,
            "time": time.time(),
            "data": data or {},
        })
        if len(self._event_history) > 100:
            self._event_history = self._event_history[-100:]
