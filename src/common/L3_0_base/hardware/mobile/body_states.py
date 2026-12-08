# -*- coding: utf-8 -*-
"""P195 手机具身智能 - 五层状态数据结构

五层状态抽象（从信号到语义的层级加工）：
  L1 SensorState      - 原始传感器数据（丘脑/感觉神经）
  L2 DeviceState      - 设备自身状态（岛叶/内感受皮层）
  L3 OSState          - 操作系统状态（前额叶-顶叶联合）
  L4 EnvironmentState - 环境状态（海马/内嗅皮层/世界模型）
  L5 ActionState      - 行为状态（运动皮层/小脑）

设计原则：
  - 每个状态是不可变dataclass，由Body API填充，由认知模型读取
  - 时间戳统一，支持多模态时间同步
  - 可选字段用Optional，缺失传感器时不报错
  - 与22脑区的映射关系见P195文档

创建：2026-09-07
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from enum import Enum


class CognitiveMode(Enum):
    """认知模式（由认知调度器切换）"""
    LOW_POWER = "low_power"       # 低功耗：d_model=128, 1层, int8
    NORMAL = "normal"             # 正常：d_model=256, 2层, fp16
    ACTIVE = "active"             # 活跃：d_model=512, 4层, fp16
    HIGH_LOAD = "high_load"       # 高负载：临时提升维度/层数


# ═══════════════════════════════════════════════════════════════
# L1: SensorState - 原始传感器数据
# ═══════════════════════════════════════════════════════════════
@dataclass
class IMUData:
    """惯性测量单元数据（加速度+陀螺仪+磁力计）"""
    acceleration: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    gyroscope: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    magnetometer: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    orientation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    step_count: int = 0


@dataclass
class LocationData:
    """位置数据（GPS/GNSS）"""
    latitude: float = 0.0
    longitude: float = 0.0
    altitude: float = 0.0
    accuracy: float = 0.0
    speed: float = 0.0
    bearing: float = 0.0


@dataclass
class SensorState:
    """L1 原始传感器状态 - 对应人脑丘脑/感觉神经

    所有字段为Optional，缺失传感器时为None。
    原始数据不做语义加工，只做时间戳对齐和基本归一化。
    """
    timestamp: float = 0.0

    # 视觉
    camera_frame: Optional[Any] = None          # 原始帧（numpy array或tensor）
    camera_resolution: Tuple[int, int] = (0, 0)
    camera_fps: float = 0.0

    # 听觉
    microphone_audio: Optional[Any] = None       # 原始音频（numpy array）
    audio_sample_rate: int = 0
    audio_channels: int = 1

    # 运动
    imu: Optional[IMUData] = None

    # 位置
    location: Optional[LocationData] = None

    # 环境传感器
    light_level: Optional[float] = None          # 光线强度（lux）
    proximity: Optional[float] = None            # 距离传感器（cm）
    pressure: Optional[float] = None             # 气压（hPa）
    humidity: Optional[float] = None             # 湿度（%）
    temperature_ambient: Optional[float] = None  # 环境温度（℃）

    # 触摸
    touch_events: List[Dict[str, Any]] = field(default_factory=list)

    # 可用传感器列表（由Body API探测后填充）
    available_sensors: List[str] = field(default_factory=list)

    def has_visual(self) -> bool:
        return self.camera_frame is not None

    def has_audio(self) -> bool:
        return self.microphone_audio is not None

    def has_motion(self) -> bool:
        return self.imu is not None


# ═══════════════════════════════════════════════════════════════
# L2: DeviceState - 设备自身状态（本体感觉）
# ═══════════════════════════════════════════════════════════════
@dataclass
class DeviceState:
    """L2 设备自身状态 - 对应人脑岛叶/内感受皮层/顶叶本体感觉

    模型需要知道"我自己的身体现在是什么状态"，这是Self Model的基础。
    """
    timestamp: float = 0.0

    # 能量
    battery_level: float = 1.0                  # 电量（0-1）
    battery_status: str = "unknown"             # charging/discharging/full/not_charging
    power_source: str = "battery"               # battery/ac/usb/wireless

    # 热状态
    temperature: float = 25.0                   # 设备温度（℃）
    thermal_throttling: bool = False            # 是否过热降频

    # 计算资源
    cpu_load: float = 0.0                       # CPU负载（0-1）
    cpu_core_count: int = 4
    gpu_load: float = 0.0                       # GPU负载（0-1）
    npu_available: bool = False
    npu_load: float = 0.0

    # 内存
    memory_total_mb: int = 0
    memory_used_mb: int = 0
    memory_available_mb: int = 0

    # 存储
    storage_total_gb: float = 0.0
    storage_used_gb: float = 0.0
    storage_available_gb: float = 0.0

    # 网络
    network_type: str = "none"                  # wifi/cellular/ethernet/none
    network_strength: int = 0                   # 信号强度（0-4）
    is_roaming: bool = False

    # 屏幕
    screen_on: bool = False
    screen_brightness: float = 0.5              # 0-1
    screen_orientation: str = "portrait"        # portrait/landscape/unknown
    screen_resolution: Tuple[int, int] = (0, 0)

    # 音频
    volume: float = 0.5                          # 0-1
    is_muted: bool = False
    audio_playing: bool = False

    # 蓝牙/连接设备
    bluetooth_enabled: bool = False
    connected_devices: List[str] = field(default_factory=list)

    # 认知模式（由调度器设置）
    cognitive_mode: str = CognitiveMode.NORMAL.value

    def is_low_battery(self) -> bool:
        return self.battery_level < 0.2

    def is_overheating(self) -> bool:
        return self.temperature > 45.0

    def should_conserve_power(self) -> bool:
        """是否应该进入省电模式"""
        return (self.is_low_battery() and self.power_source == "battery"
                and not self.screen_on)


# ═══════════════════════════════════════════════════════════════
# L3: OSState - 操作系统状态
# ═══════════════════════════════════════════════════════════════
@dataclass
class NotificationData:
    """通知数据"""
    id: str = ""
    app: str = ""
    title: str = ""
    text: str = ""
    timestamp: float = 0.0
    priority: int = 0


@dataclass
class OSState:
    """L3 操作系统状态 - 对应人脑前额叶-顶叶联合/扣带回

    注意：Android需要Accessibility/Notification Listener权限；
    iOS沙箱限制下大部分字段无法获取。
    """
    timestamp: float = 0.0

    # 当前应用
    foreground_app: str = ""
    foreground_activity: str = ""
    foreground_app_category: str = ""          # social/tool/game/media/...

    # 运行中应用
    running_apps: List[str] = field(default_factory=list)
    background_apps: List[str] = field(default_factory=list)

    # 通知
    notifications: List[NotificationData] = field(default_factory=list)
    notification_count: int = 0

    # 输入状态
    keyboard_visible: bool = False
    clipboard_content: str = ""
    clipboard_timestamp: float = 0.0

    # UI状态（需要Accessibility）
    current_ui_hierarchy: Optional[Any] = None  # UI控件树
    focus_element: str = ""                      # 当前焦点元素

    # 系统事件
    system_events: List[Dict[str, Any]] = field(default_factory=list)

    # 权限状态
    granted_permissions: List[str] = field(default_factory=list)
    denied_permissions: List[str] = field(default_factory=list)

    def has_notification_from(self, app: str) -> bool:
        return any(n.app == app for n in self.notifications)

    def get_unread_notifications(self) -> List[NotificationData]:
        return [n for n in self.notifications if n.priority > 0]


# ═══════════════════════════════════════════════════════════════
# L4: EnvironmentState - 环境状态（世界模型输出）
# ═══════════════════════════════════════════════════════════════
@dataclass
class DetectedObject:
    """检测到的物体"""
    label: str = ""
    confidence: float = 0.0
    bbox: Tuple[float, float, float, float] = (0, 0, 0, 0)  # x1,y1,x2,y2
    tracking_id: Optional[str] = None


@dataclass
class DetectedSound:
    """检测到的声音"""
    label: str = ""                              # speech/music/keyboard/door/...
    confidence: float = 0.0
    start_time: float = 0.0
    duration: float = 0.0
    direction: Optional[float] = None            # 声源方向（度）


@dataclass
class EnvironmentState:
    """L4 环境状态 - 对应人脑海马体/内嗅皮层/世界模型

    这是认知模型对"我在哪里、周围有什么、发生了什么"的动态估计。
    由感知编码器+世界模型从SensorState中提取，不是原始数据。
    """
    timestamp: float = 0.0

    # 视觉理解
    objects: List[DetectedObject] = field(default_factory=list)
    scene_type: str = ""                          # indoor/outdoor/office/home/...
    scene_description: str = ""                   # 自然语言描述
    people_count: int = 0
    motion_detected: bool = False

    # 听觉理解
    sounds: List[DetectedSound] = field(default_factory=list)
    dominant_sound: str = ""
    speech_detected: bool = False
    speech_transcript: str = ""

    # 空间上下文
    spatial_context: Dict[str, Any] = field(default_factory=dict)
    estimated_depth: Optional[float] = None      # 估计深度（米）
    camera_direction: str = ""                    # 摄像头朝向描述

    # 环境变化
    changed_from_last: bool = False
    change_description: str = ""

    # 世界模型预测
    predicted_next_state: Optional["EnvironmentState"] = None

    def get_object_labels(self) -> List[str]:
        return [obj.label for obj in self.objects]

    def has_person(self) -> bool:
        return any("person" in obj.label.lower() for obj in self.objects)


# ═══════════════════════════════════════════════════════════════
# L5: ActionState - 行为状态
# ═══════════════════════════════════════════════════════════════
class ActionStatus(Enum):
    PENDING = "pending"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class ActionState:
    """L5 行为状态 - 对应人脑运动皮层/前运动皮层/小脑

    模型需要知道：我刚才做了什么？现在正在做什么？下一步应该做什么？
    行动是否成功？这是反馈闭环的关键。
    """
    timestamp: float = 0.0

    # 当前动作
    current_action: str = ""
    current_action_type: str = ""                # touch/app_control/voice/camera/...
    action_target: str = ""                       # 动作目标（如"打开微信"）
    action_progress: float = 0.0                  # 0-1
    action_status: str = ActionStatus.PENDING.value

    # 动作结果
    expected_result: str = ""
    actual_result: str = ""
    result_feedback: float = 0.0                  # -1（失败）到1（成功）

    # 动作历史（最近N个）
    action_history: List[Dict[str, Any]] = field(default_factory=list)

    # 规划
    planned_actions: List[str] = field(default_factory=list)
    current_plan: str = ""

    # 失败重试
    retry_count: int = 0
    last_error: str = ""

    def is_executing(self) -> bool:
        return self.action_status == ActionStatus.EXECUTING.value

    def is_completed(self) -> bool:
        return self.action_status == ActionStatus.COMPLETED.value

    def was_successful(self) -> bool:
        return self.is_completed() and self.result_feedback > 0.5

    def record_action(self, action: str, action_type: str, target: str = ""):
        """记录一个新动作的开始"""
        if self.current_action:
            self.action_history.append({
                "action": self.current_action,
                "type": self.current_action_type,
                "target": self.action_target,
                "status": self.action_status,
                "feedback": self.result_feedback,
                "timestamp": self.timestamp,
            })
            # 只保留最近20个
            if len(self.action_history) > 20:
                self.action_history = self.action_history[-20:]
        self.current_action = action
        self.current_action_type = action_type
        self.action_target = target
        self.action_progress = 0.0
        self.action_status = ActionStatus.EXECUTING.value
        self.retry_count = 0


# ═══════════════════════════════════════════════════════════════
# 统一状态容器：WorldState（五层合一）
# ═══════════════════════════════════════════════════════════════
@dataclass
class WorldState:
    """统一世界状态 - 五层状态的容器，认知模型的完整输入

    对应天道项目的"世界模型"输出 + "认知意识矩阵"输入。
    所有脑区从这里读取数据，处理后写回对应层级。
    """
    timestamp: float = 0.0

    # 五层状态
    sensor: SensorState = field(default_factory=SensorState)
    device: DeviceState = field(default_factory=DeviceState)
    os: OSState = field(default_factory=OSState)
    environment: EnvironmentState = field(default_factory=EnvironmentState)
    action: ActionState = field(default_factory=ActionState)

    # 全局认知指标（由认知模型更新）
    cognitive_energy: float = 0.5                # 认知能量（0-1）
    attention_focus: float = 0.5                 # 注意力集中度（0-1）
    information_entropy: float = 0.3             # 信息熵（0-1，越低越有序）
    clarity: float = 0.6                          # 认知清晰度（0-1）

    # Self Model引用（由认知矩阵维护）
    self_model: Optional[Dict[str, Any]] = None

    def update_timestamp(self):
        import time
        self.timestamp = time.time()
        self.sensor.timestamp = self.timestamp
        self.device.timestamp = self.timestamp
        self.os.timestamp = self.timestamp
        self.environment.timestamp = self.timestamp
        self.action.timestamp = self.timestamp

    def get_summary(self) -> Dict[str, Any]:
        """获取状态摘要（用于日志/调试）"""
        return {
            "timestamp": self.timestamp,
            "cognitive_mode": self.device.cognitive_mode,
            "battery": round(self.device.battery_level, 2),
            "temperature": round(self.device.temperature, 1),
            "has_visual": self.sensor.has_visual(),
            "has_audio": self.sensor.has_audio(),
            "objects_count": len(self.environment.objects),
            "sounds_count": len(self.environment.sounds),
            "current_action": self.action.current_action,
            "action_status": self.action.action_status,
            "foreground_app": self.os.foreground_app,
            "cognitive_energy": round(self.cognitive_energy, 2),
            "clarity": round(self.clarity, 2),
        }
