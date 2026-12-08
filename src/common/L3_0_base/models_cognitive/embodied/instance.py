"""
具身认知实例 — 每个物理载体都是独立"身体"，知行合一

核心原则:
  知: 认知矩阵/知识图谱/记忆 本地化，不同设备不同认知
  行: 行动空间取决于载体（笔记本操作键鼠、手机触控震动）
  边界: 每个实例的"自我"限定在其物理载体之内，不可跨越
  共享: 经验可通信共享，意识不可融合

核心组件:
  CarrierType              — LAPTOP / PHONE / ROBOT / SERVER / TABLET
  BodySchema               — 设备物理约束与能力建模（传感器/执行器/硬件状态）
  CarrierIdentity          — "我是笔记本/我是手机" 身体身份
  HardwareStateSnapshot    — CPU温度/电池/内存/传感器读数快照
  HardwareModulatedCognition — 物理状态调制认知参数（散热→注意力/电量→探索欲）
  EmbodiedInstance         — 具身认知实例：绑定身体→认知→自我
  ExperienceSharingProtocol — 跨实例经验共享（不融合意识）
  SharedExperience          — 经验摘要数据结构（只传输摘要，不传输状态）
"""

from common.L3_0_base.os_abstraction import get_os_adapter
import hashlib
import json
import logging
import platform
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set

from common.L3_0_base import BaseModule

logger = logging.getLogger(__name__)


class CarrierType(str, Enum):
    LAPTOP = "laptop"
    PHONE = "phone"
    ROBOT = "robot"
    SERVER = "server"
    TABLET = "tablet"
    IOT = "iot"


class CapabilityDomain(str, Enum):
    VISION = "vision"
    AUDIO = "audio"
    TOUCH = "touch"
    MOTION = "motion"
    DISPLAY = "display"
    NETWORK = "network"
    COMPUTE = "compute"


from common.L4_0_engines.hardware.sensors.sensor.pool._types import SensorType


class ActuatorType(str, Enum):
    DISPLAY = "display"
    SPEAKER = "speaker"
    VIBRATOR = "vibrator"
    KEYBOARD = "keyboard"
    MOUSE = "mouse"
    TOUCH = "touch"
    MOTOR = "motor"


class HardwareStress(str, Enum):
    IDLE = "idle"
    NORMAL = "normal"
    STRESSED = "stressed"
    OVERHEATED = "overheated"
    LOW_POWER = "low_power"


@dataclass
class HardwareSensor:
    sensor_id: str
    sensor_type: SensorType
    resolution: Optional[str] = None
    accuracy: float = 1.0
    last_reading: Optional[float] = None
    last_update_tick: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sensor_id": self.sensor_id,
            "type": self.sensor_type.value,
            "resolution": self.resolution,
            "accuracy": self.accuracy,
        }


@dataclass
class HardwareActuator:
    actuator_id: str
    actuator_type: ActuatorType
    precision: float = 1.0
    max_frequency_hz: float = 60.0
    state: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "actuator_id": self.actuator_id,
            "type": self.actuator_type.value,
            "precision": self.precision,
            "max_frequency_hz": self.max_frequency_hz,
        }


@dataclass
class HardwareStateSnapshot:
    cpu_percent: float = 0.0
    memory_percent: float = 0.0
    battery_percent: float = 100.0
    battery_charging: bool = False
    cpu_temperature: float = 45.0
    tick: int = 0
    timestamp: float = 0.0
    stress: HardwareStress = HardwareStress.IDLE

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cpu_percent": self.cpu_percent,
            "memory_percent": self.memory_percent,
            "battery_percent": self.battery_percent,
            "battery_charging": self.battery_charging,
            "cpu_temperature": self.cpu_temperature,
            "tick": self.tick,
            "stress": self.stress.value,
        }


class BodySchema:
    """设备物理约束与能力建模 — "身体图纸" """

    def __init__(self, carrier_type: CarrierType, carrier_name: Optional[str] = None):
        self.carrier_type = carrier_type
        self.carrier_name = carrier_name or f"{carrier_type.value}_{uuid.uuid4().hex[:6]}"
        self.carrier_id = str(uuid.uuid4())

        self.sensors: Dict[str, HardwareSensor] = {}
        self.actuators: Dict[str, HardwareActuator] = {}
        self.capabilities: Set[CapabilityDomain] = set()
        self.hardware_state = HardwareStateSnapshot()

        self._fingerprint: Optional[str] = None
        self._action_space: List[str] = []
        self._platform_info = self._detect_platform()

        logger.info("BodySchema 创建完成: %s (%s)", self.carrier_name, self.carrier_type.value)

    def _detect_platform(self) -> Dict[str, Any]:
        return {
            "system": get_os_adapter().get_platform_info().os_type,
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        }

    def register_sensor(self, sensor_id: str, sensor_type: SensorType,
                        resolution: Optional[str] = None, accuracy: float = 1.0) -> None:
        self.sensors[sensor_id] = HardwareSensor(
            sensor_id=sensor_id, sensor_type=sensor_type,
            resolution=resolution, accuracy=accuracy)

    def register_actuator(self, actuator_id: str, actuator_type: ActuatorType,
                          precision: float = 1.0, max_frequency_hz: float = 60.0) -> None:
        self.actuators[actuator_id] = HardwareActuator(
            actuator_id=actuator_id, actuator_type=actuator_type,
            precision=precision, max_frequency_hz=max_frequency_hz)

    def add_capability(self, domain: CapabilityDomain) -> None:
        self.capabilities.add(domain)

    def has_capability(self, domain: CapabilityDomain) -> bool:
        return domain in self.capabilities

    def get_action_space(self) -> List[str]:
        if not self._action_space:
            actions = []
            for actuator in self.actuators.values():
                actions.append(actuator.actuator_type.value)
            self._action_space = sorted(set(actions))
        return self._action_space

    def can_execute(self, action: str) -> bool:
        return action in self.get_action_space()

    def get_fingerprint(self) -> str:
        if self._fingerprint is None:
            raw = json.dumps({
                "carrier_id": self.carrier_id,
                "carrier_type": self.carrier_type.value,
                "platform": self._platform_info,
                "sensors": sorted(self.sensors.keys()),
                "actuators": sorted(self.actuators.keys()),
            }, sort_keys=True)
            self._fingerprint = hashlib.sha256(raw.encode()).hexdigest()[:16]
        return self._fingerprint

    def update_hardware_state(self, **kwargs) -> HardwareStateSnapshot:
        snap = self.hardware_state
        for key, value in kwargs.items():
            if hasattr(snap, key):
                setattr(snap, key, value)
        snap.timestamp = time.time()

        if snap.cpu_temperature > 80:
            snap.stress = HardwareStress.OVERHEATED
        elif snap.battery_percent < 15 and not snap.battery_charging:
            snap.stress = HardwareStress.LOW_POWER
        elif snap.cpu_percent > 85:
            snap.stress = HardwareStress.STRESSED
        elif snap.cpu_percent > 50:
            snap.stress = HardwareStress.NORMAL
        else:
            snap.stress = HardwareStress.IDLE
        return snap

    def update_hardware_state_auto(self) -> HardwareStateSnapshot:
        """[Phase 6.5 P0-2] 自动从 psutil 采集真实硬件状态并更新。

        优雅降级（硬约束 L8）：psutil 不可用时 log warning + 保留默认值，不 crash。
        采集项：cpu_percent / memory_percent / battery_percent / battery_charging / cpu_temperature（尽力）
        """
        # 电池/温度默认（Windows 无传感器 API 时保持）
        bat_pct = self.hardware_state.battery_percent
        bat_charging = self.hardware_state.battery_charging
        cpu_temp = self.hardware_state.cpu_temperature

        if os.name == "nt":
            # [P515 修复] Windows 去 psutil（Job Object 下可触发静默退出/崩溃）：
            # 内存 ctypes 直读；CPU/电池 ctypes 或保守默认；温度保持默认。
            try:
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                _b = _w32.battery_status()
                cpu_pct = self.hardware_state.cpu_percent
                mem_pct = float(_st[2]) if _st else self.hardware_state.memory_percent
                if _b and _b[1] not in (0xFF, 128) and _b[2] != 255:
                    bat_pct = float(_b[2])
                    bat_charging = bool(_b[0])
            except Exception:
                cpu_pct = self.hardware_state.cpu_percent
                mem_pct = self.hardware_state.memory_percent
            return self.update_hardware_state(
                cpu_percent=cpu_pct,
                memory_percent=mem_pct,
                battery_percent=bat_pct,
                battery_charging=bat_charging,
                cpu_temperature=cpu_temp,
                tick=self.hardware_state.tick + 1,
            )

        try:
            import psutil
        except Exception as _e:
            logging.getLogger('EmbodiedInstance').warning(
                "[P0-2] psutil 不可用（%s），硬件状态保留默认值。", _e,
            )
            return self.hardware_state

        try:
            cpu_pct = float(psutil.cpu_percent(interval=0.1))
            mem_pct = float(psutil.virtual_memory().percent)
        except Exception:
            cpu_pct = self.hardware_state.cpu_percent
            mem_pct = self.hardware_state.memory_percent

        try:
            bat = psutil.sensors_battery()
            if bat is not None:
                bat_pct = float(bat.percent) if bat.percent is not None else bat_pct
                bat_charging = bool(bat.power_plugged) if bat.power_plugged is not None else bat_charging
        except Exception as e:
            logger.debug("update_hardware_state_auto 操作失败: %s", e)  # 无电池传感器是正常情况，静默

        try:
            temps = psutil.sensors_temperatures()
            if temps:
                # 取第一个温度传感器的当前值
                for _name, entries in temps.items():
                    if entries:
                        cpu_temp = float(entries[0].current)
                        break
        except Exception as e:
            logger.debug("update_hardware_state_auto 操作失败: %s", e)  # Windows 无此 API，静默降级

        return self.update_hardware_state(
            cpu_percent=cpu_pct,
            memory_percent=mem_pct,
            battery_percent=bat_pct,
            battery_charging=bat_charging,
            cpu_temperature=cpu_temp,
            tick=self.hardware_state.tick + 1,
        )

    def get_perception_confidence_multiplier(self) -> float:
        if self.hardware_state.stress == HardwareStress.OVERHEATED:
            return 0.6
        if self.hardware_state.stress == HardwareStress.LOW_POWER:
            return 0.5
        if self.hardware_state.stress == HardwareStress.STRESSED:
            return 0.8
        return 1.0

    def get_action_precision_multiplier(self) -> float:
        if self.hardware_state.stress == HardwareStress.OVERHEATED:
            return 0.5
        if self.hardware_state.stress == HardwareStress.LOW_POWER:
            return 0.4
        return 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "carrier_id": self.carrier_id,
            "carrier_name": self.carrier_name,
            "carrier_type": self.carrier_type.value,
            "fingerprint": self.get_fingerprint(),
            "platform": self._platform_info,
            "sensors": [s.to_dict() for s in self.sensors.values()],
            "actuators": [a.to_dict() for a in self.actuators.values()],
            "capabilities": [c.value for c in self.capabilities],
            "action_space": self.get_action_space(),
            "hardware_state": self.hardware_state.to_dict(),
        }

    @staticmethod
    def create_laptop(name: Optional[str] = None) -> "BodySchema":
        body = BodySchema(CarrierType.LAPTOP, name or "笔记本")
        body.register_sensor("webcam", SensorType.CAMERA, "1920x1080", 0.9)
        body.register_sensor("mic", SensorType.MICROPHONE, "48kHz", 0.95)
        body.register_sensor("cpu_therm", SensorType.THERMOMETER, None, 0.8)
        body.register_actuator("display", ActuatorType.DISPLAY, 1.0, 144)
        body.register_actuator("keyboard", ActuatorType.KEYBOARD, 1.0, 60)
        body.register_actuator("mouse", ActuatorType.MOUSE, 0.95, 125)
        body.register_actuator("speaker", ActuatorType.SPEAKER, 0.9, 48000)
        body.add_capability(CapabilityDomain.VISION)
        body.add_capability(CapabilityDomain.AUDIO)
        body.add_capability(CapabilityDomain.DISPLAY)
        body.add_capability(CapabilityDomain.COMPUTE)
        body.add_capability(CapabilityDomain.NETWORK)
        return body

    @staticmethod
    def create_phone(name: Optional[str] = None) -> "BodySchema":
        body = BodySchema(CarrierType.PHONE, name or "手机")
        body.register_sensor("rear_camera", SensorType.CAMERA, "4000x3000", 0.95)
        body.register_sensor("front_camera", SensorType.CAMERA, "1920x1080", 0.9)
        body.register_sensor("mic", SensorType.MICROPHONE, "48kHz", 0.9)
        body.register_sensor("accel", SensorType.ACCELEROMETER, None, 0.98)
        body.register_sensor("gyro", SensorType.GYROSCOPE, None, 0.98)
        body.register_sensor("ambient", SensorType.AMBIENT_LIGHT, None, 0.95)
        body.register_sensor("battery", SensorType.BATTERY_GAUGE, None, 0.99)
        body.register_sensor("cpu_therm", SensorType.THERMOMETER, None, 0.8)
        body.register_actuator("display", ActuatorType.DISPLAY, 1.0, 120)
        body.register_actuator("speaker", ActuatorType.SPEAKER, 0.85, 48000)
        body.register_actuator("vibrator", ActuatorType.VIBRATOR, 0.9, 200)
        body.register_actuator("touch", ActuatorType.TOUCH, 0.95, 120)
        body.add_capability(CapabilityDomain.VISION)
        body.add_capability(CapabilityDomain.AUDIO)
        body.add_capability(CapabilityDomain.TOUCH)
        body.add_capability(CapabilityDomain.MOTION)
        body.add_capability(CapabilityDomain.DISPLAY)
        body.add_capability(CapabilityDomain.NETWORK)
        body.add_capability(CapabilityDomain.COMPUTE)
        return body

    @staticmethod
    def create_robot(name: Optional[str] = None) -> "BodySchema":
        body = BodySchema(CarrierType.ROBOT, name or "机器人")
        body.register_sensor("camera", SensorType.CAMERA, "1920x1080", 0.9)
        body.register_sensor("mic", SensorType.MICROPHONE, "48kHz", 0.9)
        body.register_sensor("lidar", SensorType.PROXIMITY, None, 0.95)
        body.register_sensor("accel", SensorType.ACCELEROMETER, None, 0.98)
        body.register_actuator("motor_left", ActuatorType.MOTOR, 0.95, 100)
        body.register_actuator("motor_right", ActuatorType.MOTOR, 0.95, 100)
        body.register_actuator("speaker", ActuatorType.SPEAKER, 0.85, 48000)
        body.add_capability(CapabilityDomain.VISION)
        body.add_capability(CapabilityDomain.AUDIO)
        body.add_capability(CapabilityDomain.MOTION)
        body.add_capability(CapabilityDomain.COMPUTE)
        return body


@dataclass
class CarrierIdentity:
    """'我是笔记本/我是手机' — 身体身份"""

    carrier_id: str
    carrier_type: CarrierType
    carrier_name: str
    fingerprint: str
    birth_tick: int = 0
    birth_timestamp: float = 0.0

    def self_description(self) -> str:
        type_names = {
            CarrierType.LAPTOP: "一台笔记本电脑",
            CarrierType.PHONE: "一部手机",
            CarrierType.ROBOT: "一个机器人",
            CarrierType.SERVER: "一台服务器",
            CarrierType.TABLET: "一台平板",
            CarrierType.IOT: "一个物联网设备",
        }
        return f"我是{type_names.get(self.carrier_type, '一个设备')}，名叫{self.carrier_name}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "carrier_id": self.carrier_id,
            "carrier_type": self.carrier_type.value,
            "carrier_name": self.carrier_name,
            "fingerprint": self.fingerprint,
            "self_description": self.self_description(),
        }


class HardwareModulatedCognition:
    """物理状态调制认知参数 — 散热/电量/负载影响注意力/探索/学习"""

    def __init__(self, body: BodySchema):
        self.body = body
        self._base_attention: float = 0.7
        self._base_exploration: float = 0.3
        self._base_learning_rate: float = 0.01
        self._modulation_log: List[Dict[str, Any]] = []

    @property
    def attention_modulation(self) -> float:
        """CPU过载/过热 → 注意力下降"""
        stress = self.body.hardware_state.stress
        if stress == HardwareStress.OVERHEATED:
            return 0.3
        if stress == HardwareStress.LOW_POWER:
            return 0.35
        if stress == HardwareStress.STRESSED:
            return 0.65
        return 1.0

    @property
    def exploration_modulation(self) -> float:
        """电量低 → 降低探索欲，优先节能"""
        battery = self.body.hardware_state.battery_percent
        charging = self.body.hardware_state.battery_charging
        if charging:
            return 1.0
        if battery < 10:
            return 0.1
        if battery < 30:
            return 0.5
        if battery < 50:
            return 0.8
        return 1.0

    @property
    def learning_rate_modulation(self) -> float:
        """CPU负载高 → 降低学习率以节省算力"""
        cpu = self.body.hardware_state.cpu_percent
        if cpu > 90:
            return 0.2
        if cpu > 70:
            return 0.5
        if cpu > 50:
            return 0.8
        return 1.0

    @property
    def perception_confidence(self) -> float:
        return self.body.get_perception_confidence_multiplier()

    @property
    def action_precision(self) -> float:
        return self.body.get_action_precision_multiplier()

    def get_modulated_params(self) -> Dict[str, float]:
        return {
            "effective_attention": round(self._base_attention * self.attention_modulation, 3),
            "effective_exploration": round(self._base_exploration * self.exploration_modulation, 3),
            "effective_learning_rate": round(self._base_learning_rate * self.learning_rate_modulation, 4),
            "perception_confidence": round(self.perception_confidence, 3),
            "action_precision": round(self.action_precision, 3),
            "hardware_stress": self.body.hardware_state.stress.value,
        }

    def record_modulation(self, tick: int) -> None:
        self._modulation_log.append({
            "tick": tick,
            "timestamp": time.time(),
            "params": self.get_modulated_params(),
        })
        if len(self._modulation_log) > 1000:
            self._modulation_log = self._modulation_log[-500:]


@dataclass
class SharedExperience:
    """跨实例经验共享 — 只传输摘要，不传输完整认知状态"""

    source_carrier_id: str
    source_carrier_type: str
    source_carrier_name: str
    experience_type: str
    concept_labels: List[str]
    action_label: Optional[str] = None
    result_label: Optional[str] = None
    causal_edges: List[Dict[str, Any]] = field(default_factory=list)
    novelty_impact: float = 0.0
    confidence: float = 0.8
    tick: int = 0
    timestamp: float = 0.0
    signature: str = ""
    accepted: bool = False
    fusion_weight: float = 0.0

    def __post_init__(self):
        if not self.signature:
            raw = f"{self.source_carrier_id}:{self.tick}:{self.concept_labels}"
            self.signature = hashlib.sha256(raw.encode()).hexdigest()[:12]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "signature": self.signature,
            "source": self.source_carrier_name,
            "source_type": self.source_carrier_type,
            "type": self.experience_type,
            "concepts": self.concept_labels,
            "action": self.action_label,
            "result": self.result_label,
            "causal_edges": self.causal_edges,
            "novelty": round(self.novelty_impact, 4),
            "confidence": round(self.confidence, 3),
            "tick": self.tick,
        }


class ExperienceSharingProtocol:
    """跨实例经验共享协议 — 通信不融合，共享不统一意识"""

    def __init__(self):
        self._received: List[SharedExperience] = []
        self._sent: List[SharedExperience] = []
        self._peers: Dict[str, Dict[str, Any]] = {}
        self._fusion_policy: str = "weighted_priority"
        self._accept_threshold: float = 0.3

    def register_peer(self, carrier_id: str, carrier_name: str,
                      carrier_type: str, fingerprint: str) -> None:
        self._peers[carrier_id] = {
            "name": carrier_name,
            "type": carrier_type,
            "fingerprint": fingerprint,
            "last_seen": time.time(),
            "experiences_shared": 0,
        }

    def create_experience(
        self, source_identity: CarrierIdentity,
        concept_labels: List[str],
        experience_type: str = "interactive",
        action_label: Optional[str] = None,
        result_label: Optional[str] = None,
        causal_edges: Optional[List[Dict[str, Any]]] = None,
        novelty_impact: float = 1.0,
    ) -> SharedExperience:
        exp = SharedExperience(
            source_carrier_id=source_identity.carrier_id,
            source_carrier_type=source_identity.carrier_type.value,
            source_carrier_name=source_identity.carrier_name,
            experience_type=experience_type,
            concept_labels=concept_labels,
            action_label=action_label,
            result_label=result_label,
            causal_edges=causal_edges or [],
            novelty_impact=novelty_impact,
            timestamp=time.time(),
        )
        self._sent.append(exp)
        return exp

    def receive_experience(self, experience: SharedExperience) -> bool:
        for prev in self._received:
            if prev.signature == experience.signature:
                logger.debug("重复经验已跳过: %s", experience.signature)
                return False

        same_type = 1.0 if experience.source_carrier_type == self._own_type else 0.6
        novelty_bonus = experience.novelty_impact
        fusion_weight = same_type * 0.4 + novelty_bonus * 0.6
        experience.fusion_weight = fusion_weight

        if fusion_weight >= self._accept_threshold:
            experience.accepted = True
        else:
            experience.accepted = False
            logger.info("经验融合权重不足，已丢弃: %.3f", fusion_weight)

        self._received.append(experience)
        if len(self._received) > 500:
            self._received = self._received[-300:]

        if experience.source_carrier_id in self._peers:
            self._peers[experience.source_carrier_id]["experiences_shared"] += 1
            self._peers[experience.source_carrier_id]["last_seen"] = time.time()

        return experience.accepted

    def set_own_carrier_type(self, carrier_type: str) -> None:
        self._own_type = carrier_type

    def get_accepted_experiences(self,
                                 concept: Optional[str] = None) -> List[SharedExperience]:
        result = [e for e in self._received if e.accepted]
        if concept:
            result = [e for e in result if concept in e.concept_labels]
        return result

    def get_peer_summary(self) -> Dict[str, Any]:
        return {
            "peers_count": len(self._peers),
            "peers": {
                pid: {
                    "name": p["name"],
                    "type": p["type"],
                    "experiences_shared": p["experiences_shared"],
                }
                for pid, p in self._peers.items()
            },
            "received_count": len(self._received),
            "accepted_count": len(self.get_accepted_experiences()),
            "sent_count": len(self._sent),
        }

    def to_dict(self) -> Dict[str, Any]:
        return self.get_peer_summary()


class EmbodiedInstance(BaseModule):
    """具身认知实例 — 每个物理载体作为独立认知主体"""

    def __init__(self, carrier_type: CarrierType, carrier_name: Optional[str] = None):
        super().__init__(name='EmbodiedInstance')
        self.body = BodySchema.create_laptop(carrier_name) \
            if carrier_type == CarrierType.LAPTOP else (
            BodySchema.create_phone(carrier_name) if carrier_type == CarrierType.PHONE else (
            BodySchema.create_robot(carrier_name) if carrier_type == CarrierType.ROBOT else (
            BodySchema(carrier_type, carrier_name))))

        self.identity = CarrierIdentity(
            carrier_id=self.body.carrier_id,
            carrier_type=carrier_type,
            carrier_name=self.body.carrier_name,
            fingerprint=self.body.get_fingerprint(),
            birth_tick=0,
            birth_timestamp=time.time(),
        )

        self.cognition_modulation = HardwareModulatedCognition(self.body)
        self.sharing = ExperienceSharingProtocol()
        self.sharing.set_own_carrier_type(carrier_type.value)

        self._tick: int = 0
        self._status: str = "initializing"
        self._experience_count: int = 0
        self._body_history: List[HardwareStateSnapshot] = []

        logger.info("%s 诞生了", self.identity.self_description())

    def tick(self, n: int = 1) -> int:
        self._tick += n
        self.body.hardware_state.tick = self._tick
        self.cognition_modulation.record_modulation(self._tick)
        # [Phase 6.5 P0-2] 每 10 tick 自动采集真实硬件状态（避免频繁 psutil 调用）
        if self._tick % 10 == 0:
            self.body.update_hardware_state_auto()
        if self._tick % 10 == 0:
            snap = self.body.hardware_state
            self._body_history.append(HardwareStateSnapshot(
                cpu_percent=snap.cpu_percent,
                memory_percent=snap.memory_percent,
                battery_percent=snap.battery_percent,
                battery_charging=snap.battery_charging,
                cpu_temperature=snap.cpu_temperature,
                tick=self._tick,
                timestamp=time.time(),
                stress=snap.stress,
            ))
            if len(self._body_history) > 1000:
                self._body_history = self._body_history[-500:]
        return self._tick

    def update_body_state(self, **kwargs) -> HardwareStateSnapshot:
        snap = self.body.update_hardware_state(**kwargs)
        return snap

    def share_experience(
        self, concept_labels: List[str],
        experience_type: str = "interactive",
        action_label: Optional[str] = None,
        result_label: Optional[str] = None,
        causal_edges: Optional[List[Dict[str, Any]]] = None,
        novelty_impact: float = 1.0,
    ) -> SharedExperience:
        return self.sharing.create_experience(
            source_identity=self.identity,
            concept_labels=concept_labels,
            experience_type=experience_type,
            action_label=action_label,
            result_label=result_label,
            causal_edges=causal_edges,
            novelty_impact=novelty_impact,
        )

    def receive_experience(self, experience: SharedExperience) -> bool:
        return self.sharing.receive_experience(experience)

    def get_body_awareness(self) -> Dict[str, Any]:
        """获取身体感知状态 — '我此刻的身体状态如何'"""
        return {
            "identity": self.identity.to_dict(),
            "body": self.body.to_dict(),
            "modulation": self.cognition_modulation.get_modulated_params(),
            "tick": self._tick,
            "status": self._status,
        }

    def get_sharing_status(self) -> Dict[str, Any]:
        return self.sharing.get_peer_summary()

    def get_carrier_consciousness(self) -> Dict[str, Any]:
        """载体意识状态 — '我是谁，我有什么身体，我的认知如何被身体调制'"""
        return {
            "self_description": self.identity.self_description(),
            "carrier_type": self.identity.carrier_type.value,
            "carrier_name": self.identity.carrier_name,
            "fingerprint": self.identity.fingerprint,
            "birth_time": self.identity.birth_timestamp,
            "lifetime_ticks": self._tick,
            "action_space": self.body.get_action_space(),
            "perception_confidence": self.cognition_modulation.perception_confidence,
            "action_precision": self.cognition_modulation.action_precision,
            "effective_attention": self.cognition_modulation.get_modulated_params()["effective_attention"],
            "effective_exploration": self.cognition_modulation.get_modulated_params()["effective_exploration"],
            "hardware_stress": self.body.hardware_state.stress.value,
        }

    def get_status_report(self) -> Dict[str, Any]:
        return {
            "carrier_consciousness": self.get_carrier_consciousness(),
            "sharing": self.get_sharing_status(),
            "body": {
                "sensors": len(self.body.sensors),
                "actuators": len(self.body.actuators),
                "capabilities": [c.value for c in self.body.capabilities],
                "hardware_state": self.body.hardware_state.to_dict(),
            },
        }


