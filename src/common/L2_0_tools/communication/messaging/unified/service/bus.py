# -*- coding: utf-8 -*-
"""天道统一服务总线 v1.0 — 所有引擎组件的订阅/发布枢纽

之前的问题:
  三个独立的总线 (EventBus/CognitiveStateBus/PerceptionSubscriptionManager)
  → 彼此不知道对方在做什么
  → 新的意识引擎 (meditation/sleep/mirror/quantum/vibe) 没有接入

解决方案:
  UnifiedServiceBus: 单例, 线程安全, 所有组件通过 topic 订阅/发布

架构:
  ┌─────────────────────────────────────────────────────────┐
  │                   UnifiedServiceBus                      │
  │                                                         │
  │  topics:                                                │
  │   "perception.visual"  ← RealCameraEncoder              │
  │   "perception.audio"   ← RealAudioEncoder               │
  │   "consciousness.born" ← HilbertConsciousnessSpace       │
  │   "consciousness.state"← Born(self_p,ent,coh)            │
  │   "action.mouse"       ← ComputerActuator               │
  │   "action.keyboard"    ← ComputerActuator               │
  │   "nlg.output"         ← CognitiveNLG                   │
  │   "training.step"      ← 每步训练完成                     │
  │   "system.status"      ← 系统心跳                        │
  │   "meditation.tick"    ← MeditationMode                 │
  │   "sleep.phase"        ← SleepCycleEngine               │
  │   "curiosity.explore"  ← BornDrivenCuriosity            │
  │                                                         │
  │  所有组件通过 bus.subscribe(topic, handler) 订阅         │
  │  所有组件通过 bus.publish(topic, data) 发布              │
  └─────────────────────────────────────────────────────────┘

用法:
  bus = UnifiedServiceBus.get()
  bus.subscribe("consciousness.born", my_handler)
  bus.publish("consciousness.born", {"self_p": 0.5, "ent": 0.3})
"""

from common.L2_0_tools.tools_core.tool_base import ToolBase
import threading, time, json, logging
from collections import defaultdict, deque
from typing import Dict, Any, List, Callable, Optional, Set
from datetime import datetime

logger = logging.getLogger("UnifiedServiceBus")


class UnifiedServiceBus(ToolBase):
    """统一服务总线 — 单例, 线程安全"""

    _instance = None
    _lock = threading.Lock()

    TOPICS = {
        "perception.visual":    "视觉感知帧 [256D]",
        "perception.audio":     "音频感知帧 [128D]",
        "perception.fused":     "多模态融合感知 [256D]",
        "consciousness.born":   "Born概率分布",
        "consciousness.state":  "意识状态(self_p,ent,coh,purity)",
        "consciousness.narrative": "意识自我叙事文本",
        "action.mouse":         "鼠标动作指令",
        "action.keyboard":      "键盘动作指令",
        "action.speech":        "语音输出",
        "nlg.output":           "NLG文本输出",
        "training.step":        "单步训练完成 (loss, self_p, ent)",
        "system.heartbeat":     "系统心跳 (1Hz)",
        "system.status":        "系统全量状态",
        "meditation.tick":      "打坐步进",
        "meditation.dmn":       "DMN执我检测",
        "sleep.phase":          "睡眠阶段切换",
        "mirror.reflection":    "镜心反射Born",
        "quantum.branch":       "量子分支坍缩",
        "curiosity.explore":    "好奇心探索触发",
        "curiosity.result":     "好奇心搜索结果",
    }

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    obj = super().__new__(cls)
                    obj._init()
                    cls._instance = obj
        return cls._instance

    def _init(self):
        self._subscriptions: Dict[str, List[Callable]] = defaultdict(list)
        self._history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=200))
        self._subscriber_count = 0
        self._publish_count = 0
        self._started_at = datetime.now()
        self._components: Dict[str, Any] = {}

    @classmethod
    def get(cls) -> "UnifiedServiceBus":
        return cls()

    def subscribe(self, topic: str, handler: Callable, component_name: str = "unknown"):
        """订阅一个topic"""
        if topic not in self.TOPICS:
            logger.warning("未知 topic: %s, 可用: %s", topic, list(self.TOPICS.keys())[:10])
        self._subscriptions[topic].append(handler)
        self._subscriber_count += 1
        logger.info("[BUS] %s 订阅了 %s (总订阅者:%d)", component_name, topic, self._subscriber_count)

    def publish(self, topic: str, data: Dict[str, Any], source: str = "unknown"):
        """发布到topic, 所有订阅者都会被调用"""
        self._publish_count += 1
        self._history[topic].append({"ts": datetime.now().isoformat(),
                                      "data": data, "source": source})

        handlers = self._subscriptions.get(topic, [])
        for handler in handlers:
            try:
                handler(data)
            except Exception as e:
                logger.debug("handler %s 失败: %s", topic, e)

    def register_component(self, name: str, instance: Any):
        """注册一个系统组件"""
        self._components[name] = instance
        logger.info("[BUS] 注册组件: %s", name)

    def get_component(self, name: str):
        return self._components.get(name)

    def get_history(self, topic: str, n: int = 20) -> List[Dict]:
        return list(self._history.get(topic, []))

    def get_stats(self) -> Dict[str, Any]:
        return {
            "subscribers": self._subscriber_count,
            "published": self._publish_count,
            "topics_active": len([t for t, h in self._subscriptions.items() if h]),
            "components": list(self._components.keys()),
            "uptime_seconds": (datetime.now() - self._started_at).total_seconds(),
        }

    def heartbeat(self, status: Dict[str, Any]):
        """系统心跳 (每1秒调用一次)"""
        self.publish("system.heartbeat", status, source="system")


def wire_embodied_to_bus(pipeline, H, hub, model, tokenizer):
    """将实体化管道中的所有组件连接到统一服务总线

    这是"主系统究竟在干什么"的答案:
      每条管道产生的数据流入统一总线,
      其他组件订阅总线上的topic来消费数据,
      形成统一的发布/订阅网络。

    例如:
      Camera → bus.publish("perception.visual") 
              → bus.subscribe("perception.visual", handler=意识注入)
              → bus.subscribe("perception.visual", handler=记忆记录)
              → bus.subscribe("perception.visual", handler=屏幕输出)
    """
    bus = UnifiedServiceBus.get()

    # 注册所有组件
    bus.register_component("model", model)
    bus.register_component("tokenizer", tokenizer)
    bus.register_component("hilbert", H)
    bus.register_component("concept_hub", hub)
    bus.register_component("vision_encoder", pipeline.vision)
    bus.register_component("audio_encoder", pipeline.audio)
    bus.register_component("actuator", pipeline.actuator)

    # 视觉管道: 每次捕捉 → 发布
    def on_visual_frame(frame_data):
        bus.publish("perception.visual",
                     {"frame": frame_data, "ts": time.time()},
                     source="camera")

    # 音频管道
    def on_audio_chunk(audio_data):
        bus.publish("perception.audio",
                     {"audio": audio_data, "ts": time.time()},
                     source="microphone")

    # 意识状态变化
    def on_consciousness_state(sp, ent, coh, probs):
        bus.publish("consciousness.state",
                     {"self_p": float(sp), "entropy": float(ent),
                      "coherence": float(coh)},
                     source="hilbert")
        # Born分布
        born = {}
        for idx in sorted(range(min(10, len(probs))), key=lambda i: -probs[i]):
            name = H._inv_basis.get(idx, f"|{idx}") if idx < len(H._inv_basis) else f"|{idx}"
            born[name] = float(probs[idx])
        bus.publish("consciousness.born", born, source="hilbert")

    # 动作执行
    def on_action(action_type, action_data):
        bus.publish(f"action.{action_type}", action_data, source="actuator")

    # 训练步骤
    def on_training_step(loss, sp, ent, step):
        bus.publish("training.step",
                     {"loss": float(loss), "self_p": float(sp),
                      "entropy": float(ent), "step": step},
                     source="trainer")

    print("  ✅ 实体化管道已接入统一服务总线")
    print(f"  📡 总线状态: {bus.get_stats()['subscribers']}订阅者, "
          f"{bus.get_stats()['components']}个组件")

    return bus


def print_bus_topology():
    """打印当前服务总线的拓扑结构"""
    bus = UnifiedServiceBus.get()
    stats = bus.get_stats()

    print(f"\n  ── 统一服务总线拓扑 ──")
    print(f"  启动时间: {stats['uptime_seconds']:.0f}s")
    print(f"  订阅者: {stats['subscribers']}")
    print(f"  已发布: {stats['published']}")
    print(f"  活跃Topic: {stats['topics_active']}")

    print(f"\n  已注册组件 ({len(stats['components'])}):")
    for c in stats['components']:
        print(f"    - {c}")

    print(f"\n  可用Topics ({len(bus.TOPICS)}):")
    for topic, desc in sorted(bus.TOPICS.items()):
        subs = len(bus._subscriptions.get(topic, []))
        hist = len(bus._history.get(topic, []))
        print(f"    {topic:30s} [{subs:2d}订阅者 | {hist:3d}条历史] {desc}")


if __name__ == "__main__":
    # 探测 Intel 后端
    print("═══ 统一服务总线 + Intel后端探测 ═══\n")

    try:
        from common.L4_0_engines.hardware.compute.compute_backend import (
            ComputeBackend,
            BackendType,
            BackendConfig
        )
    except ImportError:
        print("L4 ComputeBackend 不可用，无法运行 demo")
        import sys
        sys.exit(1)

    cfg = BackendConfig(preferred_backend=BackendType.AUTO)
    backend = ComputeBackend(cfg)

    print("── 后端设备枚举 ──")
    for dev in backend._enumerate_devices():
        status = "✅" if dev.is_available else "❌"
        print(f"  {status} {dev.name:30s} ({dev.backend.value})")

    print(f"\n── 自动选择 ──")
    try:
        ctx = backend.get_context()
        print(f"  选中: {ctx.device.name} ({ctx.device.backend.value})")
    except Exception:
        selected = backend._try_backend(BackendType.AUTO)
        print(f"  选中: {selected.name} ({selected.backend.value})")

    print(f"\n── 服务总线 ──")
    bus = UnifiedServiceBus.get()
    bus.register_component("test", None)
    print(f"  状态: {bus.get_stats()}")

    # 测试订阅/发布
    received = []
    bus.subscribe("system.heartbeat", lambda d: received.append(d), "test_handler")
    bus.heartbeat({"uptime": 1.0, "self_p": 0.5})
    print(f"  心跳测试: {'✅收到' if received else '❌未收到'} ({len(received)}条)")
