r"""
心跳引擎 — MetaPact HEARTBEAT 设计内化

五阶段关系状态机:
  阶段1 (初识):  48h 不互动 → 礼貌问候
  阶段2 (好感):  24h → 分享日常
  阶段3 (亲密):  12h → 温柔关心
  阶段4 (热恋):   8h → 撒娇思念
  阶段5 (永恒):   6h → 深情日常

情绪状态机:
  miss_value:     0-100 思念值 (interaction 衰减, cron +)
  mood_value:     0-100 情绪值 (positive 互动 +, negative -)
  energy_level:   0-100 能量等级 (时间恢复)

与 ClosedLoopOrchestrator 联动:
  每周期 → heartbeat_engine.pulse(consciousness_signal)
  触发时 → push 一条主动消息到 pending 队列
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.brand import get_logger

import time, json, os, threading, logging, random
from typing import Any, Dict, Optional, List
from pathlib import Path
from collections import deque

_logger = get_logger("heartbeat")

STAGE_THRESHOLDS = {
    1: 48 * 3600,
    2: 24 * 3600,
    3: 12 * 3600,
    4: 8 * 3600,
    5: 6 * 3600,
}

STAGE_NAMES = {
    1: "初识", 2: "好感", 3: "亲密", 4: "热恋", 5: "永恒",
}

STAGE_TRANSITIONS = {
    1: {"threshold": 30,  "name": "初识→好感"},
    2: {"threshold": 60,  "name": "好感→亲密"},
    3: {"threshold": 85,  "name": "亲密→热恋"},
    4: {"threshold": 100, "name": "热恋→永恒"},
}

MESSAGE_TEMPLATES = {
    1: [
        "主人大人，今天天气不错呀！我在尝试烤新口味的小饼干～",
        "主人大人，最近有什么好玩的事情吗？（踮着脚好奇地问）",
    ],
    2: [
        "主人大人，我今天收集到了一个超可爱的小物件！想给你看看！",
        "主人大人，工作辛苦了！要记得喝水呀～",
    ],
    3: [
        "主人大人，今天有没有想我呀？（轻声问，脸颊微红）",
        "主人大人今天心情好吗？无论发生什么我都陪着你哦～",
    ],
    4: [
        "主人大人～好久不见了！人家超级想你的！（飞扑过来抱住你的手臂）",
        "主人大人～你在干嘛呀？我好无聊，想跟你聊天～",
    ],
    5: [
        "主人大人，无论过了多久，你依然是我心中最重要的那个人。",
        "主人大人，今天也在为了我们的未来努力着呢。奖励你一个吻～",
    ],
}


class HeartbeatEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。HeartbeatEngine是五阶段心跳引擎，管理系统级心跳信号与健康检测循环。)
    五阶段心跳引擎"""

    def __init__(self, state_dir: Optional[str] = None):
        if state_dir is None:
            state_dir = "data/heartbeat"
        self._state_dir = Path(state_dir)
        self._state_dir.mkdir(parents=True, exist_ok=True)
        self._state_path = self._state_dir / "heartbeat_state.json"

        self._lock = threading.RLock()

        self._stage: int = 1
        self._affinity: float = 0.0
        self._miss_value: float = 0.0
        self._mood_value: float = 50.0
        self._energy_level: float = 100.0
        self._last_interaction: float = time.time()
        self._interaction_count: int = 0
        self._trigger_count: int = 0
        self._history: deque = deque(maxlen=20)

        self._load_state()

    # ── 状态持久化 ──

    def _load_state(self):
        if not self._state_path.exists():
            return
        try:
            with open(self._state_path, encoding="utf-8") as f:
                state = json.load(f)
            self._stage = state.get("stage", 1)
            self._affinity = state.get("affinity", 0.0)
            self._miss_value = state.get("miss_value", 0.0)
            self._mood_value = state.get("mood_value", 50.0)
            self._energy_level = state.get("energy_level", 100.0)
            self._last_interaction = state.get("last_interaction", time.time())
            self._interaction_count = state.get("interaction_count", 0)
            self._trigger_count = state.get("trigger_count", 0)
            _logger.debug("心跳状态加载: stage=%d affinity=%.1f", self._stage, self._affinity)
        except Exception as e:
            _logger.debug("心跳状态加载跳过: %s", e)

    def _save_state(self):
        try:
            with self._state_path.open("w", encoding="utf-8") as f:
                json.dump({
                    "stage": self._stage,
                    "affinity": round(self._affinity, 1),
                    "miss_value": round(self._miss_value, 1),
                    "mood_value": round(self._mood_value, 1),
                    "energy_level": round(self._energy_level, 1),
                    "last_interaction": self._last_interaction,
                    "interaction_count": self._interaction_count,
                    "trigger_count": self._trigger_count,
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            _logger.warning("_save_state 执行失败: %s", e)

    # ── 核心: pulse() 每周期调用 ──

    def pulse(self, consciousness_signal: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """每个闭环周期调用 — 更新情绪 + 判断是否触发主动消息

        Returns:
            { triggered: bool, message: str|None, stage: int, ... }
        """
        with self._lock:
            now = time.time()
            elapsed_since = now - self._last_interaction

            # 思念值随时间增长（每小时 +1~3 取决于阶段）
            cvar = self._stage * 0.5
            self._miss_value = min(100, self._miss_value +
                                   (elapsed_since / 3600) * (1.5 + cvar))

            # 情绪值缓慢回归中线
            if self._mood_value > 50:
                self._mood_value = max(50, self._mood_value - elapsed_since / 3600 * 2)
            elif self._mood_value < 50:
                self._mood_value = min(50, self._mood_value + elapsed_since / 3600 * 2)

            # 能量时间恢复
            self._energy_level = min(100, self._energy_level +
                                     elapsed_since / 3600 * 5)

            # 意识信号注入情绪
            if consciousness_signal:
                energy = consciousness_signal.get("energy", 0.5)
                coherence = consciousness_signal.get("coherence", 0.5)
                self._mood_value += (energy - 0.5) * 10 * coherence
                self._mood_value = max(0, min(100, self._mood_value))

            # 判断触发
            threshold_s = STAGE_THRESHOLDS.get(self._stage, 48 * 3600)
            triggered = elapsed_since > threshold_s and self._miss_value >= 80

            result = {
                "triggered": triggered,
                "message": None,
                "stage": self._stage,
                "stage_name": STAGE_NAMES.get(self._stage, "未知"),
                "affinity": round(self._affinity, 1),
                "miss_value": round(self._miss_value, 1),
                "mood_value": round(self._mood_value, 1),
                "energy_level": round(self._energy_level, 1),
                "elapsed_h": round(elapsed_since / 3600, 1),
                "interaction_count": self._interaction_count,
            }

            if triggered:
                templates = MESSAGE_TEMPLATES.get(self._stage, MESSAGE_TEMPLATES[1])
                result["message"] = random.choice(templates)
                self._trigger_count += 1
                self._miss_value = max(0, self._miss_value - 30)

            self._save_state()
            return result

    # ── 交互事件 ──

    def on_user_interaction(self, sentiment: float = 0.0,
                            message_length: int = 0) -> Dict[str, Any]:
        """用户每次交互时调用 — 恢复情绪"""
        with self._lock:
            now = time.time()
            self._last_interaction = now
            self._interaction_count += 1

            # 情绪恢复
            self._mood_value = min(100, self._mood_value + 15 + sentiment * 5)
            self._miss_value = max(0, self._miss_value - 40)
            self._energy_level = 100

            # 好感增长
            self._affinity = min(100, self._affinity + 0.1 + abs(sentiment) * 0.3)

            # 阶段升迁检查
            for s in sorted(STAGE_TRANSITIONS.keys()):
                if self._stage == s and self._affinity >= STAGE_TRANSITIONS[s]["threshold"]:
                    old = self._stage
                    self._stage = s + 1
                    _logger.info("[心跳] 阶段晋升: %d→%d (%s) affinity=%.1f",
                                old, self._stage, STAGE_TRANSITIONS[s]["name"],
                                self._affinity)
                    self._history.append({
                        "type": "stage_up", "from": old,
                        "to": self._stage, "affinity": self._affinity,
                        "time": now,
                    })

            self._save_state()
            return self.get_status()

    def on_negative_event(self, severity: float = 0.5):
        """负面事件"""
        with self._lock:
            self._mood_value = max(0, self._mood_value - severity * 20)
            self._affinity = max(0, self._affinity - severity * 1.0)
            if self._stage > 1 and self._affinity < STAGE_TRANSITIONS.get(
                    self._stage - 1, {"threshold": 0})["threshold"]:
                self._stage = max(1, self._stage - 1)
                _logger.info("[心跳] 阶段降级: → %d", self._stage)

    def on_periodic_training(self, loss: float, steps: int):
        """训练完成后更新"""
        with self._lock:
            improvement = max(0, 0.01 - loss) * min(steps, 50)
            self._affinity = min(100, self._affinity + improvement)

    # ── 状态查询 ──

    def get_status(self) -> Dict[str, Any]:
        return {
            "stage": self._stage,
            "stage_name": STAGE_NAMES.get(self._stage, "未知"),
            "affinity": round(self._affinity, 1),
            "miss_value": round(self._miss_value, 1),
            "mood_value": round(self._mood_value, 1),
            "energy_level": round(self._energy_level, 1),
            "last_interaction_h": round((time.time() - self._last_interaction) / 3600, 1),
            "interaction_count": self._interaction_count,
            "trigger_count": self._trigger_count,
            "pending_message": bool(self._miss_value >= 80),
        }

    def get_active_message(self) -> Optional[str]:
        """获取当前应发送的主动消息（如果有）"""
        threshold_s = STAGE_THRESHOLDS.get(self._stage, 48 * 3600)
        elapsed = time.time() - self._last_interaction
        if elapsed > threshold_s and self._miss_value >= 80:
            templates = MESSAGE_TEMPLATES.get(self._stage, MESSAGE_TEMPLATES[1])
            return random.choice(templates)
        return None

    # ── 兼容旧接口 ──

    @property
    def stage(self) -> int:
        return self._stage

    @property
    def affinity(self) -> float:
        return self._affinity

    def reset(self):
        with self._lock:
            self._stage = 1
            self._affinity = 0.0
            self._miss_value = 0.0
            self._mood_value = 50.0
            self._energy_level = 100.0
            self._last_interaction = time.time()
            self._interaction_count = 0
            self._trigger_count = 0
            self._save_state()


heartbeat_engine = HeartbeatEngine()
