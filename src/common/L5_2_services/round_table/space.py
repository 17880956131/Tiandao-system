# -*- coding: utf-8 -*-
"""
圆桌空间 — 系统间通讯的核心单例

所有 C4 系统共享一个圆桌空间实例，通过它进行消息传递。

运行模式:
1. 广播模式: publish(msg) → 所有订阅系统收到
2. 请求-响应: request(msg) → 指定系统响应
3. 轮值议长: 每轮选举一个议长，负责议程管理

用法:
    rt = get_round_table()
    rt.register_seat("tianwang", seat_id=1, domain="感知")
    rt.subscribe("tianwang", "perception.*")

    msg = RoundTableMessage(
        topic="perception.new_visual_data",
        from_system="tianwang",
        payload={"image_id": "img_001"},
    )
    rt.publish(msg)
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Dict, List, Optional

from common.L3_0_base.base.singleton.singleton import BaseSingleton

from common.L1_0_definitions.types.round_table.message_types import (
    ConsensusState,
    MessagePriority,
    RoundTableMessage
)
from .seat import Seat, SeatStatus

logger = logging.getLogger(__name__)

# 11 个 C4 系统的预设配置
C4_SYSTEM_SEATS: Dict[str, Dict[str, Any]] = {
    "tiandao":  {"seat_id": 0,  "domain": "认知、协调、全局",   "speaker_topic": "全局议程主持"},
    "tianwang": {"seat_id": 1,  "domain": "感知、数据流",       "speaker_topic": "感知数据协调"},
    "tianshu":  {"seat_id": 2,  "domain": "知识、记忆、推理",    "speaker_topic": "知识共享与对齐"},
    "tianbing": {"seat_id": 3,  "domain": "执行、操作、代理",    "speaker_topic": "任务执行协调"},
    "tianlao":  {"seat_id": 4,  "domain": "隔离、惩戒、管控",    "speaker_topic": "安全事件处置"},
    "tiandun":  {"seat_id": 5,  "domain": "防御、加密、保护",    "speaker_topic": "防御策略协调"},
    "tianmao":  {"seat_id": 6,  "domain": "主动防御、探测",      "speaker_topic": "主动响应决策"},
    "tiangui":  {"seat_id": 7,  "domain": "安全约束、规则",      "speaker_topic": "规则更新与合规"},
    "tianjie":  {"seat_id": 8,  "domain": "扫描、清洗、审计",    "speaker_topic": "系统健康审计"},
    "tiangong": {"seat_id": 9,  "domain": "建造、任务生成",      "speaker_topic": "工程任务规划"},
    "tianyan":  {"seat_id": 10, "domain": "轨迹、流安全、可视化", "speaker_topic": "全系统状态监控"},
}


class RoundTableSpace(BaseSingleton):
    """圆桌空间 — 系统间通讯的核心单例

    职责:
    - 管理所有 C4 系统的席位
    - 消息路由（发布/订阅 + 请求/响应）
    - 轮次管理与议长轮值
    - 共识机制

    线程安全: 所有公开方法都是线程安全的。
    """

    def __init__(self):
        if getattr(self, "_initialized", False):
            return
        self._initialized = True

        self._on_init()

    def _on_init(self) -> None:
        """初始化（由 BaseSingleton 保证只执行一次）"""
        # 席位注册表: system_name → Seat
        self._seats: Dict[str, Seat] = {}

        # 议题订阅表: topic_pattern → set(system_names)
        self._topic_subscribers: Dict[str, set] = {}

        # 轮次管理
        self._current_round: int = 0
        self._current_speaker: Optional[str] = None
        self._speaker_rotation: List[str] = []

        # 线程锁
        self._lock = threading.RLock()

        # 消息历史（最近1000条）
        from collections import deque
        self._history = deque(maxlen=1000)

        logger.info("[圆桌] 圆桌空间已初始化")

    # ── 席位管理 ──────────────────────────────────────────

    def register_seat(
        self,
        system_name: str,
        seat_id: Optional[int] = None,
        domain: str = "",
    ) -> Seat:
        """注册一个系统的席位

        如果 system_name 在 C4_SYSTEM_SEATS 预设中，自动填充 seat_id 和 domain。
        """
        with self._lock:
            if system_name in self._seats:
                logger.warning(f"[圆桌] 席位 {system_name} 已存在，跳过注册")
                return self._seats[system_name]

            # 从预设中获取配置
            preset = C4_SYSTEM_SEATS.get(system_name, {})
            if seat_id is None:
                seat_id = preset.get("seat_id", len(self._seats))
            if not domain:
                domain = preset.get("domain", "")

            seat = Seat(
                system_name=system_name,
                seat_id=seat_id,
                domain=domain,
            )
            self._seats[system_name] = seat

            # 加入议长轮值列表
            if system_name not in self._speaker_rotation:
                self._speaker_rotation.append(system_name)

            logger.info(
                f"[圆桌] 席位注册: {system_name}(#{seat_id}), 领域={domain}"
            )
            return seat

    def unregister_seat(self, system_name: str) -> bool:
        """注销席位"""
        with self._lock:
            if system_name not in self._seats:
                return False
            del self._seats[system_name]
            if system_name in self._speaker_rotation:
                self._speaker_rotation.remove(system_name)
            logger.info(f"[圆桌] 席位注销: {system_name}")
            return True

    def get_seat(self, system_name: str) -> Optional[Seat]:
        """获取席位"""
        with self._lock:
            return self._seats.get(system_name)

    def list_seats(self) -> List[str]:
        """列出所有已注册的系统名"""
        with self._lock:
            return list(self._seats.keys())

    def activate_seat(self, system_name: str) -> bool:
        """激活席位"""
        with self._lock:
            seat = self._seats.get(system_name)
            if seat:
                seat.activate()
                return True
            return False

    # ── 订阅管理 ──────────────────────────────────────────

    def subscribe(self, system_name: str, topic_pattern: str) -> bool:
        """让某系统订阅某议题模式"""
        with self._lock:
            seat = self._seats.get(system_name)
            if not seat:
                logger.warning(f"[圆桌] 订阅失败: {system_name} 未注册")
                return False
            seat.subscribe(topic_pattern)
            # 更新全局订阅表
            if topic_pattern not in self._topic_subscribers:
                self._topic_subscribers[topic_pattern] = set()
            self._topic_subscribers[topic_pattern].add(system_name)
            logger.debug(f"[圆桌] {system_name} 订阅: {topic_pattern}")
            return True

    def get_subscribers(self, topic: str) -> List[str]:
        """获取订阅了某议题的所有系统名"""
        with self._lock:
            result = []
            for pattern, systems in self._topic_subscribers.items():
                if Seat._match_topic(pattern, topic):
                    result.extend(systems)
            return list(set(result))

    # ── 消息路由 ──────────────────────────────────────────

    def publish(self, message: RoundTableMessage) -> int:
        """发布消息（广播模式）

        消息会投递给所有订阅了该议题且活跃的席位。
        返回投递成功的数量。
        """
        with self._lock:
            message.round = self._current_round
            self._history.append(message)

            delivered = 0
            for system_name, seat in self._seats.items():
                if system_name == message.from_system:
                    continue  # 不回投给发起者
                if seat.is_active and seat.is_subscribed(message.topic):
                    if seat.receive(message):
                        delivered += 1

            # 如果是定向消息，确保目标系统收到
            if message.to_systems:
                for target in message.to_systems:
                    if target == message.from_system:
                        continue
                    seat = self._seats.get(target)
                    if seat and seat.is_active:
                        if not message.has_response_from(target):
                            # 确保目标收到（即使没订阅）
                            if seat.receive(message):
                                delivered += 1

            logger.debug(
                f"[圆桌] 广播: {message.topic} "
                f"from={message.from_system} → {delivered} 系统收到"
            )
            return delivered

    def request(
        self,
        message: RoundTableMessage,
        timeout: float = 30.0,
    ) -> RoundTableMessage:
        """请求-响应模式

        发起请求，等待目标系统响应。
        返回更新了 responses 的原始消息。
        """
        with self._lock:
            message.round = self._current_round
            self._history.append(message)

            # 投递给目标系统
            if message.to_systems:
                for target in message.to_systems:
                    seat = self._seats.get(target)
                    if seat and seat.is_active:
                        seat.receive(message)
                        logger.debug(
                            f"[圆桌] 请求: {message.topic} "
                            f"from={message.from_system} → {target}"
                        )

        # 等待响应（简化版：同步等待）
        import time
        deadline = time.time() + timeout
        while time.time() < deadline:
            if message.to_systems:
                all_responded = all(
                    message.has_response_from(t) for t in message.to_systems
                )
                if all_responded:
                    break
            time.sleep(0.01)

        # 判断共识
        if message.to_systems:
            total = len(message.to_systems)
            responded = message.response_count
            if responded == total:
                message.consensus = ConsensusState.ACCEPTED
            elif responded > total / 2:
                message.consensus = ConsensusState.ACCEPTED  # 多数通过
            elif responded > 0:
                message.consensus = ConsensusState.REJECTED
            else:
                message.consensus = ConsensusState.TIMEOUT
        else:
            message.consensus = ConsensusState.INDIVIDUAL

        return message

    def respond(self, message: RoundTableMessage, system_name: str, data: Any) -> None:
        """对一条消息添加响应"""
        with self._lock:
            message.add_response(system_name, data)
            logger.debug(
                f"[圆桌] 响应: {system_name} → {message.topic} "
                f"({message.response_count}/{len(message.to_systems or [])})"
            )

    # ── 轮次管理 ──────────────────────────────────────────

    def advance_round(self) -> int:
        """推进一个轮次

        - 更新轮次编号
        - 轮值议长
        - 让所有席位处理待处理消息
        """
        with self._lock:
            self._current_round += 1

            # 轮值议长
            if self._speaker_rotation:
                idx = (self._current_round - 1) % len(self._speaker_rotation)
                self._current_speaker = self._speaker_rotation[idx]

            # 处理所有待处理消息
            for seat in self._seats.values():
                if seat.is_active:
                    seat.process_all()

            logger.debug(
                f"[圆桌] 轮次 {self._current_round}, "
                f"议长: {self._current_speaker}"
            )
            return self._current_round

    @property
    def current_round(self) -> int:
        with self._lock:
            return self._current_round

    @property
    def current_speaker(self) -> Optional[str]:
        with self._lock:
            return self._current_speaker

    # ── 共识机制 ──────────────────────────────────────────

    def check_consensus(
        self,
        message: RoundTableMessage,
        required_systems: List[str],
        level: str = "majority",
    ) -> ConsensusState:
        """检查共识

        Args:
            message: 要检查的消息
            required_systems: 需要参与的系统列表
            level: 共识级别 ("unanimous" | "majority" | "speaker")
        """
        with self._lock:
            total = len(required_systems)
            responded = sum(
                1 for s in required_systems if message.has_response_from(s)
            )

            if level == "unanimous":
                if responded == total:
                    message.consensus = ConsensusState.ACCEPTED
                else:
                    message.consensus = ConsensusState.REJECTED
            elif level == "majority":
                if responded > total / 2:
                    message.consensus = ConsensusState.ACCEPTED
                elif responded > 0:
                    message.consensus = ConsensusState.REJECTED
                else:
                    message.consensus = ConsensusState.TIMEOUT
            elif level == "speaker":
                # 议长裁定：只要有响应就算通过
                if responded > 0:
                    message.consensus = ConsensusState.ACCEPTED
                else:
                    message.consensus = ConsensusState.TIMEOUT

            return message.consensus

    # ── 状态查询 ──────────────────────────────────────────

    def get_status(self) -> Dict[str, Any]:
        """获取圆桌空间状态"""
        with self._lock:
            return {
                "round": self._current_round,
                "speaker": self._current_speaker,
                "seats": {
                    name: {
                        "seat_id": seat.seat_id,
                        "status": seat.status.value,
                        "domain": seat.domain,
                        "pending": seat.pending_count,
                        "stats": seat.stats,
                    }
                    for name, seat in self._seats.items()
                },
                "total_messages": len(self._history),
                "subscriptions": {
                    pattern: list(systems)
                    for pattern, systems in self._topic_subscribers.items()
                },
            }

    def get_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """获取最近的消息历史"""
        with self._lock:
            return [m.to_dict() for m in list(self._history)[-limit:]]

    # ── 批量初始化 ────────────────────────────────────────

    def register_all_c4_systems(self) -> int:
        """注册所有 11 个 C4 系统的席位

        自动注册并激活预设的 11 个系统。
        返回成功注册的数量。
        """
        count = 0
        for system_name, config in C4_SYSTEM_SEATS.items():
            seat = self.register_seat(
                system_name=system_name,
                seat_id=config["seat_id"],
                domain=config["domain"],
            )
            seat.activate()
            count += 1
        logger.info(f"[圆桌] 批量注册 {count} 个 C4 系统席位")
        return count


# ── 全局入口 ──────────────────────────────────────────

def get_round_table() -> RoundTableSpace:
    """获取圆桌空间单例"""
    return RoundTableSpace()
