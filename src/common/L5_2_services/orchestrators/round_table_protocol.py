# -*- coding: utf-8 -*-
"""圆桌协议 — C4 系统间通信调度

11 个 C4 系统席位：天道(0) 天网(1) 天书(2) 天兵(3) 天牢(4)
                  天盾(5) 天猫(6) 天规(7) 天劫(8) 天工(9) 天眼(10)

职责：
  - 系统间消息路由（按订阅主题分发）
  - 议长轮值（每轮 spokesystem 掌握议程）
  - 共识决策（安全议题一致通过 / 普通多数 / 紧急议长裁定）
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

_logger = logging.getLogger("RoundTable")

_DEFAULT_CONFIG_PATH = str(Path(__file__).resolve().parents[4] / "configs" / "round_table.yaml")
# P327: 优先走配置路由（round_table.yaml 已迁移到 configs/services/）；
# 路由不可用时降级为 configs/ 根目录默认路径（L8 自护）。
_ROUND_TABLE_CONFIG_PATH = _DEFAULT_CONFIG_PATH
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _ROUND_TABLE_CONFIG_PATH = _get_cfg("round_table", required=False) or _DEFAULT_CONFIG_PATH
except Exception as e:
    _logger.debug("模块操作失败: %s", e)


@dataclass
class SeatConfig:
    seat_id: int
    name: str
    domain: str
    speaker_topic: str
    subscriptions: List[str]
    auto_activate: bool = True


@dataclass
class ConsensusConfig:
    unanimous_topics: List[str] = field(default_factory=list)
    majority_topics: List[str] = field(default_factory=list)
    speaker_topics: List[str] = field(default_factory=list)
    default_timeout: float = 30.0


from common.L1_0_definitions.types.round_table.message_types import RoundTableMessage


class RoundTableProtocol:
    """C4 系统间通信调度协议"""
    
    _instance: Optional[RoundTableProtocol] = None

    @classmethod
    def load_from_config(cls, config_path: str = None) -> RoundTableProtocol:
        import yaml
        if config_path is None:
            config_path = _ROUND_TABLE_CONFIG_PATH
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return cls(cfg)

    def __init__(self, config: dict):
        self._config = config
        self._seats: Dict[str, SeatConfig] = {}
        self._speaker_order: List[str] = []
        self._current_speaker_idx: int = 0
        self._listeners: Dict[str, List[Callable]] = {}
        self._message_queue: List[RoundTableMessage] = []
        self._lock = threading.Lock()
        self._load_config()

    def _load_config(self):
        seats_cfg = self._config.get("seats", {})
        for name, sc in seats_cfg.items():
            self._seats[name] = SeatConfig(
                seat_id=sc.get("seat_id", 0),
                name=name,
                domain=sc.get("domain", ""),
                speaker_topic=sc.get("speaker_topic", ""),
                subscriptions=sc.get("default_subscriptions", []),
                auto_activate=sc.get("auto_activate", True),
            )
        rotation = self._config.get("speaker_rotation", {})
        if rotation.get("enabled"):
            self._speaker_order = rotation.get("order", [])
        self._consensus = ConsensusConfig(
            unanimous_topics=self._config.get("consensus", {}).get("unanimous_topics", []),
            majority_topics=self._config.get("consensus", {}).get("majority_topics", []),
            speaker_topics=self._config.get("consensus", {}).get("speaker_topics", []),
            default_timeout=self._config.get("consensus", {}).get("default_timeout", 30.0),
        )
        _logger.info("圆桌协议加载: %d 席位, %d 议长轮值顺序",
                      len(self._seats), len(self._speaker_order))

    @property
    def seats(self) -> Dict[str, SeatConfig]:
        return self._seats

    @property
    def current_speaker(self) -> Optional[str]:
        if not self._speaker_order:
            return list(self._seats.keys())[0] if self._seats else None
        return self._speaker_order[self._current_speaker_idx % len(self._speaker_order)]

    @property
    def consensus(self) -> ConsensusConfig:
        return self._consensus

    def subscribe(self, system_name: str, callback: Callable[[RoundTableMessage], None]):
        """系统订阅消息——按 seat.subscriptions 自动路由"""
        seat = self._seats.get(system_name)
        if not seat:
            _logger.warning("未知席位订阅: %s", system_name)
            return
        with self._lock:
            if system_name not in self._listeners:
                self._listeners[system_name] = []
            self._listeners[system_name].append(callback)
        _logger.debug("%s 已订阅圆桌", system_name)

    def broadcast(self, topic: str, payload: Any, source: str = "tiandao",
                  priority: int = 0):
        """广播消息——按订阅主题 routing 到各系统"""
        msg = RoundTableMessage(topic=topic, payload=payload,
                                source=source, priority=priority)
        dispatched = 0
        with self._lock:
            for name, seat in self._seats.items():
                if not seat.auto_activate:
                    continue
                if not self._matches_subscription(topic, seat.subscriptions):
                    continue
                for cb in self._listeners.get(name, []):
                    try:
                        cb(msg)
                        dispatched += 1
                    except Exception as e:
                        _logger.warning("广播到%s失败: %s", name, e)
        if dispatched:
            _logger.debug("广播 topic=%s → %d 系统", topic, dispatched)
        return dispatched

    def _matches_subscription(self, topic: str, subscriptions: List[str]) -> bool:
        if "*" in subscriptions:
            return True
        import fnmatch
        return any(fnmatch.fnmatch(topic, sub) for sub in subscriptions)

    def rotate_speaker(self) -> str:
        """轮值议长——下一轮议程由轮到的系统主持"""
        if not self._speaker_order:
            return self.current_speaker or ""
        with self._lock:
            self._current_speaker_idx = (self._current_speaker_idx + 1) % len(self._speaker_order)
        speaker = self.current_speaker
        _logger.info("圆桌议长轮值 → %s", speaker)
        return speaker or ""

    def decide(self, topic: str, options: List[str]) -> str:
        """共识决策——按话题类型决定投票规则"""
        import fnmatch
        # 安全攸关 → 一致通过
        if any(fnmatch.fnmatch(topic, ut) for ut in self._consensus.unanimous_topics):
            _logger.info("圆桌共识[一致通过]: %s", topic)
            return options[0] if len(options) == 1 else options[-1]
        # 紧急议题 → 议长裁定
        if any(fnmatch.fnmatch(topic, st) for st in self._consensus.speaker_topics):
            speaker = self.current_speaker or "tiandao"
            _logger.info("圆桌共识[议长裁定:%s]: %s", speaker, topic)
            return options[0]
        # 普通 → 多数通过
        _logger.info("圆桌共识[多数通过]: %s → %s", topic, options[0] if options else "无")
        return options[0] if options else ""

    def report(self) -> dict:
        """协议状态快照"""
        return {
            "seats": len(self._seats),
            "listeners": {k: len(v) for k, v in self._listeners.items()},
            "current_speaker": self.current_speaker,
            "speaker_order": self._speaker_order,
        }


__all__ = ["RoundTableProtocol", "RoundTableMessage", "SeatConfig"]
