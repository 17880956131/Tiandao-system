from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.types.infra.command_bus_types import (
    ChannelCommand,
    CommandResult,
)

logger = logging.getLogger(__name__)

FEEDFORWARD_CHANNEL = "feedforward"
FEEDBACK_CHANNEL = "feedback"


class FrontBackCommandBus(BaseModule):

    def __init__(self, wave_belt: Any = None,
                  spatialclaw_agent: Any = None,
                  max_queue_per_channel: int = 128,
                  default_ttl_ms: float = 10000.0):
        self._belt = wave_belt
        self._agent = spatialclaw_agent
        self.max_queue_per_channel = max_queue_per_channel
        self.default_ttl_ms = default_ttl_ms

        self._channels: Dict[str, List[ChannelCommand]] = {
            FEEDFORWARD_CHANNEL: [],
            FEEDBACK_CHANNEL: [],
        }
        self._completed: List[CommandResult] = []
        self._command_counter: int = 0
        self._stats: Dict[str, Dict[str, int]] = {
            FEEDFORWARD_CHANNEL: {"sent": 0, "received": 0, "errors": 0},
            FEEDBACK_CHANNEL: {"sent": 0, "received": 0, "errors": 0},
        }

    def _next_id(self, prefix: str = "cmd") -> str:
        self._command_counter += 1
        return f"{prefix}_{self._command_counter}_{int(time.time() * 1000) % 100000}"

    def send_feedforward(self, source: str, target: str,
                           payload: Any, wave_band: str = "theta",
                           callback: Optional[Callable] = None,
                           ttl_ms: float = 0.0,
                           metadata: Optional[Dict] = None) -> ChannelCommand:
        return self._send(
            FEEDFORWARD_CHANNEL, source, target, payload,
            wave_band=wave_band, callback=callback,
            ttl_ms=ttl_ms, metadata=metadata,
        )

    def send_feedback(self, source: str, target: str,
                        payload: Any, wave_band: str = "beta",
                        callback: Optional[Callable] = None,
                        ttl_ms: float = 0.0,
                        metadata: Optional[Dict] = None) -> ChannelCommand:
        return self._send(
            FEEDBACK_CHANNEL, source, target, payload,
            wave_band=wave_band, callback=callback,
            ttl_ms=ttl_ms, metadata=metadata,
        )

    def _send(self, channel: str, source: str, target: str,
                payload: Any, wave_band: str = "",
                callback: Optional[Callable] = None,
                ttl_ms: float = 0.0,
                metadata: Optional[Dict] = None) -> ChannelCommand:
        ttl = ttl_ms if ttl_ms > 0 else self.default_ttl_ms
        priority = self._compute_channel_priority(channel, wave_band)

        cmd = ChannelCommand(
            command_id=self._next_id("fw" if channel == FEEDFORWARD_CHANNEL else "fb"),
            channel=channel, wave_band=wave_band,
            source=source, target=target,
            payload=payload, priority=priority,
            ttl_ms=ttl, sent_at=time.time() * 1000,
            callback=callback,
            metadata=metadata or {},
        )

        queue = self._channels[channel]
        queue.append(cmd)
        self._stats[channel]["sent"] += 1

        while len(queue) > self.max_queue_per_channel:
            queue.pop(0)

        return cmd

    def _compute_channel_priority(self, channel: str,
                                     wave_band: str) -> int:
        if channel == FEEDFORWARD_CHANNEL and wave_band == "theta":
            if self._belt:
                try:
                    stats = self._belt.get_wave_statistics()
                    theta_r = stats.get("theta_forward_ratio", 0)
                    if theta_r > 0.5:
                        return 1
                except Exception as e:
                    logger.warning("_compute_channel_priority 执行失败: %s", e)
            return 2

        if channel == FEEDBACK_CHANNEL and wave_band == "beta":
            if self._belt:
                try:
                    stats = self._belt.get_wave_statistics()
                    mem_u = stats.get("memory_update_avg", 0)
                    if mem_u > 0.5:
                        return 1
                except Exception as e:
                    logger.warning("_compute_channel_priority 执行失败: %s", e)
            return 2

        return 3

    def receive(self, channel: str, max_count: int = 8
                  ) -> List[CommandResult]:
        if channel not in self._channels:
            return []

        queue = self._channels[channel]
        results: List[CommandResult] = []
        now = time.time() * 1000

        dispatched: List[int] = []
        for i, cmd in enumerate(queue):
            if len(results) >= max_count:
                break
            if cmd.sent_at + cmd.ttl_ms < now:
                dispatched.append(i)
                continue

            latency = now - cmd.sent_at
            result = CommandResult(
                command_id=cmd.command_id,
                success=False, latency_ms=latency,
                channel=channel,
            )

            try:
                if cmd.callback:
                    output = cmd.callback(cmd.payload)
                    result.success = True
                    result.output = output
                self._stats[channel]["received"] += 1
            except Exception as e:
                result.success = False
                result.error = str(e)
                self._stats[channel]["errors"] += 1

            results.append(result)
            dispatched.append(i)

        for i in reversed(dispatched):
            if i < len(queue):
                queue.pop(i)

        self._completed.extend(results)
        return results

    def receive_all(self, max_per_channel: int = 4
                      ) -> Dict[str, List[CommandResult]]:
        return {
            FEEDFORWARD_CHANNEL: self.receive(FEEDFORWARD_CHANNEL, max_per_channel),
            FEEDBACK_CHANNEL: self.receive(FEEDBACK_CHANNEL, max_per_channel),
        }

    def bridge_spatialclaw(self, spatial_data: Any = None
                             ) -> Dict[str, Any]:
        results: Dict[str, Any] = {}

        if spatial_data is not None:
            self.send_feedforward(
                source="tianwang_visual",
                target="tiangong_action",
                payload=spatial_data,
                wave_band="theta",
                metadata={"task": "spatial_reasoning"},
            )

        self.send_feedback(
            source="tiangong_action",
            target="tianwang_visual",
            payload={"status": "action_complete", "confidence": 0.85},
            wave_band="beta",
            metadata={"phase": "post_action"},
        )

        dispatched = self.receive_all()
        results["feedforward"] = len(dispatched.get(FEEDFORWARD_CHANNEL, []))
        results["feedback"] = len(dispatched.get(FEEDBACK_CHANNEL, []))

        if self._agent and hasattr(self._agent, "run"):
            results["agent_aware"] = True

        return results

    def get_queue_statistics(self) -> Dict[str, Any]:
        return {
            "feedforward_queue": len(self._channels[FEEDFORWARD_CHANNEL]),
            "feedback_queue": len(self._channels[FEEDBACK_CHANNEL]),
            "feedforward_stats": dict(self._stats[FEEDFORWARD_CHANNEL]),
            "feedback_stats": dict(self._stats[FEEDBACK_CHANNEL]),
            "total_completed": len(self._completed),
            "wave_state": (
                self._belt.get_wave_statistics()
                if self._belt else {}
            ),
        }

    def get_statistics(self) -> Dict[str, Any]:
        return self.get_queue_statistics()


__all__ = [
    "FrontBackCommandBus", "ChannelCommand",
    "CommandResult",
    "FEEDFORWARD_CHANNEL", "FEEDBACK_CHANNEL",
]
