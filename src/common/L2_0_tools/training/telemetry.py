# -*- coding: utf-8 -*-
r"""
训练遥测 — 全局单例数据收集器，供 SSE 端点实时推送

数据来源:
  - PhysicalDataTrainer.step() → TrainStepMetrics
  - DualLineTrainingOrchestrator.run_step() → DualLineStepMetrics
  - TiandaoSystem.get_status() → 模块/认知/KG
  - DeviceManager.get_status_report() → 设备状态
  - MemoryPreloader.report → 记忆/KG/状态

推送结构:
  {
    "training": { steps, loss, consistency, source, ... },
    "dual_line": { cross_consistency, web_queries, ... },
    "system":   { modules, cognitive, kg, ... },
    "devices":  { active, total, cameras, ... },
    "memory":   { memories, kg_nodes, state_tick },
    "architecture": { nodes, edges, pulse },
    "timeline": [{ step, loss, time }..最后20条]
  }
"""

from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import time
import threading
from typing import Any, Dict, List, Optional

from ._types import TelemetrySnapshot


class TrainingTelemetry(ToolBase):
    """全局单例 — 被训练循环和编排器写入，被 SSE 端点读取"""

    def __init__(self):
        self._lock = threading.Lock()
        self._snapshot = TelemetrySnapshot()
        self._timeline: List[Dict[str, Any]] = []
        self._max_timeline = 50
        self._start_time = time.time()
        self._injection_count = 0
        self._arch_pulse = 0.0

    # ── 写入接口 (训练循环调用) ──

    def update_train_step(self, step: int, loss: float, consistency: float,
                          source: str = "synthetic", samples: int = 0):
        with self._lock:
            self._snapshot.training_steps = step
            self._snapshot.training_loss = round(loss, 4)
            self._snapshot.training_consistency = round(consistency, 4)
            self._snapshot.training_source = source
            self._snapshot.training_samples = samples
            self._snapshot.uptime_s = round(time.time() - self._start_time, 1)
            self._timeline.append({
                "step": step,
                "loss": round(loss, 4),
                "consistency": round(consistency, 4),
                "source": source,
                "time": round(time.time() - self._start_time, 1),
            })
            if len(self._timeline) > self._max_timeline:
                self._timeline = self._timeline[-self._max_timeline:]
            self._arch_pulse = (self._arch_pulse + 0.05) % 1.0

    def update_dual_line(self, cross_consistency: float, web_queries: int,
                         triple_passed: int = 0):
        with self._lock:
            self._snapshot.dual_cross_consistency = round(cross_consistency, 4)
            self._snapshot.dual_web_queries += web_queries
            self._snapshot.dual_triple_passed += triple_passed

    def update_system(self, modules: int, cognitive: bool, kg: bool):
        with self._lock:
            self._snapshot.system_modules = modules
            self._snapshot.system_cognitive = cognitive
            self._snapshot.system_kg = kg

    def update_devices(self, active: int, total: int, camera: bool = False):
        with self._lock:
            self._snapshot.devices_active = active
            self._snapshot.devices_total = total
            self._snapshot.camera_active = camera

    def update_memory(self, memories: int, kg_nodes: int, state_tick: int):
        with self._lock:
            self._snapshot.memory_count = memories
            self._snapshot.kg_nodes = kg_nodes
            self._snapshot.state_tick = state_tick

    def notify_weight_injection(self, count: int = 1):
        with self._lock:
            self._injection_count += count
            self._snapshot.weight_injections = self._injection_count

    # ── 读取接口 (SSE 端点调用) ──

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            s = self._snapshot
            return {
                "training": {
                    "steps": s.training_steps,
                    "loss": s.training_loss,
                    "consistency": s.training_consistency,
                    "source": s.training_source,
                    "samples": s.training_samples,
                },
                "dual_line": {
                    "cross_consistency": s.dual_cross_consistency,
                    "web_queries": s.dual_web_queries,
                    "triple_passed": s.dual_triple_passed,
                },
                "system": {
                    "modules": s.system_modules,
                    "cognitive": s.system_cognitive,
                    "kg": s.system_kg,
                    "uptime_s": s.uptime_s,
                },
                "devices": {
                    "active": s.devices_active,
                    "total": s.devices_total,
                    "camera": s.camera_active,
                },
                "memory": {
                    "memories": s.memory_count,
                    "kg_nodes": s.kg_nodes,
                    "state_tick": s.state_tick,
                },
                "injections": s.weight_injections,
                "architecture": {
                    "pulse": round(self._arch_pulse, 3),
                    "node_count": max(5, s.system_modules),
                },
                "timeline": list(self._timeline),
            }


# 全局单例
_TELEMETRY: Optional[TrainingTelemetry] = None


def get_telemetry() -> TrainingTelemetry:
    global _TELEMETRY
    if _TELEMETRY is None:
        _TELEMETRY = TrainingTelemetry()
    return _TELEMETRY


__all__ = ["TrainingTelemetry", "TelemetrySnapshot", "get_telemetry"]
