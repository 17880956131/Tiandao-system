"""
预设波值 vs 实际波值: 差异分析与可视化模块 - 分析器相关

包含 wire_wave_monitor_to_safety 和 create_wired_monitor
（WaveDiffVisualizer 已移至 visualizer.py）
"""
from __future__ import annotations
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from common.L1_0_definitions.constants.path_constants import DATA_DIR
from common.L1_0_definitions.types.wave_monitor import (
    CognitiveWaveState,
    WaveDiffResult,
)
from common.L4_0_engines.cognitive.wave_monitor.core import (
    CognitiveWaveDiffAnalyzer,
    CognitiveWaveMonitor
)
from common.L4_0_engines.cognitive.wave_monitor.visualizer import WaveDiffVisualizer

logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    HAS_MPL = True
except ImportError as e:
    logger.debug("analyzer 执行失败: %s", e)
    HAS_MPL = False


# WaveDiffVisualizer 已移至 cognitive_wave_monitor_visualizer.py
# 本文件仅保留 wire_wave_monitor_to_safety 和 create_wired_monitor

# ══════════════════════════════════════════════════════════════════
# 熵值紧急回调 — cognitive_wave_monitor → autonomous_safety_protocol
# ══════════════════════════════════════════════════════════════════

def wire_wave_monitor_to_safety(
    monitor: "CognitiveWaveMonitor",
    safety_protocol: Optional[Any] = None,
    hibernation_manager: Optional[Any] = None,
    entropy_spike_threshold: float = 0.45,
    energy_spike_threshold: float = 0.50,
) -> Callable:
    """
    将 CognitiveWaveMonitor 的告警回调连接到 AutonomousSafetyProtocol 的紧急休眠。

    当检测到 entropy_drift > 阈值 或 energy_drift > 阈值:
      → MODERATE: enter(MINIMAL, reason, wake_conditions)
      → SEVERE:   enter(PARTIAL, reason, wake_conditions)
      → 连续3次SEVERE → enter(FULL, reason)

    回调自动触发, 无需手动调用。

    用法:
      monitor = CognitiveWaveMonitor(alert_cb=wire_wave_monitor_to_safety(monitor, protocol))
    """
    severe_count = {"value": 0}

    def _on_wave_anomaly(
        anomaly_flags: List[str], overall: float, object_label: str,
    ):
        nonlocal severe_count

        hm = hibernation_manager
        if hm is None and safety_protocol is not None:
            hm = getattr(safety_protocol, 'hibernation', None)

        if hm is None:
            try:
                from common.L4_0_engines.safety.protocol import (
                    HibernationLevel, HibernationManager,
                )
                hm = HibernationManager()
            except Exception as e:
                logger.warning("_on_wave_anomaly 执行失败: %s", e)
                return

        HibernationLevel = type(hm._current_level) if hasattr(hm, '_current_level') else None
        if HibernationLevel is None:
            try:
                from common.L4_0_engines.safety.protocol import HibernationLevel
            except Exception as e:
                logger.warning("_on_wave_anomaly 执行失败: %s", e)
                return

        reason = f"cognitive_wave_entropy_spike:{object_label} deviation={overall:.3f}"
        if not anomaly_flags:
            return

        has_entropy = any("熵" in f for f in anomaly_flags)
        has_energy = any("能量" in f for f in anomaly_flags)
        has_collapse = any("崩塌" in f for f in anomaly_flags)

        if has_entropy or has_collapse:
            severe_count["value"] += 1

        if severe_count["value"] >= 3:
            hm.enter(getattr(HibernationLevel, 'FULL', 3),
                     f"cognitive_emergency:{reason}")
            severe_count["value"] = 0
        elif has_collapse or overall > 0.60:
            hm.enter(getattr(HibernationLevel, 'PARTIAL', 2), reason)
        elif has_entropy or has_energy:
            hm.enter(getattr(HibernationLevel, 'MINIMAL', 1),
                     reason, wake_conditions=["entropy_normalized", "timeout_60s"])

    return _on_wave_anomaly


def create_wired_monitor(
    safety_protocol: Optional[Any] = None,
    chart_dir: str = None,
) -> "CognitiveWaveMonitor":
    """
    创建已连接到安全协议的波值监控器。
    别名: CognitiveWaveMonitor(alert_cb=wire_wave_monitor_to_safety(monitor, protocol))
    """

    monitor = CognitiveWaveMonitor.__new__(CognitiveWaveMonitor)
    monitor._analyzer = CognitiveWaveDiffAnalyzer()
    monitor._visualizer = None
    monitor._chart_dir = chart_dir or str(DATA_ROOT / "charts")
    monitor._active_preset = None
    monitor._active_label = ""
    monitor._step_count = 0

    cb = wire_wave_monitor_to_safety(monitor, safety_protocol=safety_protocol)
    monitor._analyzer._alert_cb = cb

    return monitor


__all__ = [
    "WaveDiffVisualizer",
    "wire_wave_monitor_to_safety",
    "create_wired_monitor",
]
