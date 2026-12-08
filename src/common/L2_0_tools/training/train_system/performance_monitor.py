# -*- coding: utf-8 -*-
"""
训练性能监控器 — 步骤级瓶颈检测与优化建议
===========================================

功能：
  - 采集 train_step 中各阶段的耗时（数据加载、前向、损失计算、反向、优化、检查点等）
  - 滑动窗口统计，自动识别瓶颈组件
  - 基于瓶颈类型给出优化建议
  - 与 unified_training.yaml 配置联动

用法：
    from performance_monitor import PerformanceMonitor
    monitor = PerformanceMonitor(window_size=50)
    with monitor.scope("forward"):
        output = model(input)
    summary = monitor.get_bottleneck_summary()
"""
from __future__ import annotations

import time
import logging
from collections import deque, defaultdict
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field

_logger = logging.getLogger(__name__)


@dataclass
class StepProfile:
    """单步性能画像"""
    step: int
    phase_times: Dict[str, float] = field(default_factory=dict)
    total_time_ms: float = 0.0
    timestamp: float = 0.0


class PerformanceMonitor:
    """
    训练性能监控器。

    通过 context manager 或显式 API 记录各阶段耗时，
    维护滑动窗口统计，自动识别瓶颈。
    """

    # 阶段名称 -> 优化建议映射
    BOTTLENECK_ADVICE: Dict[str, str] = {
        "data_loading": "数据加载是瓶颈。建议：增加 DataLoader num_workers、启用 pin_memory、或优化预处理管道",
        "forward": "前向传播是瓶颈。建议：减小模型深度/宽度、启用 torch.compile、或使用动态深度控制",
        "loss_compute": "损失计算是瓶颈。建议：简化损失函数、减少辅助损失项、或调整损失权重",
        "backward": "反向传播是瓶颈。建议：启用梯度检查点、减小 batch_size、或冻结部分层",
        "optimizer_step": "优化器步进是瓶颈。建议：使用 SGD 替代 AdamW、减少参数数量、或启用 fused 优化器",
        "checkpoint_save": "检查点保存是瓶颈。建议：增大 checkpoint_interval、启用 async_checkpoint、或减少保存内容",
        "sensor_preprocess": "传感器预处理是瓶颈。建议：启用 feature_cache、降低 quality_check 频率、或使用批量预处理",
        "extension_modules": "扩展模块是瓶颈。建议：增大 extension_intervals、减少扩展模块数量、或异步执行",
    }

    def __init__(self, window_size: int = 50, slow_threshold_ms: float = 500.0):
        self.window_size = window_size
        self.slow_threshold_ms = slow_threshold_ms
        self._profiles: deque = deque(maxlen=window_size)
        self._current_profile: Optional[StepProfile] = None
        self._current_phase: Optional[str] = None
        self._phase_start: float = 0.0
        self._global_stats: Dict[str, Dict[str, float]] = defaultdict(
            lambda: {"total_ms": 0.0, "count": 0, "max_ms": 0.0, "min_ms": float("inf")}
        )
        self._enabled: bool = True

    def start_step(self, step: int) -> None:
        """开始记录新的训练步骤。"""
        if not self._enabled:
            return
        self._current_profile = StepProfile(step=step, timestamp=time.time())
        self._current_phase = None

    def end_step(self) -> Optional[StepProfile]:
        """结束当前训练步骤的记录。"""
        if not self._enabled or self._current_profile is None:
            return None
        if self._current_phase is not None:
            self.end_phase()
        profile = self._current_profile
        profile.total_time_ms = sum(profile.phase_times.values())
        self._profiles.append(profile)
        self._update_global_stats(profile)
        self._current_profile = None
        return profile

    def start_phase(self, name: str) -> None:
        """开始一个性能阶段（如 forward、backward）。"""
        if not self._enabled:
            return
        if self._current_phase is not None:
            self.end_phase()
        self._current_phase = name
        self._phase_start = time.perf_counter()

    def end_phase(self) -> Optional[float]:
        """结束当前性能阶段，返回耗时（毫秒）。"""
        if not self._enabled or self._current_profile is None or self._current_phase is None:
            return None
        elapsed_ms = (time.perf_counter() - self._phase_start) * 1000
        self._current_profile.phase_times[self._current_phase] = (
            self._current_profile.phase_times.get(self._current_phase, 0.0) + elapsed_ms
        )
        self._current_phase = None
        return elapsed_ms

    def scope(self, name: str):
        """Context manager 方式记录阶段耗时。"""
        return _PhaseScope(self, name)

    def _update_global_stats(self, profile: StepProfile) -> None:
        for phase, elapsed in profile.phase_times.items():
            stats = self._global_stats[phase]
            stats["total_ms"] += elapsed
            stats["count"] += 1
            stats["max_ms"] = max(stats["max_ms"], elapsed)
            stats["min_ms"] = min(stats["min_ms"], elapsed)

    def get_phase_stats(self, phase: str) -> Dict[str, float]:
        """获取指定阶段的滑动窗口统计。"""
        times = [p.phase_times.get(phase, 0.0) for p in self._profiles if phase in p.phase_times]
        if not times:
            return {}
        return {
            "avg_ms": sum(times) / len(times),
            "max_ms": max(times),
            "min_ms": min(times),
            "last_ms": times[-1],
            "count": len(times),
        }

    def get_bottleneck_summary(self, top_k: int = 3) -> Dict[str, Any]:
        """获取当前瓶颈分析摘要。"""
        if not self._profiles:
            return {"status": "no_data"}

        # 计算每个阶段的平均耗时占比
        phase_avgs: Dict[str, float] = {}
        for profile in self._profiles:
            for phase, elapsed in profile.phase_times.items():
                if phase not in phase_avgs:
                    phase_avgs[phase] = 0.0
                phase_avgs[phase] += elapsed
        total_time = sum(phase_avgs.values())
        for phase in phase_avgs:
            phase_avgs[phase] /= len(self._profiles)

        sorted_phases = sorted(phase_avgs.items(), key=lambda x: x[1], reverse=True)

        bottlenecks = []
        for phase, avg_ms in sorted_phases[:top_k]:
            pct = (avg_ms / total_time * 100) if total_time > 0 else 0
            is_slow = avg_ms > self.slow_threshold_ms
            advice = self.BOTTLENECK_ADVICE.get(phase, "该阶段耗时较高，建议检查具体实现")
            bottlenecks.append({
                "phase": phase,
                "avg_ms": round(avg_ms, 2),
                "percentage": round(pct, 1),
                "is_slow": is_slow,
                "advice": advice if is_slow or pct > 30 else None,
            })

        latest = self._profiles[-1]
        return {
            "status": "ok",
            "total_steps": len(self._profiles),
            "latest_step": latest.step,
            "latest_total_ms": round(latest.total_time_ms, 2),
            "bottlenecks": bottlenecks,
            "overall_advice": self._generate_overall_advice(bottlenecks),
        }

    def _generate_overall_advice(self, bottlenecks: List[Dict[str, Any]]) -> Optional[str]:
        """基于瓶颈列表生成整体优化建议。"""
        if not bottlenecks:
            return None
        top = bottlenecks[0]
        if top["percentage"] > 50:
            return f"主要瓶颈: {top['phase']} ({top['percentage']}%)。{top['advice']}"
        slow_phases = [b for b in bottlenecks if b["is_slow"]]
        if slow_phases:
            names = ", ".join(b["phase"] for b in slow_phases[:2])
            return f"慢阶段: {names}。建议逐一优化。"
        return None

    def get_step_times(self, n: Optional[int] = None) -> List[Tuple[int, float]]:
        """获取最近 N 步的总耗时列表。"""
        profiles = list(self._profiles)
        if n is not None:
            profiles = profiles[-n:]
        return [(p.step, p.total_time_ms) for p in profiles]

    def is_training_stuck(self, threshold_ms: float = 30000.0) -> bool:
        """检测训练是否卡住（最近一步耗时异常长）。"""
        if not self._profiles:
            return False
        return self._profiles[-1].total_time_ms > threshold_ms

    def reset(self) -> None:
        """重置所有统计。"""
        self._profiles.clear()
        self._current_profile = None
        self._current_phase = None
        self._global_stats.clear()

    def disable(self) -> None:
        self._enabled = False

    def enable(self) -> None:
        self._enabled = True

    def get_all_stats(self) -> Dict[str, Any]:
        """获取完整统计信息。"""
        return {
            "window_size": self.window_size,
            "total_profiles": len(self._profiles),
            "phase_stats": {phase: self.get_phase_stats(phase) for phase in self._global_stats},
            "bottleneck_summary": self.get_bottleneck_summary(),
        }


class _PhaseScope:
    """Context manager for performance phase recording."""

    def __init__(self, monitor: PerformanceMonitor, name: str):
        self.monitor = monitor
        self.name = name

    def __enter__(self):
        self.monitor.start_phase(self.name)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.monitor.end_phase()
        return False


__all__ = ["PerformanceMonitor", "StepProfile"]
