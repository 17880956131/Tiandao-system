# -*- coding: utf-8 -*-
"""
内存使用监控器 — 实时监控与泄漏检测
=====================================

功能：
  - 定期采样内存使用（CPU 和 GPU）
  - 检测内存泄漏（持续增长模式）
  - 记录内存峰值和趋势
  - 自动生成优化建议

用法：
    from memory_monitor import MemoryMonitor

    monitor = MemoryMonitor(sample_interval=1.0)
    monitor.start()

    # 训练过程...
    for step in range(100):
        train_step()

    report = monitor.get_report()
    print(report)
"""
from __future__ import annotations

import sys
import time
import threading
import psutil
from typing import Dict, Any, List, Optional, Tuple
from collections import deque
from dataclasses import dataclass, field


import logging
_logger = logging.getLogger(__name__)
def _sample_self_mem_win() -> Tuple[int, int]:
    """[P515 修复] Windows ctypes 直读自身内存（无 psutil）。

    psutil 查询在 Job Object 环境下可触发进程静默退出（P490 实证），
    本监控训练期持续采样，是高频雷点。返回 (WorkingSet, PagefileUsage)。
    """
    try:
        import ctypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        c = PROCESS_MEMORY_COUNTERS()
        c.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = (
            ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.c_size_t)
        hself = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(hself, ctypes.byref(c), c.cb):
            return int(c.WorkingSetSize), int(c.PagefileUsage)
    except Exception as e:
        _logger.warning("_sample_self_mem_win 操作失败: %s", e)
    return 0, 0


def _total_mem_win() -> int:
    """[P515 修复] Windows ctypes 读物理内存总量（无 psutil）。"""
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return int(m.ullTotalPhys)
    except Exception as e:
        _logger.warning("_total_mem_win 操作失败: %s", e)
    return 0


@dataclass
class MemorySample:
    """单次内存采样"""
    timestamp: float
    cpu_rss_mb: float
    cpu_vms_mb: float
    gpu_used_mb: Optional[float] = None
    gpu_total_mb: Optional[float] = None
    step: Optional[int] = None


class MemoryMonitor:
    """
    内存使用监控器。

    核心功能：
      - 定期采样 CPU/GPU 内存使用
      - 检测内存泄漏（基于滑动窗口的趋势分析）
      - 记录峰值和历史数据
      - 生成优化建议
    """

    def __init__(
        self,
        sample_interval: float = 1.0,
        window_size: int = 60,
        leak_threshold_mb: float = 500.0,
        peak_history_size: int = 10,
    ):
        self.sample_interval = sample_interval
        self.window_size = window_size
        self.leak_threshold_mb = leak_threshold_mb
        self.peak_history_size = peak_history_size

        self._samples: deque = deque(maxlen=window_size)
        self._peak_history: List[MemorySample] = []
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.RLock()
        self._current_step: Optional[int] = None

        self._has_gpu = False
        self._gpu_total_mb: Optional[float] = None
        self._detect_gpu()

        self._stats = {
            "total_samples": 0,
            "leak_detections": 0,
            "peak_count": 0,
            "avg_cpu_rss_mb": 0.0,
            "max_cpu_rss_mb": 0.0,
            "avg_gpu_used_mb": 0.0,
            "max_gpu_used_mb": 0.0,
        }

    def _detect_gpu(self):
        """检测 GPU 可用性"""
        try:
            import torch
            if torch.cuda.is_available():
                self._has_gpu = True
                total_bytes = torch.cuda.get_device_properties(0).total_memory
                self._gpu_total_mb = total_bytes / 1024**2
        except Exception:
            self._has_gpu = False

    def start(self):
        """启动监控线程"""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._monitor_loop,
            name="memory-monitor",
            daemon=True,
        )
        self._thread.start()

    def stop(self):
        """停止监控线程"""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def _monitor_loop(self):
        """监控主循环"""
        while not self._stop_event.is_set():
            self._sample()
            time.sleep(self.sample_interval)

    def _sample(self):
        """采样内存使用"""
        if sys.platform == "win32":
            # [P515 修复] Windows ctypes 直读（无 psutil 触发点）
            _rss, _vms = _sample_self_mem_win()
            cpu_rss_mb = _rss / 1024**2
            cpu_vms_mb = _vms / 1024**2
        else:
            process = psutil.Process()
            mem_info = process.memory_info()
            cpu_rss_mb = mem_info.rss / 1024**2
            cpu_vms_mb = mem_info.vms / 1024**2

        gpu_used_mb = None
        if self._has_gpu:
            try:
                import torch
                gpu_used_mb = torch.cuda.memory_allocated(0) / 1024**2
            except Exception as e:
                _logger.warning("_sample 操作失败: %s", e)

        sample = MemorySample(
            timestamp=time.time(),
            cpu_rss_mb=cpu_rss_mb,
            cpu_vms_mb=cpu_vms_mb,
            gpu_used_mb=gpu_used_mb,
            gpu_total_mb=self._gpu_total_mb,
            step=self._current_step,
        )

        with self._lock:
            self._samples.append(sample)
            self._stats["total_samples"] += 1
            self._update_stats(sample)
            self._update_peaks(sample)

    def _update_stats(self, sample: MemorySample):
        """更新统计信息"""
        self._stats["max_cpu_rss_mb"] = max(
            self._stats["max_cpu_rss_mb"], sample.cpu_rss_mb
        )
        n = self._stats["total_samples"]
        self._stats["avg_cpu_rss_mb"] = (
            self._stats["avg_cpu_rss_mb"] * (n - 1) + sample.cpu_rss_mb
        ) / n

        if sample.gpu_used_mb is not None:
            self._stats["max_gpu_used_mb"] = max(
                self._stats["max_gpu_used_mb"], sample.gpu_used_mb
            )
            self._stats["avg_gpu_used_mb"] = (
                self._stats["avg_gpu_used_mb"] * (n - 1) + sample.gpu_used_mb
            ) / n

    def _update_peaks(self, sample: MemorySample):
        """更新峰值历史"""
        if not self._peak_history or sample.cpu_rss_mb > self._peak_history[-1].cpu_rss_mb:
            self._peak_history.append(sample)
            if len(self._peak_history) > self.peak_history_size:
                self._peak_history = self._peak_history[-self.peak_history_size:]
            self._stats["peak_count"] += 1

    def set_step(self, step: int):
        """设置当前训练步骤"""
        with self._lock:
            self._current_step = step

    def get_current_usage(self) -> Dict[str, float]:
        """获取当前内存使用"""
        if sys.platform == "win32":
            # [P515 修复] Windows ctypes 直读（无 psutil 触发点）
            _rss, _vms = _sample_self_mem_win()
            _rss_mb, _vms_mb = _rss / 1024**2, _vms / 1024**2
        else:
            process = psutil.Process()
            mem_info = process.memory_info()
            _rss_mb = mem_info.rss / 1024**2
            _vms_mb = mem_info.vms / 1024**2

        result = {
            "cpu_rss_mb": _rss_mb,
            "cpu_vms_mb": _vms_mb,
        }

        if self._has_gpu:
            try:
                import torch
                result["gpu_used_mb"] = torch.cuda.memory_allocated(0) / 1024**2
                result["gpu_total_mb"] = self._gpu_total_mb
                result["gpu_utilization_pct"] = (
                    result["gpu_used_mb"] / result["gpu_total_mb"] * 100
                ) if result["gpu_total_mb"] else 0
            except Exception as e:
                _logger.warning("get_current_usage 操作失败: %s", e)

        return result

    def detect_leak(self, window_size: int = 30) -> Dict[str, Any]:
        """检测内存泄漏"""
        with self._lock:
            samples = list(self._samples)
            if len(samples) < window_size:
                return {"status": "insufficient_data", "message": "样本不足"}

            recent = samples[-window_size:]
            first = recent[0]
            last = recent[-1]

            cpu_growth = last.cpu_rss_mb - first.cpu_rss_mb
            gpu_growth = 0.0
            if first.gpu_used_mb is not None and last.gpu_used_mb is not None:
                gpu_growth = last.gpu_used_mb - first.gpu_used_mb

            duration = last.timestamp - first.timestamp
            cpu_rate = cpu_growth / duration if duration > 0 else 0
            gpu_rate = gpu_growth / duration if duration > 0 else 0

            is_leak = cpu_growth > self.leak_threshold_mb or gpu_growth > self.leak_threshold_mb

            if is_leak:
                self._stats["leak_detections"] += 1

            return {
                "status": "leak_detected" if is_leak else "normal",
                "cpu_growth_mb": round(cpu_growth, 2),
                "cpu_rate_mb_per_sec": round(cpu_rate, 2),
                "gpu_growth_mb": round(gpu_growth, 2),
                "gpu_rate_mb_per_sec": round(gpu_rate, 2),
                "duration_sec": round(duration, 2),
                "window_size": window_size,
                "is_leak": is_leak,
                "advice": self._generate_leak_advice(cpu_growth, gpu_growth),
            }

    def _generate_leak_advice(self, cpu_growth: float, gpu_growth: float) -> str:
        """生成内存泄漏优化建议"""
        if cpu_growth > self.leak_threshold_mb:
            return (
                "CPU 内存持续增长，可能存在内存泄漏。"
                "建议：检查张量未释放、缓存未清理、大对象引用等问题。"
                "启用 TensorPool 可减少内存分配碎片。"
            )
        if gpu_growth > self.leak_threshold_mb:
            return (
                "GPU 内存持续增长，可能存在显存泄漏。"
                "建议：检查 torch.Tensor 未释放、CUDA 内存未清空、"
                "使用 torch.cuda.empty_cache() 清理未使用显存。"
            )
        return "内存使用正常"

    def get_report(self) -> Dict[str, Any]:
        """获取完整报告"""
        leak_result = self.detect_leak()
        current = self.get_current_usage()

        return {
            "status": "running" if self._thread is not None and self._thread.is_alive() else "stopped",
            "has_gpu": self._has_gpu,
            "current": current,
            "stats": {
                **self._stats,
                "peak_cpu_rss_mb": self._peak_history[-1].cpu_rss_mb if self._peak_history else 0,
                "peak_time": self._peak_history[-1].timestamp if self._peak_history else 0,
            },
            "leak_detection": leak_result,
            "sample_count": len(self._samples),
            "recommendations": self._generate_recommendations(current, leak_result),
        }

    def _generate_recommendations(
        self, current: Dict[str, float], leak_result: Dict[str, Any]
    ) -> List[str]:
        """生成内存优化建议"""
        recommendations = []

        if sys.platform == "win32":
            # [P515 修复] Windows ctypes 读物理内存总量（无 psutil 触发点）
            _total = _total_mem_win()
        else:
            _total = psutil.virtual_memory().total
        cpu_usage_pct = (current["cpu_rss_mb"] / (_total / 1024**2)) * 100
        if cpu_usage_pct > 80:
            recommendations.append(
                f"CPU 内存使用率 {cpu_usage_pct:.1f}% 过高，"
                "建议：减小 batch_size、启用梯度检查点、清理无用缓存。"
            )

        if self._has_gpu and "gpu_utilization_pct" in current:
            gpu_pct = current["gpu_utilization_pct"]
            if gpu_pct > 90:
                recommendations.append(
                    f"GPU 显存使用率 {gpu_pct:.1f}% 过高，"
                    "建议：减小模型规模、使用混合精度训练、启用梯度检查点。"
                )
            elif gpu_pct < 50:
                recommendations.append(
                    f"GPU 显存使用率 {gpu_pct:.1f}% 较低，"
                    "建议：增大 batch_size、启用数据并行以提高 GPU 利用率。"
                )

        if leak_result.get("is_leak"):
            recommendations.append(leak_result["advice"])

        if not recommendations:
            recommendations.append("内存使用正常，无需优化。")

        return recommendations

    def get_trend(self, n: Optional[int] = None) -> List[Tuple[int, float]]:
        """获取内存使用趋势"""
        with self._lock:
            samples = list(self._samples)
            if n is not None:
                samples = samples[-n:]
            return [(i, s.cpu_rss_mb) for i, s in enumerate(samples)]

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


class MemoryUsageTracker:
    """
    轻量级内存使用追踪器（非线程版）。

    用于追踪单次操作的内存变化。
    """

    def __init__(self):
        self._start_rss = 0
        self._peak_rss = 0
        self._end_rss = 0
        # [P515 修复] 去 psutil.Process()（Job Object 下可触发静默退出）：
        # Windows ctypes 直读；非 Windows 惰性降级。
        self._psutil_proc = None

    def _rss_bytes(self) -> int:
        if sys.platform == "win32":
            _m = _sample_self_mem_win()
            return _m[0] if _m else 0
        try:
            import psutil
            if self._psutil_proc is None:
                self._psutil_proc = psutil.Process()
            return int(self._psutil_proc.memory_info().rss)
        except Exception:
            return 0

    def start(self):
        self._start_rss = self._rss_bytes()

    def sample(self):
        current = self._rss_bytes()
        self._peak_rss = max(self._peak_rss, current)

    def end(self):
        self._end_rss = self._rss_bytes()

    def get_diff(self) -> Dict[str, float]:
        return {
            "start_mb": self._start_rss / 1024**2,
            "end_mb": self._end_rss / 1024**2,
            "peak_mb": self._peak_rss / 1024**2,
            "diff_mb": (self._end_rss - self._start_rss) / 1024**2,
            "peak_diff_mb": (self._peak_rss - self._start_rss) / 1024**2,
        }

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end()


__all__ = ["MemoryMonitor", "MemoryUsageTracker"]
