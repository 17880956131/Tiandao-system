"""
AdaptiveDataLoader 数据类 — re-export 桥接
纯类型已下沉到 L1_0_definitions.types.adaptive.loader_types。
GlobalResourceMonitor 为有状态类，保留在 L5。
本文件保留向后兼容，禁止添加新逻辑。
"""

from common.L1_0_definitions.types.adaptive.loader_types import (
    ResourceScore,
    ChunkAttempt,
)

class GlobalResourceMonitorChunk:
    """资源监控器 — 保留 L5 有状态实现"""
    def __init__(self):
        self._history = []
        self._peak_mem = 0.0
        self._peak_cpu = 0.0

    def reset(self):
        self._history.clear()
        self._peak_mem = 0.0
        self._peak_cpu = 0.0

    def sample(self) -> ResourceScore:
        try:
            import psutil
            mem = psutil.virtual_memory()
            cpu = psutil.cpu_percent(interval=0.1)
            return ResourceScore(
                mem_percent=mem.percent,
                cpu_percent=cpu,
                gpu_percent=0.0,
                mem_mb=mem.used / (1024 * 1024),
                score=(mem.percent + cpu) / 2,
            )
        except Exception:
            return ResourceScore()

    @property
    def peak_mem(self) -> float:
        return self._peak_mem

    @property
    def peak_cpu(self) -> float:
        return self._peak_cpu


__all__ = ["ResourceScore", "ChunkAttempt",]