"""
AdaptiveDataLoader 数据类型定义

纯数据类，无业务逻辑，供各层共享。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ResourceScore:
    mem_percent: float
    cpu_percent: float
    gpu_percent: float
    io_latency_ms: float
    timestamp: float = 0.0

    @property
    def max_pressure(self) -> float:
        return max(self.mem_percent, self.cpu_percent, self.gpu_percent)

    @property
    def is_overloaded(self) -> bool:
        return self.max_pressure > 95.0 or self.mem_percent > 97.0

    @property
    def is_saturated(self) -> bool:
        return self.max_pressure > 80.0

    @property
    def is_healthy(self) -> bool:
        return self.max_pressure < 75.0 and self.mem_percent < 80.0


@dataclass
class ChunkAttempt:
    chunk_size: int
    ok: bool
    throughput: float
    resource: ResourceScore
    duration_s: float


@dataclass
class ResourceProfile:
    ram_total_mb: float
    ram_available_mb: float
    gpu_vram_total_mb: float
    gpu_vram_free_mb: float
    cpu_cores: int
    has_cuda: bool

    def summary(self) -> str:
        parts = [f"RAM={self.ram_available_mb:.0f}/{self.ram_total_mb:.0f}MB"]
        if self.has_cuda:
            parts.append(f"VRAM={self.gpu_vram_free_mb:.0f}/{self.gpu_vram_total_mb:.0f}MB")
        return " ".join(parts)


@dataclass
class CorpusChunk:
    name: str
    source_group: str
    file_paths: List[str]
    est_samples: int
    quality_score: int
    language: str


@dataclass
class LoadPlan:
    chunk_size: int
    batch_size: int
    epochs_per_chunk: int
    total_chunks: int
    profile: ResourceProfile
    optimal_throughput: float = 0.0

    def summary(self) -> str:
        return (
            f"chunk={self.chunk_size} batch={self.batch_size} "
            f"throughput={self.optimal_throughput:.0f}samp/s "
            f"total_chunks={self.total_chunks}"
        )


@dataclass
class ChunkProgress:
    chunk_idx: int
    chunk_name: str
    epoch_completed: int
    train_loss: float
    val_loss: float
    val_accuracy: float
    elapsed_s: float
    samples: int


@dataclass
class CorpusSchedule:
    chunks: List[CorpusChunk] = field(default_factory=list)
    progress: List[ChunkProgress] = field(default_factory=list)
    current_chunk: int = 0
    global_epoch: int = 0
    started_at: float = 0.0

    def next_chunk(self) -> Optional[CorpusChunk]:
        if self.current_chunk >= len(self.chunks):
            return None
        c = self.chunks[self.current_chunk]
        self.current_chunk += 1
        return c

    def has_next(self) -> bool:
        return self.current_chunk < len(self.chunks)

    def remaining(self) -> int:
        return max(0, len(self.chunks) - self.current_chunk)

    def report(self) -> Dict[str, Any]:
        return {
            "total_chunks": len(self.chunks),
            "completed": self.current_chunk,
            "remaining": self.remaining(),
            "global_epoch": self.global_epoch,
            "progress": [
                {"name": p.chunk_name, "epoch": p.epoch_completed,
                 "loss": p.val_loss, "acc": p.val_accuracy}
                for p in self.progress[-10:]
            ],
        }


__all__ = [
    "ResourceScore", "ChunkAttempt", "ResourceProfile", "CorpusChunk",
    "LoadPlan", "ChunkProgress", "CorpusSchedule",
]
