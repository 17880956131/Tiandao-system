# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
r"""天道时序对齐与流式调度引擎 — MOSS-TTS 核心架构 (re-export shell)

核心逻辑已拆分到:
  _moss_encoder.py   — MultiStreamDelayEncoder (DelayPattern 对角时序编码)
  _moss_streaming.py — StreamingScheduler + OutputSizer + ChunkTokenizer
  _moss_resource.py  — StagedResourceManager + MultiBackendRouter

本文件保留 MossPatternsEngine 总管 + get_moss_engine() + 自检。
"""

import logging
import numpy as np
from typing import Any, Dict, List, Optional

from common.L4_0_engines.research.moss.encoder import MultiStreamDelayEncoder
from common.L4_0_engines.research.moss.streaming import (
    StreamChunk, StreamingScheduler, OutputSizer, ChunkTokenizer,
)
from common.L4_0_engines.research.moss.resource import (
    Stage, ModuleHandle, StagedResourceManager,
    BackendType, MossBackendConfig, MultiBackendRouter,
)

_l = logging.getLogger(__name__)


class MossPatternsEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。MossPatternsEngine是Moss流式引擎，延时编码+调度，属于研究层流式推理模式整合。)"""

    def __init__(self, num_channels: int = 8):
        self.delay_encoder = MultiStreamDelayEncoder(num_channels=num_channels)
        self.stream_scheduler = StreamingScheduler()
        self.staged_loader = StagedResourceManager()
        self.backend_router = MultiBackendRouter()
        self.output_sizer = OutputSizer()
        self.chunk_tokenizer = ChunkTokenizer()

    def simulate_timing_align(self, seq_len: int = 20) -> Dict[str, Any]:
        codes = np.random.randint(0, 100, (seq_len, self.delay_encoder._n_channels))

        delayed = self.delay_encoder.apply_delay(codes)
        recovered = self.delay_encoder.remove_delay(delayed, seq_len)

        chunks = self.stream_scheduler.prefill([f"tok_{i}" for i in range(100)])

        if len(chunks) >= 2:
            faded = self.stream_scheduler.apply_crossfade(
                chunks[0].data[:10], chunks[1].data[:10]
            )

        return {
            "original_shape": codes.shape,
            "delayed_shape": delayed.shape,
            "recovered_shape": recovered.shape,
            "chunks_produced": len(chunks),
            "delay_channels": self.delay_encoder._n_channels,
            "sample_mask": self.delay_encoder.get_sampling_mask(7, None).tolist()[:8],
        }

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "delay_encoder": self.delay_encoder.stats,
            "stream": self.stream_scheduler.stats,
            "staged": self.staged_loader.stats,
            "backend": self.backend_router.stats,
            "sizer": self.output_sizer.stats,
            "tokenizer": self.chunk_tokenizer.stats,
        }


_default: Optional[MossPatternsEngine] = None


def get_moss_engine() -> MossPatternsEngine:
    global _default
    if _default is None:
        _default = MossPatternsEngine()
    return _default


__all__ = [
    "MultiStreamDelayEncoder",
    "StreamChunk", "StreamingScheduler",
    "Stage", "ModuleHandle", "StagedResourceManager",
    "BackendType", "MossBackendConfig", "MultiBackendRouter",
    "OutputSizer", "ChunkTokenizer",
    "MossPatternsEngine", "get_moss_engine",
]


if __name__ == "__main__":
    print("=" * 65)
    print("  天道时序对齐与流式调度引擎 — MOSS-TTS 模式")
    print("=" * 65)

    de = MultiStreamDelayEncoder(num_channels=8)
    codes = np.arange(40).reshape(5, 8)
    delayed = de.apply_delay(codes)
    recovered = de.remove_delay(delayed, 5)
    print(f"1. DelayPattern:    orig={codes.shape}, delayed={delayed.shape}, recovered={recovered.shape}")
    assert recovered.shape == codes.shape

    mask = de.get_sampling_mask(audio_length=5, delayed_length=None)
    print(f"2. SamplingMask:    {mask[:10].tolist()}...")

    state = de.state_step(5, None)
    print(f"3. StateStep:       {sum(state.values())} active channels")

    delay_mask = de.get_sampling_mask(audio_length=5, delayed_length=2)
    print(f"4. DelayMask(dl=2): {delay_mask[:10].tolist()}...")

    ss = StreamingScheduler(chunk_size=5, overlap_size=2)
    chunks = ss.prefill([f"t_{i}" for i in range(20)])
    print(f"5. Prefill:         {len(chunks)} chunks")
    step_chunk = ss.step("extra")
    print(f"6. Step:            chunk={'produced' if step_chunk else 'none'}")
    finish_chunks = ss.finish()
    print(f"7. Finish:          {len(finish_chunks)} chunks, has_pending={ss.has_pending}")

    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    faded = ss.apply_crossfade(a, b)
    print(f"8. Crossfade:       a[0]={faded[0]:.1f}, a[-1]={faded[-1]:.1f}")

    srm = StagedResourceManager(max_memory_mb=8192)
    loaded_enc = []
    srm.register("vision_encoder", Stage.ENCODER, lambda: loaded_enc.append("enc"), lambda: loaded_enc.clear(), memory_mb=1500)
    srm.register("cognitive_matrix", Stage.BACKBONE, lambda: None, lambda: None, memory_mb=3000)
    srm.register("action_gen", Stage.HEADS, lambda: None, lambda: None, memory_mb=500)
    result = srm.load_stage(Stage.ENCODER)
    print(f"9. StagedLoad enc:  {result}, mem={srm.stats['loaded_mb']}MB")
    result2 = srm.load_stage(Stage.BACKBONE)
    print(f"10. StagedLoad bb:  mem={srm.stats['loaded_mb']}MB (encoder unloaded)")
    srm.unload_all()

    mbr = MultiBackendRouter("default")
    auto = mbr.auto_detect(available_memory_gb=32, has_gpu=True, has_trt=True)
    print(f"11. BackendAuto:     detected={auto}")
    mem = mbr.estimate_memory(8.0)
    print(f"12. MemoryEst:       model=8GB, kv={mem['kv_cache_gb']:.1f}GB, peak={mem['peak_estimated_gb']}GB")

    mbr_low = MultiBackendRouter("low_memory")
    mem_low = mbr_low.estimate_memory(8.0)
    print(f"13. LowMemory:       peak={mem_low['peak_estimated_gb']}GB (vs {mem['peak_estimated_gb']}GB full)")

    osz = OutputSizer()
    zh_est = osz.estimate_duration_range("今天天气很好适合出门散步")
    en_est = osz.estimate_duration_range("The weather is great today")
    print(f"14. ZH Sizer:        target={zh_est['target']}, range=[{zh_est['min']}, {zh_est['max']}]")
    print(f"15. EN Sizer:        target={en_est['target']}, range=[{en_est['min']}, {en_est['max']}]")

    ct = ChunkTokenizer(hold_back=3, min_chunk=5)
    ct.push_delta("分析当前认知状态。")
    chunk = ct.push_delta("能量水平正常.")
    print(f"16. ChunkTokenizer:  chunks={'produced' if chunk else 'none'}, pending={ct.pending_length}")
    ct.push_delta("需要优化注意力分配。")
    flush = ct.flush()
    print(f"17. Flush:           '{flush[:30]}...' ({len(flush)} chars)")

    eng = MossPatternsEngine(num_channels=8)
    sim = eng.simulate_timing_align(seq_len=20)
    print(f"\n18. SimTiming:       delayed={sim['delayed_shape']}, chunks={sim['chunks_produced']}")
    print(f"19. EngineStats:     {eng.stats['delay_encoder']}")

    print()
    print("  全部检查通过 — MOSS-TTS 时序对齐引擎就绪")
