# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase
r"""天道确定性渲染管道 — 主类

渲染管道总管 (HyperFrames producer) — 端到端渲染管道

HyperFrames producer 流程:
  HTML → lint → validate → 元数据提取 → 变量验证 →
  producer() → frameCapture → encode → .mp4

Tiandao 管道:
  CognitiveState → lint(验证) → evaluate(KG/TF/NN) →
  multi_pass(静态+动态) → parallel_evaluate → render_output

三层错误策略 (HyperFrames):
  - orchestration throw (编排层抛异常)
  - evaluation result (评估层返回 {ok, error})
  - cleanup catch (清理层吞异常)
"""

from typing import Any, Dict, List, Optional

from common.L1_0_definitions.types.render.pipeline_types import RationalTimestep
from .render.pipeline.cache import RenderCache, CacheEntry
from .render.render_pipeline_core import (
    DeterministicSnapshot,
    MultiPassPipeline,
    ParallelEvaluator,
    FrameAdapter,
    PaintingFrameAdapter,
    CognitiveFrameAdapter,
    TripleEvaluationFrameAdapter,
)

__all__ = [
    "RationalTimestep",
    "RenderCache", "CacheEntry",
    "FrameAdapter", "PaintingFrameAdapter", "CognitiveFrameAdapter",
    "TripleEvaluationFrameAdapter", "DeterministicSnapshot",
    "MultiPassPipeline", "ParallelEvaluator",
    "RenderPipeline", "get_render_pipeline",
]


# ═══════════════════════════════════════════════════════
# 渲染管道总管 (HyperFrames producer)
# ═══════════════════════════════════════════════════════
import logging
_logger = logging.getLogger(__name__)
class RenderPipeline(ToolBase):
    """HyperFrames producer 等价物 — 端到端渲染管道

    HyperFrames producer 流程:
      HTML → lint → validate → 元数据提取 → 变量验证 →
      producer() → frameCapture → encode → .mp4

    Tiandao 管道:
      CognitiveState → lint(验证) → evaluate(KG/TF/NN) →
      multi_pass(静态+动态) → parallel_evaluate → render_output

    三层错误策略 (HyperFrames):
      - orchestration throw (编排层抛异常)
      - evaluation result (评估层返回 {ok, error})
      - cleanup catch (清理层吞异常)
    """

    def __init__(self, timestep: RationalTimestep = None):
        self.timestep = timestep or RationalTimestep.STANDARD_30()
        self.cache = RenderCache()
        self.snapshot = L3RenderPipelineSnapshot(self.timestep)
        self.pipeline = MultiPassPipeline()
        self.parallel = ParallelEvaluator(max_workers=3)
        self._adapters: Dict[str, FrameAdapter] = {}

    def register_adapter(self, adapter: FrameAdapter):
        self._adapters[adapter.adapter_id] = adapter
        adapter.init()

    def get_adapter(self, name: str) -> Optional[FrameAdapter]:
        return self._adapters.get(name)

    def prepare(self, input_state: dict) -> Dict[str, Any]:
        """HyperFrames lint+validate — 预检"""
        errors = []

        # 检查必要字段
        required = ["energy", "attention", "entropy"]
        missing = [k for k in required if k not in input_state]
        if missing:
            errors.append(f"missing required fields: {missing}")

        # 值域检查
        checks = [
            ("energy", 0.0, 1.0),
            ("attention", 0.0, 1.0),
            ("entropy", 0.0, 1.0),
        ]
        for name, lo, hi in checks:
            val = input_state.get(name)
            if val is not None and not (lo <= val <= hi):
                errors.append(f"{name}={val} out of range [{lo}, {hi}]")

        return {"valid": len(errors) == 0, "errors": errors, "state": input_state}

    def run_frame(self, frame: int, input_state: dict) -> Dict[str, Any]:
        """单帧渲染 — HyperFrames frameCapture

        流程: seek → snapshot → evaluate → cache
        """
        self.snapshot.next_frame()

        # 1. 缓存检查
        cached = self.cache.get({**input_state, "frame": frame})
        if cached:
            return {"frame": frame, "cached": True, "result": cached}

        # 2. 适配器 snapshot
        snapshots = {}
        for name, adapter in self._adapters.items():
            snapshots[name] = adapter.snapshot(frame)

        # 3. 并行评估 (KG/TF/NN)
        tasks = []
        if "triple_eval" in self._adapters:
            ad = self._adapters["triple_eval"]
            tasks.append({"name": "triple_eval", "fn": ad.render_frame,
                          "args": [frame]})

        results = self.parallel.parallel_evaluate(tasks) if tasks else []

        # 4. 缓存写入
        output = {
            "frame": frame,
            "time_s": self.timestep.frame_to_time(frame),
            "snapshots": snapshots,
            "evaluations": results,
        }
        self.cache.put({**input_state, "frame": frame}, output)

        return output

    def render_sequence(self, input_state: dict,
                        num_frames: int = 30) -> List[Dict[str, Any]]:
        """渲染帧序列 — HyperFrames producer()

        HyperFrames producer 流程:
          frameCapture → chunkEncode → output.mp4

        Tiandao 适配:
          run_frame × N → collect → return
        """
        frames = []
        for i in range(num_frames):
            result = self.run_frame(i, input_state)
            frames.append(result)

        # 内容哈希
        self.snapshot.update_content_hash(str(frames[-1] if frames else {}))

        return frames

    def cleanup(self):
        """HyperFrames cleanup — 清理层吞异常"""
        try:
            self.cache.invalidate_all()
        except Exception as e:
            _logger.warning("cleanup 操作失败: %s", e)
        try:
            self.parallel.shutdown()
        except Exception as e:
            _logger.warning("cleanup 操作失败: %s", e)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "timestep": str(self.timestep),
            "adapters": len(self._adapters),
            "cache": self.cache.stats,
            "signature": self.snapshot.content_sig,
            "parallel": self.parallel.stats,
            "frames": self.snapshot._frame_count,
        }


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_pipeline: Optional[RenderPipeline] = None


def get_render_pipeline() -> RenderPipeline:
    global _default_pipeline
    if _default_pipeline is None:
        _default_pipeline = RenderPipeline()
    return _default_pipeline

from common.L3_0_base.render.pipeline_core import L3RenderPipelineSnapshot
