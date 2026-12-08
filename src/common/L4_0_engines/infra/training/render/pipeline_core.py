# -*- coding: utf-8 -*-
from __future__ import annotations
# 提升归位记录（2026-07-07，P4-4c）：
#   原位置: common.L2_0_tools.training.render.pipeline_core
#   新位置: common.L4_0_engines.infra.training.render.pipeline_core  (本文件)
#   原因:   BaseModule 子类是行为类（渲染管道/评估器，有完整生命周期），应在 L4 引擎层
#   依赖:   pipeline_types 已回归 L1（common.L1_0_definitions.types.render），通过绝对路径导入
#   原 L2 路径已替换为薄壳重导出，向后兼容旧 import。
from common.L3_0_base import BaseModule
# [修复 2026-08-17 代码内部死引用专项] L3 base 真实类名：L3RenderPipelineSnapshot / MultiPassPipelinePipelineCore
from common.L3_0_base.render.pipeline_core import (
    L3RenderPipelineSnapshot,
    FrameAdapter,
    MultiPassPipelinePipelineCore,
)
r"""天道确定性渲染管道 — 核心渲染逻辑

包含:
- FrameAdapter 模式 (HyperFrames FrameAdapter) — L3 基类
- 确定性强渲染 (HyperFrames DeterministicSnapshot) — L3 基类
- 多阶段编译管道 (HyperFrames timingCompiler) — L3 基类
- 并行评估器 (HyperFrames parallelCoordinator)
"""

import hashlib
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from common.L1_0_definitions.types.render.pipeline_types import RationalTimestep


# ═══════════════════════════════════════════════════════
# 1. FrameAdapter 模式 (HyperFrames FrameAdapter)
# ═══════════════════════════════════════════════════════
# FrameAdapter 基类已从 L3_0_base.render.pipeline_core 导入


class PaintingFrameAdapter(FrameAdapter):
    """画图帧适配器 — HyperFrames GSAP FrameAdapter 等价物

    将天道的画图过程适配为帧接口:
      - init: 初始化画布
      - seek: 快进到第N笔
      - get_duration_frames: 返回总笔触数
    """

    def __init__(self, painting_session: Any = None):
        super().__init__("painting")
        self.session = painting_session
        self._strokes: List[dict] = []
        self._canvas_state: Optional[np.ndarray] = None

    def init(self):
        self._initialized = True
        self._current_frame = 0

    def set_strokes(self, strokes: List[dict]):
        self._strokes = strokes

    def get_duration_frames(self, timestep: RationalTimestep) -> int:
        return max(1, len(self._strokes))

    def seek(self, frame: int):
        self._current_frame = min(frame, len(self._strokes))

    def render_frame(self, frame: int, context: dict = None) -> Any:
        self.seek(frame)
        return f"stroke_{frame}/{len(self._strokes)}"

    def snapshot(self, frame: int = None) -> dict:
        if frame is not None:
            self.seek(frame)
        return {
            "frame": self._current_frame,
            "total_strokes": len(self._strokes),
            "progress": min(1.0, self._current_frame / max(1, len(self._strokes))),
            "adapter": self.adapter_id,
        }


class CognitiveFrameAdapter(FrameAdapter):
    """认知状态帧适配器 — 认知循环→帧接口

    将 cognitive_state_optimizer 的迭代过程适配为帧接口
    """

    def __init__(self, cognitive_state: dict = None):
        super().__init__("cognitive")
        self.state = cognitive_state or {}
        self._history: List[dict] = []

    def init(self):
        self._initialized = True
        self._current_frame = 0
        self._history.clear()

    def get_duration_frames(self, timestep: RationalTimestep) -> int:
        return max(1, len(self._history) + 1)

    def seek(self, frame: int):
        self._current_frame = min(frame, len(self._history))

    def record_state(self, state: dict):
        self._history.append(dict(state))

    def render_frame(self, frame: int, context: dict = None):
        self.seek(frame)
        if frame < len(self._history):
            return self._history[frame]
        return self.state

    def snapshot(self, frame: int = None) -> dict:
        if frame is not None:
            self.seek(frame)
        state = self._history[self._current_frame] if self._current_frame < len(self._history) else self.state
        return {
            "frame": self._current_frame,
            "energy": state.get("energy", 0.5),
            "attention": state.get("attention", 0.5),
            "entropy": state.get("entropy", 0.3),
            "clarity": state.get("clarity", 0.5),
            "adapter": self.adapter_id,
        }


class TripleEvaluationFrameAdapter(FrameAdapter):
    """三线评估帧适配器 — KG/TF/NN 评估→帧接口"""

    def __init__(self, evaluator: Any = None):
        super().__init__("triple_eval")
        self.evaluator = evaluator
        self._results: List[dict] = []

    def init(self):
        self._initialized = True
        self._current_frame = 0

    def get_duration_frames(self, timestep: RationalTimestep) -> int:
        return max(1, len(self._results))

    def seek(self, frame: int):
        self._current_frame = min(frame, len(self._results))

    def record_result(self, kg_score: float, tf_score: float, nn_score: float,
                      total: float, round_idx: int):
        self._results.append({
            "kg": kg_score, "tf": tf_score, "nn": nn_score,
            "total": total, "round": round_idx, "frame": len(self._results),
        })

    def snapshot(self, frame: int = None) -> dict:
        if frame is not None:
            self.seek(frame)
        if self._current_frame < len(self._results):
            return {
                **self._results[self._current_frame],
                "adapter": self.adapter_id,
            }
        return {"frame": self._current_frame, "adapter": self.adapter_id}


# ═══════════════════════════════════════════════════════
# 2. 确定性强渲染 (HyperFrames DeterministicSnapshot)
# ═══════════════════════════════════════════════════════
class L4TrainingRenderSnapshot(L3RenderPipelineSnapshot):
    """HyperFrames 确定性强渲染 — 帧量化 + 确定性种子

    HyperFrames 规则:
      - 禁止 Date.now()
      - 禁止未种子化的 Math.random()
      - 所有时间操作通过 quantizeTimeToFrame()
      - 帧索引基于有理数帧率

    Tiandao 适配:
      - 确定性 RNG (seeded)
      - 量化帧时间 (RationalTimestep)
      - 内容哈希 (SHA256)
      - 帧指纹 (frame fingerprinting)
    """

    def __init__(self, timestep: RationalTimestep = None,
                 seed: int = 42):
        super().__init__(pipeline_id="deterministic")
        self.timestep = timestep or RationalTimestep.STANDARD_30()
        self._rng = np.random.RandomState(seed)
        self._frame_count = 0
        self._content_hash = hashlib.sha256()

    def next_frame(self) -> int:
        """进入下一帧 — HyperFrames seekFrame 调用"""
        frame = self._frame_count
        self._frame_count += 1
        return frame

    def random(self, size=None) -> np.ndarray:
        """确定性随机数 — HyperFrames 禁止 Math.random()"""
        return self._rng.rand(*size) if size else self._rng.rand()

    def seed_random(self, seed: int):
        self._rng = np.random.RandomState(seed)

    def quantize_time(self, seconds: float) -> float:
        """HyperFrames quantizeTimeToFrame"""
        return self.timestep.quantized_time(seconds)

    def frame_index(self, seconds: float) -> int:
        return self.timestep.frame_index(seconds)

    def update_content_hash(self, data: Any):
        """内容哈希更新 — HyperFrames content signature"""
        self._content_hash.update(
            str(data).encode('utf-8') if not isinstance(data, bytes) else data
        )

    @property
    def content_sig(self) -> str:
        return self._content_hash.hexdigest()[:16]

    def reset(self):
        super().reset()
        self._frame_count = 0
        self._content_hash = hashlib.sha256()


# ═══════════════════════════════════════════════════════
# 3. 多阶段编译管道 (HyperFrames timingCompiler)
# ═══════════════════════════════════════════════════════
class MultiPassPipelinePipelineCoreL4(MultiPassPipelinePipelineCore):  # [修复 2026-08-17 代码内部死引用专项] 自引用基类改为 L3 MultiPassPipelinePipelineCore
    """HyperFrames 多阶段管道 — 静态Phase1 + 动态Phase2

    HyperFrames timingCompiler:
      Phase 1 (静态): 填补 data-end, data-has-audio 等属性 (不需要I/O)
      Phase 2 (动态): ffprobe获取媒体时长→注入 data-duration (需要I/O)
      Phase 3 (验证): lint + validate → 错误报告

    Tiandao:
      Phase 1 (静态) → 基线评估 (不需要外设)
      Phase 2 (动态) → 传感器校准 (需要手机端数据)
      Phase 3 (优化) → 参数调优
      Phase 4 (验证) → 三线收敛确认
    """

    def __init__(self):
        super().__init__()
        self._results: List[dict] = []
        self._error_strategy = "stop"  # "stop"|"continue"|"warn"

    def add_pass(self, name: str, fn: Callable,
                 requires_io: bool = False, is_optional: bool = False):
        """添加处理通 — HyperFrames Phase 注册"""
        super().add_pass(name, {"fn": fn, "requires_io": requires_io, "is_optional": is_optional})
        return self

    def run(self, input_data: Any) -> Dict[str, Any]:
        """HyperFrames compile() — 运行所有处理通"""
        context = dict(input_data) if isinstance(input_data, dict) else {"data": input_data}
        results = []
        errors = []

        for phase in self._passes:
            try:
                if phase["requires_io"]:
                    context = phase["fn"](**context)
                else:
                    context = phase["fn"](**context)

                results.append({
                    "phase": phase["name"],
                    "status": "ok",
                    "requires_io": phase["requires_io"],
                })
            except Exception as e:
                error = {"phase": phase["name"], "status": "error", "error": str(e)}
                errors.append(error)
                results.append(error)

                if self._error_strategy == "stop":
                    break
                elif self._error_strategy == "continue":
                    continue
                else:  # "warn"
                    continue

        return {
            "ok": len(errors) == 0,
            "passes_completed": len(results),
            "errors": errors,
            "context": context,
            "results": results,
        }

    def get_phase_names(self) -> List[str]:
        return [p["name"] for p in self._passes]


# ═══════════════════════════════════════════════════════
# 4. 并行评估器 (HyperFrames parallelCoordinator)
# ═══════════════════════════════════════════════════════
class L4RenderParallelEvaluator(BaseModule):
    """HyperFrames parallelCoordinator — 三线并行评估

    HyperFrames 模式:
      - frame范围→分发给多个worker并行渲染
      - 结果按顺序合并
      - 每个worker独立Puppeteer context

    Tiandao:
      - KG/TF/NN 三线并行评估
      - ThreadPoolExecutor(max_workers=3)
      - 结果合并到 EvaluationResult
    """

    def __init__(self, max_workers: int = 3):
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._call_count = 0
        self._error_count = 0

    def parallel_evaluate(self, tasks: List[dict]) -> List[dict]:
        """并行执行多个评估任务"""
        self._call_count += 1
        futures = {}
        for task in tasks:
            fn = task.get("fn")
            args = task.get("args", [])
            kwargs = task.get("kwargs", {})
            fut = self._executor.submit(fn, *args, **kwargs)
            futures[fut] = task

        results = []
        for fut in as_completed(futures):
            task = futures[fut]
            try:
                result = fut.result(timeout=120)
                results.append({
                    "line": task.get("name", "unknown"),
                    "ok": True,
                    "result": result,
                })
            except Exception as e:
                self._error_count += 1
                results.append({
                    "line": task.get("name", "unknown"),
                    "ok": False,
                    "error": str(e),
                })

        return sorted(results, key=lambda r: tasks.index(
            next(t for t in tasks if t.get("name") == r["line"]), 0
        ) if any(t.get("name") == r["line"] for t in tasks) else 999)

    def shutdown(self):
        self._executor.shutdown(wait=True)

    @property
    def stats(self) -> Dict[str, Any]:
        return {"calls": self._call_count, "errors": self._error_count}
