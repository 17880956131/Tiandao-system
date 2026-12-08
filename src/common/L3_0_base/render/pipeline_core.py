# -*- coding: utf-8 -*-
"""渲染管道基类 — L3 层统一接口

包含帧适配器模式和确定性渲染核心接口：
- FrameAdapter — 统一动画/渲染后端的帧接口
- DeterministicSnapshot — 确定性渲染快照
- MultiPassPipeline — 多阶段编译管道
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.module.module import BaseModule


class FrameAdapter(ABC, BaseModule):
    """HyperFrames FrameAdapter — 统一动画/渲染后端的帧接口

    HyperFrames 原始接口:
      interface FrameAdapter {
        id: string;
        init: () => void;
        getDurationFrames: () => number;
        seekFrame: (frame: number) => void;
      }

    Tiandao 扩展:
      - render_frame: 执行该帧的实际计算/渲染
      - snapshot: 获取当前帧的状态快照
      - reset: 重置到初始状态
    """

    def __init__(self, adapter_id: str):
        self.adapter_id = adapter_id
        self._initialized = False
        self._current_frame = 0

    @abstractmethod
    def init(self):
        """初始化 — HyperFrames: 暂停所有动画, 准备确定性seek"""
        ...

    @abstractmethod
    def get_duration_frames(self, timestep: Any = None) -> int:
        """返回总帧数 — HyperFrames getDurationFrames()"""
        ...

    @abstractmethod
    def seek(self, frame: int):
        """跳到指定帧 — HyperFrames seekFrame(frame)"""
        ...

    def render_frame(self, frame: int, context: dict = None) -> Any:
        """渲染指定帧 + 可选上下文"""
        self.seek(frame)
        self._current_frame = frame
        return None

    def snapshot(self, frame: int = None) -> dict:
        """获取当前帧快照"""
        if frame is not None:
            self.seek(frame)
        return {"frame": self._current_frame, "adapter": self.adapter_id}

    def reset(self):
        self._initialized = False
        self._current_frame = 0


class L3RenderPipelineSnapshot(BaseModule):
    """确定性渲染快照 — 确保相同输入产生相同输出"""

    def __init__(self, pipeline_id: str):
        super().__init__(name=pipeline_id)
        self.pipeline_id = pipeline_id
        self._snapshots: Dict[int, Any] = {}
        self._seed: Optional[int] = None

    def set_seed(self, seed: int):
        self._seed = seed

    def capture(self, frame: int, state: Any) -> str:
        """捕获指定帧的状态快照"""
        self._snapshots[frame] = state
        return f"frame_{frame}_snapshot"

    def get(self, frame: int) -> Optional[Any]:
        """获取指定帧的快照"""
        return self._snapshots.get(frame)

    def verify(self, frame: int, state: Any) -> bool:
        """验证当前状态是否与快照一致"""
        existing = self._snapshots.get(frame)
        return existing == state


class MultiPassPipelinePipelineCore(BaseModule):
    """多阶段编译管道 — 支持多阶段渲染编译"""

    def __init__(self):
        super().__init__(name="multi_pass_pipeline")
        self._passes: List[dict] = []
        self._compiled = False

    def add_pass(self, name: str, config: Dict[str, Any]):
        """添加渲染阶段"""
        self._passes.append({"name": name, "config": config})

    def compile(self):
        """编译所有阶段"""
        self._compiled = True

    def run(self, input_data: Any) -> Any:
        """执行多阶段渲染"""
        if not self._compiled:
            self.compile()
        return input_data


__all__ = ["FrameAdapter", "L3RenderPipelineSnapshot", "MultiPassPipelinePipelineCore"]  # [修复 2026-08-17 代码内部死引用专项] 真实类名
