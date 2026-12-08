# -*- coding: utf-8 -*-
"""
自适应硬件加速管线 - 实时自适应编配器模块

实时视频编配 — 帧循环 + 延迟监控 + 自适应缩放

自适应逻辑:
  if avg_latency > 2× target_latency → 降级 tier
  if avg_latency < 0.5× target_latency → 升级 tier
  if avg_latency > 4× target_latency → 紧急降级 (最小分辨率)
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np

from common.L4_0_engines.hardware.compute.adaptive.compute.pipeline import (
    MultiDevicePipeline,
    AdaptiveComputeFingerprint,  # [修复 2026-08-17 代码内部死引用专项] 原 import HardwareFingerprint 不存在，实际符号为 AdaptiveComputeFingerprint
    PipelineTier,
    TIER_TABLE,
    select_tier,
)

logger = logging.getLogger("AdaptivePipeline")


class RealTimeAdaptiveOrchestrator(BaseModule):
    """
    (P37 审计：项目共61个Orchestrator类。RealTimeAdaptiveOrchestrator(L5)是实时视频编配器，帧循环+延迟监控+自适应缩放。与L4_0_engines中的RealTimeAdaptiveOrchestrator为重复实现，建议以L5版本为权威。)
    实时视频编配 — 帧循环 + 延迟监控 + 自适应缩放

    自适应逻辑:
      if avg_latency > 2× target_latency → 降级 tier
      if avg_latency < 0.5× target_latency → 升级 tier
      if avg_latency > 4× target_latency → 紧急降级 (最小分辨率)
    """

    def __init__(self, start_tier: Optional[PipelineTier] = None):
        self.fp = AdaptiveComputeFingerprint.probe()
        self.current_tier = start_tier or select_tier(self.fp)
        self.pipeline = MultiDevicePipeline(
            TIER_TABLE[self.current_tier], self.fp,
        )
        self._tier_label = self.current_tier.name
        self._running = False
        self._output_frames: List[np.ndarray] = []
        self._max_frames_stored = 300
        self._adaptive_cooldown = 30
        self._frames_since_adapt = 0
        self._stats: Dict[str, Any] = {
            "total_frames": 0, "tier_changes": 0,
            "emergency_downgrades": 0,
        }

    def start(self):
        self.pipeline.init_all()
        self._running = True
        logger.info("Pipeline started: %s → %s",
                    self.fp.summary(), self.current_tier.name)

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        result = self.pipeline.process_frame(frame)
        frame_out = result.get("frame_out", frame)
        self._output_frames.append(frame_out)
        if len(self._output_frames) > self._max_frames_stored:
            self._output_frames = self._output_frames[-self._max_frames_stored:]
        self._stats["total_frames"] += 1
        self._frames_since_adapt += 1
        self._maybe_adapt()
        return frame_out

    def _maybe_adapt(self):
        if self._frames_since_adapt < self._adaptive_cooldown:
            return
        self._frames_since_adapt = 0

        summary = self.pipeline.get_perf_summary()
        avg_ms = summary.get("total_ms", 50)
        target_ms = 1000.0 / TIER_TABLE[self.current_tier].target_fps

        if avg_ms > target_ms * 2.0:
            new = PipelineTier(max(self.current_tier.value - 1, 1))
            if new != self.current_tier:
                old = self.current_tier
                self.current_tier = new
                self._rebuild_pipeline()
                self._stats["tier_changes"] += 1
                if avg_ms > target_ms * 4.0:
                    self._stats["emergency_downgrades"] += 1
                logger.warning("Adapt ↓: %s → %s (%.0fms avg, target %.0fms)",
                               old.name, new.name, avg_ms, target_ms)

        elif avg_ms < target_ms * 0.5:
            new = PipelineTier(min(self.current_tier.value + 1, 6))
            if new != self.current_tier:
                old = self.current_tier
                self.current_tier = new
                self._rebuild_pipeline()
                self._stats["tier_changes"] += 1
                logger.info("Adapt ↑: %s → %s (%.0fms avg, target %.0fms)",
                            old.name, new.name, avg_ms, target_ms)

    def _rebuild_pipeline(self):
        self.pipeline = MultiDevicePipeline(
            TIER_TABLE[self.current_tier], self.fp,
        )
        self.pipeline.init_all()
        self._tier_label = self.current_tier.name

    def stream_video(self, output_path: str = "output.mp4",
                     fps: int = 20, fourcc: str = "mp4v") -> bool:
        if not self._output_frames:
            return False
        try:
            import cv2
            h, w = self._output_frames[0].shape[:2]
            writer = cv2.VideoWriter(
                output_path,
                cv2.VideoWriter_fourcc(*fourcc),
                fps, (w, h),
            )
            for f in self._output_frames:
                u8 = (np.clip(f, 0, 1) * 255).astype(np.uint8)
                if u8.shape[2] == 1:
                    u8 = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
                writer.write(u8)
            writer.release()
            logger.info("Video saved: %s (%d frames, %dx%d)",
                        output_path, len(self._output_frames), w, h)
            return True
        except Exception as e:
            logger.error("Video write failed: %s", e)
            return False

    def get_dashboard(self) -> Dict[str, Any]:
        perf = self.pipeline.get_perf_summary()
        cfg = TIER_TABLE[self.current_tier]
        return {
            "hardware": self.fp.summary(),
            "tier": str(self.current_tier.name),
            "config": cfg.label(),
            "target_fps": cfg.target_fps,
            "perf": perf,
            "stats": self._stats,
            "frames_buffered": len(self._output_frames),
        }


__all__ = [
    "RealTimeAdaptiveOrchestrator",
]
