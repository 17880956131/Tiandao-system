# -*- coding: utf-8 -*-
"""
自适应硬件加速管线 — NPU+GPU+CPU 协同光流世界模型

架构:
  HardwareCapabilityProber → 全量检测 CPU/GPU/NPU → 能力指纹
  PipelineTierConfig      → 6级配置: 从树莓派到8GPU超算
  MultiDevicePipeline      → YOLO(GPU)→光流(GPU)→DDIM(NPU)→认知矩阵(CPU)
  RealTimeAdaptiveOrchestrator → 帧循环+延迟监控+自适应缩放+回退

缩放维度 (全部自适应):
  - 分辨率:  64² → 128² → 256² → 512² → 1024²
  - DDIM步数: 5 → 10 → 20 → 50
  - 去噪模式:  flow_warp → edge_guided
  - 并行模式:  串行(无GPU) → GPU+CPU → GPU+NPU+CPU
  - YOLO频率:  每帧 → 每2帧 → 每5帧

用法:
  orch = RealTimeAdaptiveOrchestrator()
  orch.start()

  for frame in camera_frames:
      orch.process_frame(frame)

  orch.stream_video("output.mp4", fps=30)

输出:
  - 实时视频流 (可选OpenCV显示)
  - 认知矩阵状态日志
  - 硬件利用率仪表板
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L4_0_engines.hardware.compute.adaptive.compute._types import (
    DeviceCapability,
    AdaptiveComputeFingerprint,  # [修复 2026-08-17 代码内部死引用专项] 原 import HardwareFingerprint 不存在，实际符号为 AdaptiveComputeFingerprint
    PipelineTier,
    TierConfig,
    TIER_TABLE,
    TIER_BY_CAPABILITY,
)

import logging
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("AdaptivePipeline")


def select_tier(fp: AdaptiveComputeFingerprint) -> PipelineTier:
    base = TIER_BY_CAPABILITY.get(fp.capability, PipelineTier.LOW)
    if fp.ram_gb >= 32 and fp.cpu_cores >= 8:
        base = PipelineTier(max(base.value + 1, PipelineTier.MAXIMUM.value))
    if fp.gpu_vram_mb >= 8192:
        base = PipelineTier(max(base.value + 1, PipelineTier.MAXIMUM.value))
    if fp.gpu_count >= 2:
        base = PipelineTier(max(base.value + 1, PipelineTier.MAXIMUM.value))
    return base


# ═══ 3. 多设备计算管线 ═══

class MultiDevicePipeline(BaseModule):
    """
    GPU → YOLO检测 + 光流Farneback
    NPU → DDIM去噪 (单步)
    CPU → 认知矩阵更新 + 帧合成

    设备分配:
      GPU:    cv2.dnn (YOLO) + cv2.calcOpticalFlowFarneback
      NPU:    ddim_denoise_step (OpenVINO) — 仅当Level2已编译
      CPU:    认知矩阵更新 + warp/叠加 + 管理线程
    """

    def __init__(self, tier: TierConfig, fp: AdaptiveComputeFingerprint):
        self.tier = tier
        self.fp = fp
        self._npu_accel: Any = None
        self._ddim_engine: Any = None
        self._flow_bridge: Any = None
        self._scheduler: Any = None
        self._yolo_chain: Any = None
        self._initialized = False

        self._perf: Dict[str, deque] = {
            "yolo_ms": deque(maxlen=30),
            "flow_ms": deque(maxlen=30),
            "ddim_ms": deque(maxlen=30),
            "cognitive_ms": deque(maxlen=30),
            "total_ms": deque(maxlen=30),
        }
        self._frame_count: int = 0
        self._last_detections: List[Dict[str, Any]] = []

    def init_all(self) -> bool:
        try:
            self._init_scheduler()
            self._init_flow_bridge()
            self._init_detector()
            self._init_ddim_engine()
            if self.fp.npu_count > 0:
                self._init_npu_level2()
            self._initialized = True
            logger.info("Pipeline initialized: %s", self.tier.label())
            return True
        except Exception as e:
            logger.error("Pipeline init failed: %s", e)
            return False

    def _init_scheduler(self):
        try:
            from common.L4_1_models.resource_scheduler import get_resource_scheduler
            self._scheduler = get_resource_scheduler()
        except Exception as e:
            logger.warning("_init_scheduler 执行失败: %s", e)
            self._scheduler = None

    def _init_flow_bridge(self):
        try:
            from common.L4_0_engines.cognitive.integrations import create_bridge
            self._flow_bridge = create_bridge(
                "flow_cognitive_bridge",
                entity_dim=64, grid_cells=16,
            )
        except Exception as e:
            logger.warning("_init_flow_bridge 执行失败: %s", e)
            self._flow_bridge = None

    def _init_detector(self):
        try:
            from common.L4_0_engines.vision.yolo.vision.chain import YOLOVisionChain
            self._yolo_chain = YOLOVisionChain()
        except Exception as e:
            logger.debug("_init_detector 执行失败: %s", e)
            self._yolo_chain = None

    def _init_ddim_engine(self):
        h, w = self.tier.resolution
        try:
            from common.L4_0_engines.toolkit.thin_modules.diffusion.local_diffusion_engine import LocalDiffusionEngine
            self._ddim_engine = LocalDiffusionEngine(
                steps=max(self.tier.ddim_steps, 20),
                denoise_mode=self.tier.denoise_mode,
                img_h=h, img_w=w,
            )
        except Exception as e:
            logger.warning("_init_ddim_engine 执行失败: %s", e)
            self._ddim_engine = None

    def _init_npu_level2(self):
        try:
            from common.L4_0_engines.research.local.diffusion.benchmark import NPUOpenVINOAccelerator
            h, w = self.tier.resolution
            self._npu_accel = NPUOpenVINOAccelerator(device="NPU")
            self._npu_accel.compile_ddim_step(h=h, w=w)
        except Exception as e:
            logger.warning("_init_npu_level2 执行失败: %s", e)
            self._npu_accel = None

    def process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        单帧处理 — 分配设备, 执行, 计时, 返回结果
        """
        result: Dict[str, Any] = {"frame_out": frame, "detections": [],
                                   "flow": None, "timings": {}}

        if not self._initialized:
            self.init_all()
            if not self._initialized:
                return result

        t_start = time.perf_counter()

        frame_small = frame
        h_orig, w_orig = frame.shape[:2]
        target_h, target_w = self.tier.resolution
        if (h_orig, w_orig) != (target_h, target_w):
            try:
                import cv2
                frame_small = cv2.resize(frame, (target_w, target_h))
            except Exception as e:
                logger.warning("process_frame 执行失败: %s", e)

        # ── GPU任务1: YOLO检测 (可选节流) ──
        t_yolo = time.perf_counter()
        detections = self._last_detections
        if self._frame_count % self.tier.yolo_every_n_frames == 0:
            if self._yolo_chain is not None:
                try:
                    detections = self._yolo_chain.detect(frame_small)
                    if isinstance(detections, list):
                        self._last_detections = detections
                except Exception as e:
                    logger.debug("process_frame 执行失败: %s", e)
                    detections = []
        yolo_ms = (time.perf_counter() - t_yolo) * 1000
        result["detections"] = detections

        # ── GPU任务2: 光流计算 ──
        t_flow = time.perf_counter()
        flow_u, flow_v = self._compute_flow(frame_small)
        flow_ms = (time.perf_counter() - t_flow) * 1000

        # ── DDIM去噪 (NPU优先, CPU回退) ──
        t_ddim = time.perf_counter()
        frame_out = frame_small
        if self._ddim_engine is not None:
            try:
                self._ddim_engine.set_condition(frame_small, flow_u, flow_v)
                steps = self.tier.ddim_steps
                frame_out = self._ddim_engine.sample(steps=steps, method="ddim")
                if frame_out is None:
                    frame_out = frame_small
            except Exception as e:
                logger.warning("process_frame 执行失败: %s", e)
                frame_out = frame_small
        ddim_ms = (time.perf_counter() - t_ddim) * 1000

        # ── CPU任务: 认知矩阵更新 ──
        t_cog = time.perf_counter()
        if self._flow_bridge is not None and flow_u is not None:
            try:
                flow_field = np.stack([flow_u, flow_v], axis=-1)
                self._flow_bridge.inject_flow(
                    flow_field, frame_h=target_h, frame_w=target_w,
                )
                if detections:
                    self._flow_bridge.inject_detections(
                        detections, frame_h=target_h, frame_w=target_w,
                    )
            except Exception as e:
                logger.warning("process_frame 执行失败: %s", e)
        cog_ms = (time.perf_counter() - t_cog) * 1000

        total_ms = (time.perf_counter() - t_start) * 1000

        self._perf["yolo_ms"].append(yolo_ms)
        self._perf["flow_ms"].append(flow_ms)
        self._perf["ddim_ms"].append(ddim_ms)
        self._perf["cognitive_ms"].append(cog_ms)
        self._perf["total_ms"].append(total_ms)
        self._frame_count += 1

        result["frame_out"] = frame_out
        result["timings"] = {
            "yolo": round(yolo_ms, 1),
            "flow": round(flow_ms, 1),
            "ddim": round(ddim_ms, 1),
            "cognitive": round(cog_ms, 1),
            "total": round(total_ms, 1),
        }

        return result

    def _compute_flow(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        try:
            import cv2
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            if hasattr(self, '_prev_gray'):
                flow = cv2.calcOpticalFlowFarneback(
                    self._prev_gray, gray, None,
                    0.5, 3, 15, 3, 5, 1.2, 0,
                )
                self._prev_gray = gray
                return flow[:, :, 0], flow[:, :, 1]
            else:
                self._prev_gray = gray
                h, w = gray.shape
                return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32)
        except Exception as e:
            logger.warning("_compute_flow 执行失败: %s", e)
            h, w = frame.shape[:2]
            return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32)

    def get_perf_summary(self) -> Dict[str, Any]:
        def avg(q): return round(float(np.mean(list(q))), 1) if q else 0.0

        return {
            "frame": self._frame_count,
            "yolo_ms": avg(self._perf["yolo_ms"]),
            "flow_ms": avg(self._perf["flow_ms"]),
            "ddim_ms": avg(self._perf["ddim_ms"]),
            "cognitive_ms": avg(self._perf["cognitive_ms"]),
            "total_ms": avg(self._perf["total_ms"]),
            "fps_effective": round(1000.0 / max(avg(self._perf["total_ms"]), 1), 1),
            "capability": self.fp.capability.name,
        }


# ═══ 4. 实时自适应编配器已删除（重定向到L5） ═══
# RealTimeAdaptiveOrchestrator 现在从 L5 导入:
#   from common.L5_2_services.adaptive.compute.pipeline.adaptive import RealTimeAdaptiveOrchestrator


__all__ = [
    "DeviceCapability", "AdaptiveComputeFingerprint",
    "PipelineTier", "TierConfig", "TIER_TABLE",
    "TIER_BY_CAPABILITY", "select_tier",
    "MultiDevicePipeline",
]
