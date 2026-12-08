# -*- coding: utf-8 -*-
"""实时视觉推理引擎 - Real-Time Visual Inference Engine

整合光流预测、高效图像生成和时空一致性建模，解决三大痛点：
1. 光流场只解决运动估计，不解决推理
2. 扩散模型生成慢、效果不稳定
3. 时空一致性差

核心架构：
- 光流预测器 → 运动信息提取
- 神经渲染器 → 高效图像生成（替代扩散）
- 时空融合器 → 跨帧一致性保证
- 推理调度器 → 实时性能优化
"""

import time
import threading
import numpy as np
import cv2

from common.L4_0_engines.vision.realtime_engine.frame import (
    RenderMode,
    QualityLevel,
    InferenceResult
)
from common.L4_0_engines.vision.optical_flow.predictor import OpticalFlowPredictor
from common.L4_0_engines.vision.neural_renderer import NeuralRenderer
from common.L4_0_engines.vision.spatio_temporal.fuser import SpacetimeFuser
from common.L3_0_base import BaseModule


class RealTimeVisualEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。RealTimeVisualEngine是实时视觉推理引擎，光流预测+神经渲染。)

    实时视觉推理引擎"""

    def __init__(self,
                 render_mode: RenderMode = RenderMode.HYBRID,
                 quality: QualityLevel = QualityLevel.BALANCED,
                 target_fps: int = 30):
        self.render_mode = render_mode
        self.quality = quality
        self.target_fps = target_fps
        self.target_interval = 1.0 / target_fps

        self.flow_predictor = OpticalFlowPredictor()
        self.renderer = NeuralRenderer(quality)
        self.fuser = SpacetimeFuser()

        self.running = False
        self.lock = threading.Lock()
        self.last_process_time = 0.0

        self.stats = {
            'total_frames': 0,
            'avg_processing_time': 0.0,
            'fps': 0.0
        }

    def process_frame(self, frame: np.ndarray) -> InferenceResult:
        """处理单帧并预测下一帧"""
        start_time = time.time()

        if frame.shape[2] == 4:
            frame = frame[..., :3]

        flow = self.flow_predictor.predict(frame)

        if self.render_mode == RenderMode.DIRECT_PREDICTION:
            prediction = self._direct_prediction(frame, flow)
        elif self.render_mode == RenderMode.WARP_AND_REFINE:
            prediction = self.renderer.render(frame, flow)
        elif self.render_mode == RenderMode.NEURAL_BLEND:
            prediction = self._neural_blend(frame, flow)
        else:
            prediction = self._hybrid_prediction(frame, flow)

        prediction = self.fuser.fuse(prediction)
        self.fuser.add_frame(frame, flow)

        avg_flow = self.flow_predictor.get_average_flow()
        if avg_flow is not None:
            motion_vector = (float(np.mean(avg_flow[..., 0])),
                             float(np.mean(avg_flow[..., 1])))
        else:
            motion_vector = (0.0, 0.0)

        confidence = self._compute_confidence(flow)

        processing_time = (time.time() - start_time) * 1000

        self._update_stats(processing_time)

        return InferenceResult(
            prediction=prediction,
            motion_vector=motion_vector,
            confidence=confidence,
            processing_time=processing_time,
            mode=self.render_mode.value
        )

    def _direct_prediction(self, frame: np.ndarray, flow: np.ndarray) -> np.ndarray:
        """直接预测"""
        return self.renderer.warp_frame(frame, flow)

    def _neural_blend(self, frame: np.ndarray, flow: np.ndarray) -> np.ndarray:
        """神经融合"""
        warped = self.renderer.warp_frame(frame, flow)
        refined = self.renderer.refine_frame(warped, frame, flow)
        return cv2.addWeighted(frame, 0.5, refined, 0.5, 0)

    def _hybrid_prediction(self, frame: np.ndarray, flow: np.ndarray) -> np.ndarray:
        """混合预测"""
        return self.renderer.render(frame, flow)

    def _compute_confidence(self, flow: np.ndarray) -> float:
        """计算置信度"""
        magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
        mean_mag = np.mean(magnitude)
        return min(1.0, mean_mag / 10.0)

    def _update_stats(self, processing_time: float):
        """更新统计"""
        self.stats['total_frames'] += 1
        self.stats['avg_processing_time'] = (
            (self.stats['avg_processing_time'] *
             (self.stats['total_frames'] - 1) + processing_time)
            / self.stats['total_frames']
        )
        if processing_time > 0:
            self.stats['fps'] = 1000.0 / processing_time

    def get_stats(self) -> dict:
        """获取统计信息"""
        return self.stats.copy()

    def reset_stats(self):
        """重置统计"""
        self.stats = {
            'total_frames': 0,
            'avg_processing_time': 0.0,
            'fps': 0.0
        }


def create_real_time_visual_engine(render_mode: RenderMode = RenderMode.HYBRID,
                                   quality: QualityLevel = QualityLevel.BALANCED,
                                   target_fps: int = 30) -> RealTimeVisualEngine:
    """创建实时视觉引擎"""
    return RealTimeVisualEngine(render_mode=render_mode, 
                               quality=quality, 
                               target_fps=target_fps)
