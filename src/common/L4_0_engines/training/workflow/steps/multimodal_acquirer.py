# -*- coding: utf-8 -*-
"""
天道系统 — 多模态采集步骤
================================================
MultimodalAcquirerStep: 多模态数据采集步骤

P348 配置化训练流程引擎专项
创建时间：2026-09-20
"""
from __future__ import annotations

import logging

from ..base import TrainingStep, register_step
from ..context import TrainingContext

_logger = logging.getLogger("TrainingWorkflow")


@register_step("workflow.steps.multimodal_acquirer")
class MultimodalAcquirerStep(TrainingStep):
    """多模态数据采集步骤

    采集视觉、音频、触觉等多模态数据
    """

    def _execute(self, context: TrainingContext) -> TrainingContext:
        """执行多模态数据采集"""
        _logger.debug("[MultimodalAcquirerStep] 采集多模态数据")

        orch = context.orchestrator
        if orch is None:
            context.metadata['multimodal_acquired'] = False
            return context

        import numpy as np
        import torch

        text = context.text
        x = context.x
        _monitor = context.metadata.get('perf_monitor')

        # [M2] 从传感器池获取多模态数据
        # [P3 编排优化] 受 sensor_interval 控制：非采集步复用上一步上下文，跳过 I/O
        orch._sensory_context = None
        orch._audio_context = None
        orch._touch_context = None
        _should_acquire = orch._orch_should.get('sensor', True)

        if not _should_acquire:
            # 降频步：复用上一步的多模态上下文（若存在），跳过传感器 I/O
            orch._sensory_context = getattr(orch, '_sensory_context_last', None)
            orch._audio_context = getattr(orch, '_audio_context_last', None)
            orch._touch_context = getattr(orch, '_touch_context_last', None)
        elif hasattr(orch, '_sensor_pool') and orch._sensor_pool is not None:
            try:
                # 获取最新图像帧
                vision_frame = orch._sensor_pool.get_latest("camera/rgb")
                if vision_frame is not None:
                    frame = getattr(vision_frame, 'data', vision_frame)
                    if isinstance(frame, np.ndarray):
                        # [P3] 噪声防护：clip 异常值 + 归一化
                        frame = np.clip(frame.astype(np.float32), 0, 255)
                        # 预处理: resize 到 64x64, 归一化
                        if frame.shape[0] != 64 or frame.shape[1] != 64:
                            import cv2
                            frame = cv2.resize(frame, (64, 64))
                        if frame.max() > 1.0:
                            frame = frame.astype(np.float32) / 255.0
                        # HWC -> CHW 转换 (CNN 期望 channels first)
                        if frame.ndim == 3 and frame.shape[-1] == 3:
                            frame = frame.transpose(2, 0, 1)  # [H,W,C] -> [C,H,W]
                        orch._sensory_context = torch.from_numpy(frame).float().unsqueeze(0)
                        # 确保是 [B, C, H, W] 格式
                        if orch._sensory_context.dim() == 3:
                            orch._sensory_context = orch._sensory_context.unsqueeze(0)
            except Exception as e:
                _logger.debug("视觉帧获取失败: %s", e)

            try:
                # 获取最新音频块
                audio_frame = orch._sensor_pool.get_latest("audio/raw")
                if audio_frame is not None:
                    chunk = getattr(audio_frame, 'data', audio_frame)
                    if isinstance(chunk, np.ndarray):
                        # 预处理: 标准化 + 重采样到固定长度
                        audio = chunk.astype(np.float32)
                        if audio.ndim == 1:
                            audio = audio[np.newaxis, :]  # [1, L]
                        # 标准化
                        mean = audio.mean()
                        std = audio.std() + 1e-8
                        audio = (audio - mean) / std
                        orch._audio_context = torch.from_numpy(audio).float().unsqueeze(0)
            except Exception as e:
                _logger.debug("音频块获取失败: %s", e)

        # 保存到 context
        context.sensory_context = orch._sensory_context
        context.audio_context = orch._audio_context
        context.touch_context = orch._touch_context

        # 保存为上一步的上下文（用于降频复用时）
        orch._sensory_context_last = orch._sensory_context
        orch._audio_context_last = orch._audio_context
        orch._touch_context_last = orch._touch_context

        context.metadata['multimodal_acquired'] = True
        return context
