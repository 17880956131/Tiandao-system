# -*- coding: utf-8 -*-
"""
天道自演化 — 数据采集 Mixin
================================================
SelfEvolvingOrchestratorAcquisitionMixin: 多模态数据采集

提取自 trainer_step.py（P168 长文件拆分，2026-09-19）
原位置：src/common/L2_0_tools/training/self/evolving/orchestrator/trainer_step.py 行 223-337
"""
import logging
from typing import Any, Dict, Optional

import numpy as np
import torch

_logger = logging.getLogger("SelfEvolving")


class SelfEvolvingOrchestratorAcquisitionMixin:
    """数据采集 Mixin

    负责：
    - 从传感器池获取多模态数据
    - 音频上下文兜底
    """

    def _acquire_multimodal_data(self, text: str, x=None, _monitor=None) -> None:
        """从传感器池获取多模态数据

        Args:
            text: 输入文本
            x: 输入张量（用于获取 batch_size 和 device）
            _monitor: 性能监控器
        """
        # [M2] 从传感器池获取多模态数据
        # [P3 编排优化] 受 sensor_interval 控制：非采集步复用上一步上下文，跳过 I/O
        self._sensory_context = None
        self._audio_context = None
        self._touch_context = None
        _should_acquire = self._orch_should.get('sensor', True)
        if not _should_acquire:
            # 降频步：复用上一步的多模态上下文（若存在），跳过传感器 I/O
            self._sensory_context = getattr(self, '_sensory_context_last', None)
            self._audio_context = getattr(self, '_audio_context_last', None)
            self._touch_context = getattr(self, '_touch_context_last', None)
        elif hasattr(self, '_sensor_pool') and self._sensor_pool is not None:
            try:
                # 获取最新图像帧
                vision_frame = self._sensor_pool.get_latest("camera/rgb")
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
                        self._sensory_context = torch.from_numpy(frame).float().unsqueeze(0)
                        # 确保是 [B, C, H, W] 格式
                        if self._sensory_context.dim() == 3:
                            self._sensory_context = self._sensory_context.unsqueeze(0)
            except Exception as e:
                _logger.debug("视觉帧获取失败: %s", e)

            try:
                # 获取最新音频块
                audio_frame = self._sensor_pool.get_latest("audio/raw")
                if audio_frame is not None:
                    chunk = getattr(audio_frame, 'data', audio_frame)
                    if isinstance(chunk, np.ndarray):
                        # 预处理: 标准化 + 重采样到固定长度
                        audio = chunk.astype(np.float32)
                        if audio.ndim == 1:
                            audio = audio[np.newaxis, :]  # [1, L]
                        # [P3] 噪声防护：clip 异常值 + 标准化
                        if audio.std() > 0:
                            audio = np.clip(audio, -5.0, 5.0)
                            audio = (audio - audio.mean()) / (audio.std() + 1e-8)
                        # 重采样/截断到固定长度
                        target_len = 160
                        if audio.shape[-1] > target_len:
                            step = audio.shape[-1] // target_len
                            audio = audio[..., ::step][..., :target_len]
                        elif audio.shape[-1] < target_len:
                            pad = np.zeros((audio.shape[0], target_len - audio.shape[-1]), dtype=np.float32)
                            audio = np.concatenate([audio, pad], axis=-1)
                        self._audio_context = torch.from_numpy(audio).float()
                        # 确保是 [B, C, L] 格式 (Conv1d 期望)
                        if self._audio_context.dim() == 2:
                            self._audio_context = self._audio_context.unsqueeze(1)  # [1, 1, L]
            except Exception as e:
                _logger.debug("音频块获取失败: %s", e)

            try:
                touch_coord = self._sensor_pool.get_latest("touch/coord")
                touch_pressure = self._sensor_pool.get_latest("touch/pressure")
                if touch_coord is not None or touch_pressure is not None:
                    coord_data = getattr(touch_coord, 'data', touch_coord) if touch_coord is not None else np.zeros(3, dtype=np.float32)
                    if isinstance(coord_data, np.ndarray):
                        coord_data = coord_data.astype(np.float32)
                    pressure_data = getattr(touch_pressure, 'data', touch_pressure) if touch_pressure is not None else np.zeros(256, dtype=np.float32)
                    if isinstance(pressure_data, np.ndarray):
                        pressure_data = pressure_data.astype(np.float32)
                        # [P3] 噪声防护：clip 异常值
                        pressure_data = np.clip(pressure_data, -3.0, 3.0)
                        # 降采样到 64 维匹配 TouchEncoder 输入
                        if pressure_data.shape[-1] > 64:
                            pressure_data = pressure_data[:64]
                        elif pressure_data.shape[-1] < 64:
                            pressure_data = np.pad(pressure_data, (0, 64 - pressure_data.shape[-1]))
                        self._touch_context = torch.from_numpy(pressure_data).float().unsqueeze(0)
            except Exception as e:
                _logger.debug("触觉数据获取失败: %s", e)

        # [P3 编排优化] 缓存本步采集到的多模态上下文，供降频步复用
        self._sensory_context_last = self._sensory_context
        self._audio_context_last = self._audio_context
        self._touch_context_last = self._touch_context

        if _monitor is not None:
            _monitor.end_phase()
            _monitor.start_phase("forward")

        # [P0-补] 音频上下文兜底：若无真实音频输入，生成合成音频张量
        # 确保 audio_encoder 能参与前向传播和梯度回传
        if self._audio_context is None and getattr(self, '_should_compute_aux', False):
            try:
                _batch_size = x.size(0) if hasattr(x, 'size') else 1
                # AudioEncoder 期望 (B, 80, L) 格式
                self._audio_context = torch.randn(
                    _batch_size, 80, 100,
                    device=x.device if hasattr(x, 'device') else torch.device('cpu'),
                    dtype=torch.float32
                ) * 0.1
            except Exception as _e:
                _logger.debug("音频上下文兜底失败: %s", _e)
