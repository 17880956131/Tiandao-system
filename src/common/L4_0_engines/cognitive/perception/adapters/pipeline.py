# -*- coding: utf-8 -*-
"""
感知系统适配器 — 管线 Mixin

语义边界：感知数据的模型注入、训练循环、后台工作线程
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import time
from typing import Any, List, Optional

import numpy as np

_logger = get_logger("perception.adapter")


class PerceptionPipelineMixin(BaseModule):
    """注入/训练/工作循环 — 感知向量到主模型的数据通路"""

    def inject_to_model(self, trunk_model: Any = None) -> Optional[np.ndarray]:
        target = trunk_model or self._trunk_model

        if target is None:
            _logger.debug("没有关联的主干模型，跳过注入")
            return None

        sensory = self.get_sensory_vector()

        if np.all(sensory == 0):
            _logger.debug("感知向量为零，跳过注入")
            return None

        try:
            import torch

            sensory_tensor = torch.from_numpy(sensory).float().unsqueeze(0)
            if hasattr(target, 'encode_sensory'):
                target.encode_sensory(sensory_tensor)
                self._stats.model_injections += 1
                self._stats.last_injection_time = time.time()
            elif hasattr(target, 'forward'):
                try:
                    target.forward(sensory_tensor)
                    self._stats.model_injections += 1
                    self._stats.last_injection_time = time.time()
                except Exception as e:
                    _logger.warning("inject_to_model 执行失败: %s", e)
        except ImportError as e:
            _logger.debug("inject_to_model 执行失败: %s", e)
            self._stats.model_injections += 1
            self._stats.last_injection_time = time.time()
        except Exception as e:
            _logger.debug("注入失败: %s", str(e)[:80])

        return sensory

    def train_with_sensory(self, n_steps: int = 20, trainer: Any = None) -> float:
        target_trainer = trainer or self._trainer_ref

        if target_trainer is None:
            _logger.debug("没有关联的训练器")
            return 0.0

        if not hasattr(target_trainer, 'train_sensory_epoch'):
            if hasattr(target_trainer, '_core_model') and hasattr(
                target_trainer._core_model, 'train_sensory_step'
            ):
                try:
                    import torch
                    sensory = self.get_sensory_vector()
                    if not np.any(sensory):
                        return 0.0
                    sensory_tensor = torch.from_numpy(sensory).float()
                    total_loss = 0.0
                    for _ in range(n_steps):
                        # [P370] 优先使用标准 train_step 接口
                        if hasattr(target_trainer._core_model, 'train_step') and callable(getattr(target_trainer._core_model, 'train_step')):
                            _r = target_trainer._core_model.train_step({"sensory_features": sensory_tensor}, 0)
                            _l = _r.total_loss() if hasattr(_r, 'total_loss') else _r
                            total_loss += float(_l.item()) if hasattr(_l, 'item') else float(_l)
                        else:
                            total_loss += float(target_trainer._core_model.train_sensory_step(sensory_tensor))
                    avg_loss = total_loss / n_steps
                    _logger.info("感知训练完成(train_sensory_step): steps=%d loss=%.4f", n_steps, avg_loss)
                    return avg_loss
                except Exception as e:
                    _logger.debug("train_sensory_step 回退失败: %s", str(e)[:80])
                    return 0.0
            _logger.debug("训练器不支持 train_sensory_epoch")
            return 0.0

        try:
            import torch
            sensory = self.get_sensory_vector()
            if not np.any(sensory):
                return 0.0

            sensory_tensor = torch.from_numpy(sensory).float()
            avg_loss = target_trainer.train_sensory_epoch(
                n_steps=n_steps,
                real_sensory=sensory_tensor,
            )
            _logger.info("感知训练完成: steps=%d loss=%.4f", n_steps, avg_loss)
            return float(avg_loss)
        except Exception as e:
            _logger.debug("感知训练失败: %s", str(e)[:80])
            return 0.0

    def _worker_loop(self):
        last_injection_time = 0.0
        recent_norms: List[float] = []

        while self._running:
            try:
                frames_collected = 0
                if self._camera_source and self._camera_source.available:
                    cam_frame = self._camera_source.capture()
                    if cam_frame is not None:
                        self._camera_frame = cam_frame
                        frames_collected += 1
                        self._stats.camera_frames += 1

                if self._screen_source and self._screen_source.available:
                    scr_frame = self._screen_source.capture()
                    if scr_frame is not None:
                        self._screen_frame = scr_frame
                        frames_collected += 1
                        self._stats.screen_frames += 1

                mode_name = self._mode.name if hasattr(self._mode, 'name') else str(self._mode)
                cam_latent = None
                scr_latent = None

                if mode_name == "SCREEN_ONLY":
                    if self._screen_frame is not None and self._video_understanding is not None:
                        scr_latent = self._encode_frame(self._screen_frame)
                    fused = scr_latent
                    source = 'screen' if scr_latent is not None else self._latest_sources
                elif mode_name == "CAMERA_ONLY":
                    if self._camera_frame is not None and self._video_understanding is not None:
                        cam_latent = self._encode_frame(self._camera_frame)
                    fused = cam_latent
                    source = 'camera' if cam_latent is not None else self._latest_sources
                else:  # MULTI_SENSOR / FULL_PIPELINE — [P509] 双源真融合（原 or 取一）
                    if self._camera_frame is not None and self._video_understanding is not None:
                        cam_latent = self._encode_frame(self._camera_frame)
                    if self._screen_frame is not None and self._video_understanding is not None:
                        scr_latent = self._encode_frame(self._screen_frame)
                    if cam_latent is not None and scr_latent is not None:
                        w = max(0.0, min(1.0, float(self._fusion_weight)))
                        fused = (1.0 - w) * cam_latent + w * scr_latent
                        source = 'mixed'
                    elif cam_latent is not None:
                        fused = cam_latent
                        source = 'camera'
                    elif scr_latent is not None:
                        fused = scr_latent
                        source = 'screen'
                    else:
                        fused = None
                        source = self._latest_sources

                if fused is not None:
                    sensory_vec = self._normalize_to_dim(fused, self._latent_dim)

                    with self._sensory_lock:
                        self._latest_sensory = sensory_vec
                        self._latest_sources = source

                    norm = np.linalg.norm(sensory_vec)
                    recent_norms.append(norm)
                    if len(recent_norms) > 30:
                        recent_norms.pop(0)
                    self._stats.avg_latent_norm = np.mean(recent_norms)

                    self._stats.total_frames += 1

                current_time = time.time()
                if (current_time - last_injection_time >= self._injection_interval and
                        (self._trunk_model is not None or self._trainer_ref is not None)):
                    self.inject_to_model()
                    if self._trainer_ref is not None:
                        self.train_with_sensory(n_steps=5)
                    last_injection_time = current_time

                time.sleep(0.05)

            except Exception as e:
                _logger.debug("工作循环异常: %s", str(e)[:80])
                time.sleep(0.1)

    @staticmethod
    def _normalize_to_dim(vec: np.ndarray, target_dim: int) -> np.ndarray:
        if len(vec) == target_dim:
            return vec.astype(np.float32)
        if len(vec) < target_dim:
            padded = np.zeros(target_dim, dtype=np.float32)
            padded[:len(vec)] = vec
            return padded
        return vec[:target_dim].astype(np.float32)

    def _encode_frame(self, frame: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """[P509] 单帧编码 → 归一化 latent；失败返回 None。

        提取 temporal_features/cnn_features，并顺带更新意识 coherence/entropy 统计。
        """
        if frame is None or self._video_understanding is None:
            return None
        try:
            vu = self._video_understanding
            # [P512] 接口自适应：ContinuousVideoUnderstanding 走 process_frame；
            # VisionEncoderL425 变体无 process_frame，走 extract_features（visual_features 键统一）
            if (getattr(self, "_detection_enabled", False)
                    and hasattr(vu, 'process_frame_with_detections')):
                # [P579] 检测流式化：先取 YOLO 检测 → 喂入时序检测通道（与深度/光流同构对齐）
                det_dicts = self._detect_dicts(frame)
                result = vu.process_frame_with_detections(frame, det_dicts)
            elif hasattr(vu, 'process_frame'):
                result = vu.process_frame(frame)
            else:
                result = vu.extract_features(frame)
                if result:
                    vf = result.get('visual_features')
                    if vf is not None:
                        result = dict(result)
                        result['temporal_features'] = np.asarray(vf, dtype=np.float32)
            if result is None:
                return None
            consciousness = result.get('consciousness')
            if consciousness:
                self._stats.coherence_level = float(consciousness.get('coherence', 0.0))
                self._stats.entropy_level = float(consciousness.get('entropy', 0.0))
            temporal = result.get(
                'temporal_features',
                result.get('cnn_features', None),
            )
            if temporal is None:
                return None
            return self._normalize_to_dim(
                np.asarray(temporal, dtype=np.float32), self._latent_dim
            )
        except Exception as e:
            _logger.debug("帧编码失败: %s", str(e)[:60])
            return None

    @property
    def mode(self) -> str:
        return str(self._mode.name) if hasattr(self._mode, 'name') else str(self._mode)

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def has_model(self) -> bool:
        return self._trunk_model is not None

    @property
    def has_trainer(self) -> bool:
        return self._trainer_ref is not None
