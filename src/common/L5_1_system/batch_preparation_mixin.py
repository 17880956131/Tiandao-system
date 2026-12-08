# -*- coding: utf-8 -*-
"""
BatchPreparationMixin — 多模态 batch 预处理配置化
====================================================

[P356] #6 batch 构造半硬编码治理
从 main.py unified_train_step 提取视觉/听觉预处理逻辑，
改为配置驱动，消除直接调用组件内部方法（vae_encode / _waveform_to_mel / forward）。

配置段（unified_training.yaml: data_pipeline）：
  enabled: true
  vision:
    image_size: 64
    image_channels: 3
    batch_repeat: 2
    pool_size: [4, 4]          # 自适应池化输出尺寸（原硬编码 4x4）
    projection_dims:
      uls: 256
      emotion: 64
      perception: 128
  auditory:
    sample_rate: 16000
    mel_bins: 80
    mel_frames: 100
    tts_interval: 3
    tts_texts: [...]
    capture_duration: 1.0
  batch:
    batch_size: 2
    brain_state_dim: 256
    ...

创建时间：2026-09-20
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger("BatchPrep")


class BatchPreparationMixin:
    """多模态 batch 预处理 Mixin — 从 unified_train_step 提取"""

    def _load_batch_config(self) -> Dict[str, Any]:
        """读取 data_pipeline 配置段"""
        cfg = getattr(self, 'config', {}) or {}
        dp = cfg.get("data_pipeline", {})
        if not dp.get("enabled", False):
            # 降级默认值（与原硬编码一致）
            return {
                "enabled": False,
                "vision": {"image_size": 64, "image_channels": 3, "batch_repeat": 2,
                           "pool_size": [4, 4], "projection_dims": {"uls": 256, "emotion": 64, "perception": 128}},
                "auditory": {"sample_rate": 16000, "mel_bins": 80, "mel_frames": 100,
                             "tts_interval": 3, "capture_duration": 1.0,
                             "tts_texts": ["你好", "学习", "记忆", "视觉", "声音", "思考"]},
                "batch": {"batch_size": 2, "brain_state_dim": 256, "hidden_state_dim": 256,
                          "latent_state_dim": 256, "perception_input_dim": 128, "emotion_input_dim": 64},
            }
        return dp

    def build_base_batch(self, batch_cfg: Dict[str, Any], device: str) -> Dict[str, Any]:
        """构造通用基础 batch（脑状态/隐藏状态/潜空间等）"""
        b = batch_cfg.get("batch", {})
        bs = b.get("batch_size", 2)
        return {
            "brain_state": torch.randn(bs, b.get("brain_state_dim", 256), device=device),
            "hidden_state": torch.randn(bs, b.get("hidden_state_dim", 256), device=device),
            "latent_state": torch.randn(bs, b.get("latent_state_dim", 256), device=device),
            "perception_input": torch.randn(bs, b.get("perception_input_dim", 128), device=device),
            "emotion_input": torch.randn(bs, b.get("emotion_input_dim", 64), device=device),
        }

    def prepare_vision_batch(self, batch: Dict[str, Any],
                            vision_component: Any,
                            metrics: Dict[str, Any],
                            device: str,
                            step: int) -> Dict[str, Any]:
        """视觉数据预处理（配置驱动）

        从摄像头读取图像 → resize → normalize → 存入 batch["images"]
        不直接调 vae_encode（交由组件 train_step 自行处理）。
        """
        dp = self._load_batch_config()
        vis_cfg = dp.get("vision", {})
        img_size = vis_cfg.get("image_size", 64)
        img_ch = vis_cfg.get("image_channels", 3)
        repeat = vis_cfg.get("batch_repeat", 2)
        pool_size = tuple(vis_cfg.get("pool_size", [4, 4]))
        proj = vis_cfg.get("projection_dims", {})
        uls_dim = proj.get("uls", 256)
        emo_dim = proj.get("emotion", 64)
        per_dim = proj.get("perception", 128)

        try:
            import cv2
            import numpy as np

            camera = self.sensors.get("camera") if hasattr(self, 'sensors') else None
            if camera is not None and camera.isOpened():
                ret, frame = camera.read()
                if ret and frame is not None:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame_resized = cv2.resize(frame_rgb, (img_size, img_size))
                    frame_norm = frame_resized.astype(np.float32) / 255.0
                    frame_chw = np.transpose(frame_norm, (2, 0, 1))
                    images = torch.tensor(frame_chw, device=device).unsqueeze(0).repeat(repeat, 1, 1, 1)
                    metrics["vision_source"] = "camera"
                else:
                    images = torch.rand(repeat, img_ch, img_size, img_size, device=device)
                    metrics["vision_source"] = "random"
            else:
                images = torch.rand(repeat, img_ch, img_size, img_size, device=device)
                metrics["vision_source"] = "random"

            batch["images"] = images
        except Exception as e:
            metrics["vision_error"] = str(e)[:100]
            images = torch.rand(repeat, img_ch, img_size, img_size, device=device)
            batch["images"] = images

        return batch

    def prepare_auditory_batch(self, batch: Dict[str, Any],
                               auditory_component: Any,
                               metrics: Dict[str, Any],
                               device: str,
                               step: int) -> Dict[str, Any]:
        """听觉数据预处理（配置驱动）

        从 TTS/麦克风采集波形 → 存入 batch["waveform"] 或生成随机 mel
        不直接调 _waveform_to_mel / forward（交由组件 train_step 处理）。
        """
        dp = self._load_batch_config()
        aud_cfg = dp.get("auditory", {})
        sr = aud_cfg.get("sample_rate", 16000)
        mel_bins = aud_cfg.get("mel_bins", 80)
        mel_frames = aud_cfg.get("mel_frames", 100)
        tts_interval = aud_cfg.get("tts_interval", 3)
        tts_texts = aud_cfg.get("tts_texts", ["你好", "学习", "记忆"])
        duration = aud_cfg.get("capture_duration", 1.0)
        bs = dp.get("batch", {}).get("batch_size", 2)

        waveform = None
        try:
            use_tts = (step % tts_interval == 0)
            if use_tts:
                text = tts_texts[step % len(tts_texts)]
                if hasattr(self, '_speak_and_record'):
                    waveform = self._speak_and_record(text, duration=2.0)
                    if waveform is not None:
                        metrics["tts_text"] = text
                        metrics["auditory_source"] = "tts_playback"
            else:
                mic = self.sensors.get("microphone") if hasattr(self, 'sensors') else None
                if mic is not None and mic.get("available"):
                    if hasattr(self, '_capture_audio'):
                        waveform = self._capture_audio(duration=duration, sample_rate=sr)
                        if waveform is not None:
                            metrics["auditory_source"] = "microphone"
        except Exception as e:
            metrics["auditory_error"] = str(e)[:100]

        if waveform is not None:
            waveform_tensor = torch.tensor(waveform, dtype=torch.float32).unsqueeze(0)
            batch["waveform"] = waveform_tensor
        else:
            mel = torch.randn(bs, mel_bins, mel_frames)
            batch["mel_spectrogram"] = mel
            metrics["auditory_source"] = "random"

        return batch
