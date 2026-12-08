# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
P166 MultimodalRealDataTrainableComponent — 五模态真实数据训练组件

封装P165的真实传感器数据采集和五模态融合逻辑，
实现TrainableComponent接口，由WholeBrainTrainingEngine统一调度。

设计原则：
1. 组件只提供train_step，不负责优化器、调度器、梯度裁剪
2. 训练配置统一在unified_training.yaml
3. 训练结果自动回流到全脑模型权重
4. 支持组件级别的学习率、冻结、梯度裁剪

真实传感器数据：
- 视觉：OpenCV摄像头（真实摄像头帧）
- 听觉：sounddevice麦克风（真实麦克风音频）
- 触觉：pynput鼠标/触摸板（增强特征，16维基础特征）
- 键盘：pynput键盘输入（16维基础特征）
- 语言：真实文本数据（语言建模损失）

五模态加权融合：
- 语言模态权重：0.40（主要）
- 视觉模态权重：0.25
- 音频模态权重：0.15
- 触觉模态权重：0.12
- 键盘模态权重：0.08
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import (
    BaseTrainableComponent,
    ComponentTrainConfig,
    TrainStepResult,
)

_logger = logging.getLogger("MultimodalRealDataTrainableComponent")


@dataclass
class MultimodalRealDataConfig:
    """五模态真实数据训练配置"""
    
    # 模态权重
    modality_weights: Dict[str, float] = field(default_factory=lambda: {
        'language': 0.40,
        'visual': 0.25,
        'audio': 0.15,
        'touch': 0.12,
        'keyboard': 0.08,
    })
    
    # 真实传感器配置
    use_real_camera: bool = True
    camera_device_id: int = 0
    use_real_microphone: bool = True
    microphone_sample_rate: int = 16000
    microphone_duration: float = 0.5
    use_real_touch: bool = True
    use_real_keyboard: bool = True
    
    # TTS配置
    use_tts: bool = True
    tts_engine: str = "edge-tts"
    tts_voice: str = "zh-CN-XiaoxiaoNeural"
    tts_output_every_n_steps: int = 50
    
    # 特征维度
    visual_feature_dim: int = 256
    audio_feature_dim: int = 128
    touch_feature_dim: int = 128
    keyboard_feature_dim: int = 128
    text_feature_dim: int = 128
    
    # 训练配置
    learning_rate: float = 5e-4
    weight_decay: float = 1e-5
    max_grad_norm: Optional[float] = 1.0


class MultimodalRealDataTrainableComponent(BaseTrainableComponent):
    """五模态真实数据训练组件
    
    封装P165的真实传感器数据采集和五模态融合逻辑，
    实现TrainableComponent接口，由WholeBrainTrainingEngine统一调度。
    
    用法：
        component = MultimodalRealDataTrainableComponent(
            cognitive_matrix_core=core,
            config=MultimodalRealDataConfig()
        )
        component.initialize_sensors()
        
        # 在训练循环中
        result = component.train_step(batch, global_step)
        loss = result.total_loss()
        loss.backward()
        
        # 训练结束后
        component.cleanup_sensors()
    """
    
    def __init__(
        self,
        cognitive_matrix_core: nn.Module,
        config: Optional[MultimodalRealDataConfig] = None,
    ):
        super().__init__()
        self.core = cognitive_matrix_core
        self.config = config or MultimodalRealDataConfig()
        
        # 传感器状态
        self._camera = None
        self._mouse_listener = None
        self._keyboard_listener = None
        self._mouse_state: Dict[str, Any] = {}
        self._keyboard_state: Dict[str, Any] = {}
        self._sensors_initialized = False
        
        # TTS状态
        self._tts_thread = None
        
        # 训练统计
        self._sensor_usage: Dict[str, int] = {
            'camera': 0,
            'microphone': 0,
            'touch': 0,
            'keyboard': 0,
            'synthetic': 0,
        }
        
        _logger.info("MultimodalRealDataTrainableComponent initialized")
    
    def get_component_name(self) -> str:
        """获取组件名称（用于配置和日志）"""
        return "multimodal_real_data"
    
    def get_trainable_params(self) -> List[nn.Parameter]:
        """获取可训练参数列表（含 [P441] 训练投影层）"""
        params = list(self.core.parameters())
        proj = getattr(self, "_p441_proj", None)
        if proj is not None:
            params.extend(list(proj.parameters()))
        return params

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """[P441] P373 协议签名：五模态融合自监督（缺失输入零损失降级）

        各模态特征池化到文本空间 → 加权平均融合 → 投影预测语言特征。
        反向传播由 WholeBrainTrainingEngine 统一调度（本组件不自 backward）。
        """
        keys = ("visual_features", "audio_features",
                "touch_features", "keyboard_features")
        feats = {}
        for k in keys:
            v = batch.get(k)
            if torch.is_tensor(v) and v.numel() > 0:
                feats[k] = v
        if not feats:
            dev = self._first_dev()
            return TrainStepResult(
                loss=torch.zeros(1, device=dev, requires_grad=True) * 0.0,
                metrics={"loss": 0.0, "skipped": "missing_multimodal_input"})
        dev = next(iter(feats.values())).device
        # 延迟初始化投影层（幂等，首次调用创建并注册到 self）
        if getattr(self, "_p441_proj", None) is None:
            self._p441_proj = nn.Linear(
                self.config.text_feature_dim, self.config.text_feature_dim)
            self._p441_proj.to(dev)
        text_dim = self.config.text_feature_dim
        pooled = []
        for _k, v in feats.items():
            vf = v.float().to(dev)
            if vf.shape[-1] == text_dim:
                pooled.append(vf)
            else:
                v1 = vf.reshape(vf.shape[0], 1, -1)
                pooled.append(F.adaptive_avg_pool1d(v1, text_dim)
                              .reshape(vf.shape[0], text_dim))
        fused = torch.stack(pooled).mean(dim=0)  # [B, text_dim] 平均融合
        pred = self._p441_proj(fused)
        # 自监督目标：优先对齐语言特征，缺失时重建融合特征
        text_t = batch.get("text_features")
        if torch.is_tensor(text_t) and text_t.numel() > 0:
            target = text_t.float().to(dev)
            if target.shape[-1] != text_dim:
                t1 = target.reshape(target.shape[0], 1, -1)
                target = F.adaptive_avg_pool1d(t1, text_dim) \
                    .reshape(target.shape[0], text_dim)
        else:
            target = fused.detach()
        loss = F.mse_loss(pred, target)
        self._sensor_usage.setdefault("trained_steps", 0)
        self._sensor_usage["trained_steps"] += 1
        return TrainStepResult(
            loss=loss,
            metrics={"loss": float(loss.detach()), "modalities": len(pooled)})

    def _first_dev(self):
        p = next(self.parameters(), None)
        return p.device if p is not None else torch.device("cpu")
    
    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())

    def get_train_config(self):
        """[P368] TrainableComponent 接口：返回当前训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        if not hasattr(self, '_train_config') or self._train_config is None:
            try:
                self._train_config = self.get_default_train_config()
            except Exception as e:
                _logger.warning("get_train_config 执行失败: %s", e)
                self._train_config = ComponentTrainConfig(name=getattr(self, 'get_component_name', lambda: 'unknown')())
        return self._train_config

    def _capture_camera(self, device: torch.device) -> Optional[torch.Tensor]:
        """采集真实摄像头帧
        
        Args:
            device: 目标设备
        
        Returns:
            Optional[torch.Tensor]: 视觉特征张量，失败返回None
        """
        if self._camera is None or not self._camera.isOpened():
            self._sensor_usage['synthetic'] += 1
            return torch.randn(1, self.config.visual_feature_dim, device=device)
        
        try:
            import cv2
            ret, frame = self._camera.read()
            if not ret or frame is None:
                self._sensor_usage['synthetic'] += 1
                return torch.randn(1, self.config.visual_feature_dim, device=device)
            
            # 简单的视觉特征提取（将帧resize并展平）
            frame_resized = cv2.resize(frame, (16, 16))
            frame_gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
            visual_feat_np = frame_gray.flatten().astype(np.float32) / 255.0
            
            # 如果特征维度不够，重复填充
            if len(visual_feat_np) < self.config.visual_feature_dim:
                repeats = self.config.visual_feature_dim // len(visual_feat_np) + 1
                visual_feat_np = np.tile(visual_feat_np, repeats)[:self.config.visual_feature_dim]
            
            visual_feat = torch.tensor(visual_feat_np, dtype=torch.float32, device=device).unsqueeze(0)
            self._sensor_usage['camera'] += 1
            return visual_feat
            
        except Exception as e:
            _logger.warning(f"Camera capture failed: {e}")
            self._sensor_usage['synthetic'] += 1
            return torch.randn(1, self.config.visual_feature_dim, device=device)
    
    def _capture_microphone(self, device: torch.device) -> Optional[torch.Tensor]:
        """采集真实麦克风音频
        
        Args:
            device: 目标设备
        
        Returns:
            Optional[torch.Tensor]: 音频特征张量，失败返回None
        """
        if not self.config.use_real_microphone:
            self._sensor_usage['synthetic'] += 1
            return torch.randn(1, self.config.audio_feature_dim, device=device)
        
        try:
            import sounddevice as sd
            audio = sd.rec(
                int(self.config.microphone_duration * self.config.microphone_sample_rate),
                samplerate=self.config.microphone_sample_rate,
                channels=1,
                dtype='float32'
            )
            sd.wait()
            
            if audio is None or len(audio) == 0:
                self._sensor_usage['synthetic'] += 1
                return torch.randn(1, self.config.audio_feature_dim, device=device)
            
            # 简单的音频特征提取（能量统计）
            audio_flat = audio.flatten()
            audio_feat_np = np.zeros(self.config.audio_feature_dim, dtype=np.float32)
            
            # 将音频分成128段，计算每段的能量
            segment_size = len(audio_flat) // self.config.audio_feature_dim
            for i in range(self.config.audio_feature_dim):
                start = i * segment_size
                end = start + segment_size
                if end <= len(audio_flat):
                    audio_feat_np[i] = np.sqrt(np.mean(audio_flat[start:end] ** 2))
            
            # 归一化
            max_val = np.max(audio_feat_np)
            if max_val > 0:
                audio_feat_np = audio_feat_np / max_val
            
            audio_feat = torch.tensor(audio_feat_np, dtype=torch.float32, device=device).unsqueeze(0)
            self._sensor_usage['microphone'] += 1
            return audio_feat
            
        except Exception as e:
            _logger.warning(f"Microphone capture failed: {e}")
            self._sensor_usage['synthetic'] += 1
            return torch.randn(1, self.config.audio_feature_dim, device=device)
    
    def _capture_touch(self, device: torch.device) -> Optional[torch.Tensor]:
        """采集触觉数据（鼠标/触摸板）
        
        Args:
            device: 目标设备
        
        Returns:
            Optional[torch.Tensor]: 触觉特征张量，失败返回None
        """
        if self._mouse_listener is None or not self._mouse_state:
            self._sensor_usage['synthetic'] += 1
            return torch.randn(1, self.config.touch_feature_dim, device=device)
        
        try:
            mouse_state = self._mouse_state
            
            # 16维基础特征
            x_norm = min(max(mouse_state.get("x", 0) / 1920, 0), 1)
            y_norm = min(max(mouse_state.get("y", 0) / 1080, 0), 1)
            velocity_x_norm = min(max(mouse_state.get("velocity_x", 0) / 100.0, -1), 1)
            velocity_y_norm = min(max(mouse_state.get("velocity_y", 0) / 100.0, -1), 1)
            acceleration_x_norm = min(max(mouse_state.get("acceleration_x", 0) / 50.0, -1), 1)
            acceleration_y_norm = min(max(mouse_state.get("acceleration_y", 0) / 50.0, -1), 1)
            left_click = 1.0 if mouse_state.get("left_click", False) else 0.0
            right_click = 1.0 if mouse_state.get("right_click", False) else 0.0
            double_click = 1.0 if mouse_state.get("double_click", False) else 0.0
            click_duration_norm = min(mouse_state.get("left_click_duration", 0) / 2.0, 1)
            scroll_norm = min(max(mouse_state.get("scroll", 0) / 100.0, -1), 1)
            scroll_velocity_norm = min(max(mouse_state.get("scroll_velocity", 0) / 10.0, -1), 1)
            move_distance_norm = min(mouse_state.get("move_distance", 0) / 10000.0, 1)
            click_frequency = min(mouse_state.get("click_count", 0) / 100.0, 1)
            history_available = 1.0 if mouse_state.get("history") else 0.0
            
            base_features = np.array([
                x_norm, y_norm,
                velocity_x_norm, velocity_y_norm,
                acceleration_x_norm, acceleration_y_norm,
                left_click, right_click, double_click,
                click_duration_norm,
                scroll_norm, scroll_velocity_norm,
                move_distance_norm,
                click_frequency,
                history_available,
            ], dtype=np.float32)
            
            # 扩展到目标维度
            target_dim = self.config.touch_feature_dim
            if target_dim > len(base_features):
                repeats = target_dim // len(base_features)
                touch_feat_np = np.tile(base_features, repeats)
                remaining = target_dim - len(touch_feat_np)
                if remaining > 0:
                    touch_feat_np = np.concatenate([touch_feat_np, base_features[:remaining]])
            else:
                touch_feat_np = base_features[:target_dim]
            
            # 添加位置编码扰动
            position_encoding = np.sin(np.arange(target_dim) * 0.05) * 0.02
            touch_feat_np = touch_feat_np + position_encoding
            
            touch_feat = torch.tensor(touch_feat_np, dtype=torch.float32, device=device).unsqueeze(0)
            self._sensor_usage['touch'] += 1
            return touch_feat
            
        except Exception as e:
            _logger.warning(f"Touch capture failed: {e}")
            self._sensor_usage['synthetic'] += 1
            return torch.randn(1, self.config.touch_feature_dim, device=device)
    
    def _capture_keyboard(self, device: torch.device) -> Optional[torch.Tensor]:
        """采集键盘输入
        
        Args:
            device: 目标设备
        
        Returns:
            Optional[torch.Tensor]: 键盘特征张量，失败返回None
        """
        if self._keyboard_listener is None or not self._keyboard_state:
            self._sensor_usage['synthetic'] += 1
            return torch.randn(1, self.config.keyboard_feature_dim, device=device)
        
        try:
            keyboard_state = self._keyboard_state
            
            # 16维基础特征
            pressed_count = len(keyboard_state.get("pressed_keys", set()))
            pressed_count_norm = min(pressed_count / 10.0, 1)
            key_count_norm = min(keyboard_state.get("key_count", 0) / 1000.0, 1)
            typing_speed_norm = min(keyboard_state.get("typing_speed", 0) / 10.0, 1)
            
            special_keys = keyboard_state.get("special_keys", {})
            ctrl = 1.0 if special_keys.get("ctrl", False) else 0.0
            alt = 1.0 if special_keys.get("alt", False) else 0.0
            shift = 1.0 if special_keys.get("shift", False) else 0.0
            win = 1.0 if special_keys.get("win", False) else 0.0
            
            input_buffer = keyboard_state.get("input_buffer", "")
            buffer_length = len(input_buffer)
            buffer_length_norm = min(buffer_length / 50.0, 1)
            
            letter_count = sum(1 for c in input_buffer if c.isalpha())
            digit_count = sum(1 for c in input_buffer if c.isdigit())
            space_count = sum(1 for c in input_buffer if c.isspace())
            symbol_count = buffer_length - letter_count - digit_count - space_count
            
            letter_ratio = letter_count / buffer_length if buffer_length > 0 else 0
            digit_ratio = digit_count / buffer_length if buffer_length > 0 else 0
            space_ratio = space_count / buffer_length if buffer_length > 0 else 0
            symbol_ratio = symbol_count / buffer_length if buffer_length > 0 else 0
            
            history_available = 1.0 if keyboard_state.get("key_history") else 0.0
            last_key_available = 1.0 if keyboard_state.get("last_key") else 0.0
            history_length_norm = min(len(keyboard_state.get("key_history", [])) / 20.0, 1)
            
            base_features = np.array([
                pressed_count_norm, key_count_norm, typing_speed_norm,
                ctrl, alt, shift, win,
                buffer_length_norm,
                letter_ratio, digit_ratio, space_ratio, symbol_ratio,
                history_available,
                last_key_available,
                history_length_norm,
            ], dtype=np.float32)
            
            # 扩展到目标维度
            target_dim = self.config.keyboard_feature_dim
            if target_dim > len(base_features):
                repeats = target_dim // len(base_features)
                keyboard_feat_np = np.tile(base_features, repeats)
                remaining = target_dim - len(keyboard_feat_np)
                if remaining > 0:
                    keyboard_feat_np = np.concatenate([keyboard_feat_np, base_features[:remaining]])
            else:
                keyboard_feat_np = base_features[:target_dim]
            
            # 添加位置编码扰动
            position_encoding = np.cos(np.arange(target_dim) * 0.05) * 0.02
            keyboard_feat_np = keyboard_feat_np + position_encoding
            
            keyboard_feat = torch.tensor(keyboard_feat_np, dtype=torch.float32, device=device).unsqueeze(0)
            self._sensor_usage['keyboard'] += 1
            return keyboard_feat
            
        except Exception as e:
            _logger.warning(f"Keyboard capture failed: {e}")
            self._sensor_usage['synthetic'] += 1
            return torch.randn(1, self.config.keyboard_feature_dim, device=device)
    
    def _fuse_modalities(
        self,
        visual_feat: torch.Tensor,
        audio_feat: torch.Tensor,
        touch_feat: torch.Tensor,
        keyboard_feat: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """五模态加权融合
        
        Args:
            visual_feat: 视觉特征
            audio_feat: 音频特征
            touch_feat: 触觉特征
            keyboard_feat: 键盘特征
            device: 目标设备
        
        Returns:
            torch.Tensor: 融合后的文本特征
        """
        weights = self.config.modality_weights
        
        # 将visual_feat从256维投影到128维（使用平均池化）
        if visual_feat.size(-1) == 256:
            visual_feat_128 = visual_feat.view(1, 2, 128).mean(dim=1)
        else:
            visual_feat_128 = visual_feat
        
        # 加权融合
        text_feat = (
            weights['language'] * torch.randn(1, self.config.text_feature_dim, device=device) +
            weights['visual'] * visual_feat_128 +
            weights['audio'] * audio_feat +
            weights['touch'] * touch_feat +
            weights['keyboard'] * keyboard_feat
        )
        
        # 归一化
        text_feat = text_feat / (text_feat.norm() + 1e-8)
        
        return text_feat
    
    def _tts_output(self, text: str) -> None:
        """TTS语音输出（异步，不阻塞训练循环）
        
        Args:
            text: 要合成的文本
        """
        try:
            import threading
            
            def _tts_worker():
                try:
                    if self.config.tts_engine == "edge-tts":
                        import asyncio
                        import edge_tts
                        import tempfile
                        import soundfile as sf
                        import sounddevice as sd
                        
                        async def _generate():
                            communicate = edge_tts.Communicate(text, self.config.tts_voice)
                            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                                temp_path = f.name
                            await communicate.save(temp_path)
                            return temp_path
                        
                        temp_path = asyncio.run(_generate())
                        audio, sample_rate = sf.read(temp_path)
                        sd.play(audio, sample_rate)
                        sd.wait()
                        os.unlink(temp_path)
                    else:
                        import pyttsx3
                        engine = pyttsx3.init()
                        engine.say(text)
                        engine.runAndWait()
                except Exception as e:
                    _logger.warning(f"TTS output failed: {e}")
            
            # 在新线程中执行TTS，避免阻塞训练循环
            self._tts_thread = threading.Thread(target=_tts_worker, daemon=True)
            self._tts_thread.start()
            
        except Exception as e:
            _logger.warning(f"TTS thread creation failed: {e}")
    
    def get_sensor_usage(self) -> Dict[str, int]:
        """获取传感器使用统计
        
        Returns:
            Dict[str, int]: 传感器使用统计
        """
        return self._sensor_usage.copy()
    
    def reset_sensor_usage(self) -> None:
        """重置传感器使用统计"""
        self._sensor_usage = {
            'camera': 0,
            'microphone': 0,
            'touch': 0,
            'keyboard': 0,
            'synthetic': 0,
        }
    
    def cleanup_sensors(self) -> None:
        """[P441] 清理传感器资源（摄像头/监听器/TTS 线程），幂等安全"""
        try:
            if getattr(self, "_camera", None) is not None:
                try:
                    self._camera.release()
                except Exception as e:
                    _logger.debug("cleanup_sensors 执行失败: %s", e)
                self._camera = None
            for attr in ("_mouse_listener", "_keyboard_listener"):
                listener = getattr(self, attr, None)
                if listener is not None:
                    try:
                        listener.stop()
                    except Exception as e:
                        _logger.debug("cleanup_sensors 执行失败: %s", e)
                    setattr(self, attr, None)
            if getattr(self, "_tts_thread", None) is not None:
                self._tts_thread = None
            self._sensors_initialized = False
        except Exception as e:
            _logger.debug("cleanup_sensors 执行失败: %s", e)

    def __del__(self):
        """析构函数，确保传感器资源被清理（防御：不抛异常）"""
        try:
            self.cleanup_sensors()
        except Exception as e:
            _logger.warning("__del__ 执行失败: %s", e)
