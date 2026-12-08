# -*- coding: utf-8 -*-
"""
环境感知器 EnvironmentSensor v1.0

真实物理信号 → Hilbert 概念 的核心映射器

职责:
  1. 摄像头: 读取真实图像 → 提取视觉特征 (亮度/颜色/边缘) → 映射为概念
  2. 麦克风: 读取真实音频 → 提取声学特征 (能量/频率/节奏) → 映射为概念
  3. 变化检测: 对比前后两帧 → 计算"变化程度" → 驱动好奇心

信号流:
  摄像头帧 → [亮度, 色彩饱和度, 边缘密度, 运动差异] → 概念权重
  麦克风帧 → [RMS能量, 频率质心, 频谱变化, 脉冲率] → 概念权重

概念映射 (不是抽象的 vis_dim_NN 而是有语义的概念!):
  视觉: '亮', '暗', '暖', '冷', '运动', '静止', '清晰', '模糊'
  听觉: '响', '静', '声音', '节奏', '变化', '噪音', '静音'
  元感知: '新', '变化', '感知', '注意', '好奇'
"""

from common.L3_0_base import BaseModule
import sys
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple
from dataclasses import dataclass

from common.L1_0_definitions.types.world_model.sensor_types import (
    VisualFeature,
    AudioFeature,
)
import logging
_logger = logging.getLogger(__name__)


class EnvironmentSensor(BaseModule):
    """
    真实环境感知器 — 从物理世界提取信号并映射为语义概念

    关键设计:
      - 懒加载: 只在需要时打开摄像头/麦克风
      - 回退机制: 硬件不可用时用 numpy 模拟环境噪声
      - 有意义的概念标签: '亮','暖','运动','声音'... 而不是 vis_dim_42
    """

    def __init__(self, image_size: int = 64):
        super().__init__()  # [P494] 补齐 BaseModule 生命周期（_initialized 等），否则订阅管道 start→initialize 崩
        self.image_size = image_size
        self._cap = None
        self._audio_stream = None
        self._prev_frame = None
        self._prev_energy = 0.0

        # 硬件检测
        self.camera_available = False
        self.mic_available = False
        self._detect_hardware()

        # 图像缓冲区（用于快速预览，而不是每步都读）
        self._last_visual = None
        self._last_audio = None
        self._frame_counter = 0

        print(f"  EnvironmentSensor 初始化:")
        print(f"    摄像头: {'✅' if self.camera_available else '❌ (模拟)'}")
        print(f"    麦克风: {'✅' if self.mic_available else '❌ (模拟)'}")

    # ── 硬件检测 ──────────────────────────────────────────────
    def _detect_hardware(self):
        # 摄像头
        try:
            import cv2
            cap = cv2.VideoCapture(0)
            if cap.isOpened():
                self.camera_available = True
                cap.release()
        except Exception as e:
            _logger.debug("_detect_hardware 执行失败: %s", e)
            self.camera_available = False

        # 麦克风 (延迟检测——只在有库时才启用)
        try:
            import sounddevice as sd
            self.mic_available = True
        except Exception as e:
            _logger.debug("_detect_hardware 执行失败: %s", e)
            self.mic_available = False

    # [P494] 订阅回调：感知订阅配置声明了 _on_pool_frame/_on_pool_audio 但类未实现
    # → 订阅失败 warning（写了≠接上）。真接上：接收感知池信号更新内部缓冲，供 sense 消费。
    def _on_pool_frame(self, sensor_frame):
        try:
            data = getattr(sensor_frame, "data", None)
            if data is not None:
                self._last_visual = data
        except Exception as e:
            _logger.warning("_on_pool_frame 执行失败: %s", e)

    def _on_pool_audio(self, sensor_frame):
        try:
            data = getattr(sensor_frame, "data", None)
            if data is not None:
                self._last_audio = data
        except Exception as e:
            _logger.warning("_on_pool_audio 执行失败: %s", e)

    # ── 公开接口: 获取环境概念权重 ──────────────────────────────
    def sense(self, text_hint: str = '') -> Dict[str, float]:
        """
        感知当前环境 → 返回概念权重字典

        流程:
          1. 采集视觉信号 → 提取特征 → 映射为视觉概念
          2. 采集音频信号 → 提取特征 → 映射为音频概念
          3. 变化检测 → 驱动'好奇''变化''新'等元感知概念
        """
        concepts = {}

        # 1. 视觉感知
        vis_feat = self._capture_visual()
        if vis_feat:
            concepts.update(self._visual_to_concepts(vis_feat))

        # 2. 音频感知
        aud_feat = self._capture_audio()
        if aud_feat:
            concepts.update(self._audio_to_concepts(aud_feat))

        # 3. 变化/好奇心元感知
        novelty_score = 0.0
        if vis_feat and aud_feat:
            novelty_score = 0.5 * vis_feat.motion_diff + 0.5 * aud_feat.energy_change
        elif vis_feat:
            novelty_score = vis_feat.motion_diff
        elif aud_feat:
            novelty_score = aud_feat.energy_change

        # 新颖性 → 驱动好奇心/探索概念
        if novelty_score > 0.05:
            concepts['好奇'] = concepts.get('好奇', 0) + novelty_score * 0.8
            concepts['变化'] = concepts.get('变化', 0) + novelty_score * 0.6
            concepts['新'] = concepts.get('新', 0) + novelty_score * 0.5
            concepts['探索'] = concepts.get('探索', 0) + novelty_score * 0.4
            concepts['注意'] = concepts.get('注意', 0) + novelty_score * 0.3
            concepts['感知'] = concepts.get('感知', 0) + novelty_score * 0.25

        self._frame_counter += 1
        return concepts

    # ── 视觉采集 ──────────────────────────────────────────────
    def _capture_visual(self) -> Optional[VisualFeature]:
        try:
            if self.camera_available:
                import cv2
                if self._cap is None:
                    self._cap = cv2.VideoCapture(0)
                    if not self._cap.isOpened():
                        self.camera_available = False
                        self._cap = None

                if self._cap:
                    ret, frame = self._cap.read()
                    if ret:
                        # [优化] 保存原始帧 — 供 vision_model 使用真实摄像头数据
                        self._last_visual = frame.copy()
                        return self._extract_visual_features(frame)

            # 回退: 模拟环境 (随时间变化的模拟图像)
            frame = self._simulate_environment_image()
            # [优化] 也保存模拟帧 — 供 vision_model fallback 使用
            self._last_visual = frame
            return self._extract_visual_features(frame)

        except Exception as e:
            _logger.warning("_capture_visual 执行失败: %s", e)
            return None

    def _simulate_environment_image(self) -> np.ndarray:
        """模拟环境图像 — 加入时间变化, 模拟真实感知"""
        t = self._frame_counter * 0.1
        base = 64 + 40 * np.sin(t)  # 亮度随时间波动
        img = np.random.rand(self.image_size, self.image_size, 3) * 40 + base
        img = np.clip(img, 0, 255).astype(np.uint8)

        # 每 10 帧加一次"大变化"(模拟环境变化)
        if self._frame_counter % 10 == 0:
            img = img + 100
            img = np.clip(img, 0, 255).astype(np.uint8)
        return img

    def _extract_visual_features(self, frame: np.ndarray) -> VisualFeature:
        """从原始图像提取语义化的视觉特征"""
        import cv2

        # 缩小处理
        if frame.shape[0] > self.image_size or frame.shape[1] > self.image_size:
            frame = cv2.resize(frame, (self.image_size, self.image_size))

        frame = frame.astype(np.float32)
        if frame.max() > 1.0:
            frame_norm = frame / 255.0
        else:
            frame_norm = frame

        # 1. 亮度 (Y in YIQ)
        b, g, r = frame_norm[..., 0], frame_norm[..., 1], frame_norm[..., 2]
        brightness = float(0.299 * r.mean() + 0.587 * g.mean() + 0.114 * b.mean())

        # 2. 色彩饱和度
        max_c = np.maximum(np.maximum(r, g), b)
        min_c = np.minimum(np.minimum(r, g), b)
        if max_c.mean() > 0.01:
            saturation = float((max_c - min_c).mean() / max_c.mean())
        else:
            saturation = 0.0

        # 3. 边缘密度 (用简化的 Sobel-like 差分)
        gx = np.abs(frame_norm[1:, :] - frame_norm[:-1, :]).mean()
        gy = np.abs(frame_norm[:, 1:] - frame_norm[:, :-1]).mean()
        edge_density = float(min(1.0, (gx + gy) * 2.0))

        # 4. 运动差异 (与上一帧对比)
        if self._prev_frame is not None:
            motion = float(np.abs(frame_norm - self._prev_frame).mean())
        else:
            motion = 0.0
        self._prev_frame = frame_norm

        frame_mean = np.array([r.mean(), g.mean(), b.mean()])

        return VisualFeature(
            brightness=brightness,
            color_saturation=saturation,
            edge_density=edge_density,
            motion_diff=motion,
            frame_mean=frame_mean,
        )

    # ── 视觉 → 概念映射 ────────────────────────────────────────
    def _visual_to_concepts(self, feat: VisualFeature) -> Dict[str, float]:
        """将视觉特征映射为有意义的概念"""
        concepts = {}

        # 亮度概念
        if feat.brightness > 0.6:
            concepts['亮'] = feat.brightness * 0.8
        elif feat.brightness < 0.3:
            concepts['暗'] = (1.0 - feat.brightness) * 0.8

        # 色彩概念 (冷暖)
        r, g, b = feat.frame_mean
        warmth = (r - b)  # 正=暖, 负=冷
        if abs(warmth) > 0.1:
            if warmth > 0:
                concepts['暖'] = min(1.0, warmth * 1.5)
            else:
                concepts['冷'] = min(1.0, -warmth * 1.5)

        # 色彩饱和度: '颜色'概念
        if feat.color_saturation > 0.2:
            concepts['颜色'] = feat.color_saturation * 0.6

        # 边缘/纹理: '清晰'概念
        if feat.edge_density > 0.1:
            concepts['清晰'] = feat.edge_density * 0.5

        # 运动: '运动'概念 (变化越大越激活)
        if feat.motion_diff > 0.05:
            concepts['运动'] = feat.motion_diff * 1.0
            concepts['视觉'] = feat.motion_diff * 0.6
        else:
            concepts['静止'] = (1.0 - feat.motion_diff * 10) * 0.3

        # 综合'视觉'感知
        vis_intensity = (feat.brightness + feat.edge_density + feat.color_saturation) / 3.0
        concepts['视觉'] = concepts.get('视觉', 0) + vis_intensity * 0.3
        concepts['感知'] = concepts.get('感知', 0) + vis_intensity * 0.2

        return concepts

    # ── 音频采集 ──────────────────────────────────────────────
    def _capture_audio(self) -> Optional[AudioFeature]:
        try:
            if self.mic_available:
                import sounddevice as sd
                duration = 0.3
                sr = 22050
                audio = sd.rec(int(duration * sr), samplerate=sr, channels=1)
                sd.wait()
                audio = audio.flatten()
                return self._extract_audio_features(audio, sr)

            # 回退: 模拟环境音频
            audio = self._simulate_environment_audio()
            return self._extract_audio_features(audio, 22050)

        except Exception as e:
            _logger.warning("_capture_audio 执行失败: %s", e)
            return None

    def _simulate_environment_audio(self) -> np.ndarray:
        """模拟环境音频 — 加入节奏变化"""
        n = 22050 // 3  # ~0.33秒
        t = self._frame_counter * 0.1

        # 基础噪音 + 周期性脉冲 (模拟环境声音的节奏变化)
        audio = np.random.randn(n).astype(np.float32) * 0.02
        pulse = np.sin(np.linspace(0, t * 2 * np.pi, n)) * 0.05
        audio = audio + pulse

        # 每 15 帧一个"巨响"(模拟突然事件)
        if self._frame_counter % 15 == 0:
            audio += np.random.randn(n).astype(np.float32) * 0.2

        return audio

    def _extract_audio_features(self, audio: np.ndarray, sr: int) -> AudioFeature:
        # RMS 能量
        rms = float(np.sqrt(np.mean(audio ** 2)))

        # 频率质心 (简化版)
        fft = np.abs(np.fft.rfft(audio))
        if fft.sum() > 0:
            freqs = np.fft.rfftfreq(len(audio), 1.0 / sr)
            centroid = float(np.sum(fft * freqs) / np.sum(fft) / (sr / 2))
        else:
            centroid = 0.0

        # 能量变化
        energy_change = abs(rms - self._prev_energy) / max(self._prev_energy, 0.001)
        energy_change = min(1.0, energy_change)
        self._prev_energy = rms

        # 脉冲率
        threshold = 0.02
        pulse_rate = float((np.abs(audio) > threshold).sum() / len(audio))

        return AudioFeature(
            rms=min(1.0, rms * 5),
            spectral_centroid=centroid,
            energy_change=energy_change,
            pulse_rate=pulse_rate,
        )

    # ── 音频 → 概念映射 ────────────────────────────────────────
    def _audio_to_concepts(self, feat: AudioFeature) -> Dict[str, float]:
        concepts = {}

        # 音量
        if feat.rms > 0.1:
            concepts['响'] = feat.rms * 0.7
            concepts['声音'] = feat.rms * 0.8
        else:
            concepts['静'] = (1.0 - feat.rms * 10) * 0.5
            concepts['静音'] = (1.0 - feat.rms * 10) * 0.3

        # 频率质心
        if feat.spectral_centroid > 0.5:
            concepts['高'] = feat.spectral_centroid * 0.4
        elif feat.spectral_centroid > 0.1:
            concepts['低'] = (1.0 - feat.spectral_centroid * 2) * 0.3

        # 能量变化 = 事件感
        if feat.energy_change > 0.3:
            concepts['变化'] = concepts.get('变化', 0) + feat.energy_change * 0.5
            concepts['声音'] = concepts.get('声音', 0) + feat.energy_change * 0.3

        # 脉冲率 = 节奏感
        if feat.pulse_rate > 0.01:
            concepts['节奏'] = min(1.0, feat.pulse_rate * 10) * 0.4
            concepts['声音'] = concepts.get('声音', 0) + feat.pulse_rate * 2.0

        return concepts

    # ── 资源清理 ──────────────────────────────────────────────
    def cleanup(self):
        if self._cap:
            self._cap.release()
            self._cap = None

    def get_last_frame(self) -> Optional[np.ndarray]:
        """
        [新增] 返回上一帧的原始图像数据 (H, W, C) BGR 格式
        用于 train_step 中的 vision_model 真实视觉编码
        """
        return self._last_visual


__all__ = ['EnvironmentSensor', 'VisualFeature', 'AudioFeature']


if __name__ == '__main__':
    print('═' * 60)
    print('  EnvironmentSensor 测试 — 真实物理信号感知')
    print('═' * 60)

    sensor = EnvironmentSensor()

    print('\n  ── 连续感知 8 帧 ──')
    for i in range(8):
        concepts = sensor.sense()
        top = sorted(concepts.items(), key=lambda x: -x[1])[:6]
        print(f'  帧{i+1}: {top}')

    sensor.cleanup()
    print('\n  测试完成 ✓')
