# -*- coding: utf-8 -*-
"""
PhysicalDataTrainer 物理数据捕获子模块

职责：
  - capture_sensory: 多模态感知数据聚合（camera/audio/touch/screen/imu）
  - 模态特征对齐到 64 维，拼接后裁剪到 256 维
"""
from __future__ import annotations

import logging
import os
import time
from typing import Optional, Tuple

import numpy as np

_logger = logging.getLogger("PhysicalDataTrainer")
_l = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 物理环境捕获
# ---------------------------------------------------------------------------

def capture_sensory_impl(self) -> Tuple[Optional[np.ndarray], str]:
    """多模态感知数据聚合：camera + audio + touch/screen + imu

    从 UnifiedSensorPool 订阅多个 topic，每个 topic 特征对齐到 64 维，
    拼接后取前 256 维作为训练输入，保留所有模态信息。
    """
    # 质量保护: 连续低一致性 → 用synthetic确保训练信号有效
    if self._force_synthetic:
        rand = np.random.default_rng(int(time.time() * 1000) % (2**32)).normal(0, 0.03, 256)
        return rand.astype(np.float32), "synthetic"

    try:
        from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import UnifiedSensorPool
        pool = UnifiedSensorPool.get_instance()
        modal_features = {}

        # 1. 视觉: camera/rgb (64d)
        try:
            sf = pool.get_latest("camera/rgb")
            if sf is not None and sf.data is not None:
                frame = sf.data
                h, w = frame.shape[:2]
                step_h, step_w = max(1, h // 8), max(1, w // 8)
                small = frame[::step_h, ::step_w, :][:8, :8, :].astype(np.float32) / 255.0
                flat = small.reshape(-1)
                feat = np.zeros(64, dtype=np.float32)
                feat[:flat.size] = flat[:64]
                modal_features["camera"] = feat
        except Exception as e:
            _l.debug("pdt-camera: %s", e)

        # 2. 音频: audio/raw → FFT频域特征 (64d)
        try:
            sf = pool.get_latest("audio/raw")
            if sf is not None and sf.data is not None:
                audio = np.asarray(sf.data, dtype=np.float32).flatten()
                if audio.size > 0:
                    feat = np.zeros(64, dtype=np.float32)
                    n = len(audio)
                    rms = np.sqrt(np.mean(audio ** 2)) + 1e-10
                    energy = np.mean(audio ** 2)
                    zcr = np.mean(np.abs(np.diff(np.sign(audio)))) / n if n > 1 else 0
                    window = np.hanning(n)
                    spectrum = np.abs(np.fft.rfft(audio * window))
                    freqs = np.fft.rfftfreq(n, 1.0 / 16000.0)
                    centroid = np.sum(freqs * spectrum) / (np.sum(spectrum) + 1e-10)
                    peak_idx = np.argmax(spectrum)
                    dominant_freq = freqs[peak_idx] if peak_idx < len(freqs) else 0
                    spec_bins = 16
                    spec_ratio = len(spectrum) / spec_bins
                    spec_smoothed = np.zeros(spec_bins, dtype=np.float32)
                    for bi in range(spec_bins):
                        s = int(bi * spec_ratio); e = int((bi + 1) * spec_ratio)
                        spec_smoothed[bi] = np.mean(spectrum[s:e]) if e > s else 0
                    spec_max = np.max(spec_smoothed) + 1e-10
                    spec_smoothed = spec_smoothed / spec_max
                    waveform_pts = 32
                    wav_idx = np.linspace(0, n - 1, waveform_pts, dtype=int)
                    waveform = audio[wav_idx]
                    wav_max = np.max(np.abs(waveform)) + 1e-10
                    waveform = waveform / wav_max
                    feat[0] = np.log1p(energy) / 10.0
                    feat[1] = np.log1p(rms) / 5.0
                    feat[2] = zcr
                    feat[3] = np.clip(centroid / 8000.0, 0, 1)
                    feat[4] = dominant_freq / 8000.0
                    feat[5:21] = spec_smoothed
                    feat[21:53] = waveform[:32]
                    feat[53:64] = np.sin(np.linspace(0, np.pi * 3, 11))
                    modal_features["audio"] = feat.astype(np.float32)
        except Exception as e:
            _l.debug("pdt-audio: %s", e)

        # 3. 触摸: touch/coord + touch/pressure (64d)
        try:
            coord_sf = pool.get_latest("touch/coord")
            pressure_sf = pool.get_latest("touch/pressure")
            combined = np.zeros(64, dtype=np.float32)
            got_any = False
            if coord_sf is not None and coord_sf.data is not None:
                coord = np.asarray(coord_sf.data, dtype=np.float32).flatten()
                combined[:min(coord.size, 8)] = coord[:8]
                got_any = True
            if pressure_sf is not None and pressure_sf.data is not None:
                pressure = np.asarray(pressure_sf.data, dtype=np.float32).flatten()
                combined[8:min(combined.size, 8 + pressure.size)] = pressure[:56]
                got_any = True
            if got_any:
                modal_features["touch"] = combined
        except Exception as e:
            _l.debug("pdt-touch: %s", e)

        # 4. 屏幕/虚拟屏: screen/capture (64d)
        try:
            sf = pool.get_latest("screen/capture")
            if sf is not None and sf.data is not None:
                screen = np.asarray(sf.data, dtype=np.float32)
                if screen.ndim >= 2:
                    flat = screen.reshape(-1)[:64]
                    feat = np.zeros(64, dtype=np.float32)
                    feat[:flat.size] = flat / 255.0
                    modal_features["screen"] = feat
        except Exception as e:
            _l.debug("pdt-screen: %s", e)

        # 5. IMU/其他: imu/accel, imu/gyro (64d)
        try:
            accel_sf = pool.get_latest("imu/accel")
            gyro_sf = pool.get_latest("imu/gyro")
            combined = np.zeros(64, dtype=np.float32)
            got_any = False
            if accel_sf is not None and accel_sf.data is not None:
                arr = np.asarray(accel_sf.data, dtype=np.float32).flatten()
                combined[:min(arr.size, 32)] = arr[:32]
                got_any = True
            if gyro_sf is not None and gyro_sf.data is not None:
                arr = np.asarray(gyro_sf.data, dtype=np.float32).flatten()
                combined[32:min(64, 32 + arr.size)] = arr[:32]
                got_any = True
            if got_any:
                modal_features["imu"] = combined
        except Exception as e:
            _l.debug("pdt-imu: %s", e)

        # 聚合: 每个模态 64d，拼接后裁剪到 256d
        if modal_features:
            available = list(modal_features.values())
            normed = []
            for v in available:
                m, s = np.mean(v), np.std(v) + 1e-8
                normed.append((v - m) / s)

            combined = np.concatenate(normed).astype(np.float32)
            if combined.size >= 256:
                final_feat = combined[:256]
            else:
                final_feat = np.pad(combined, (0, 256 - combined.size)).astype(np.float32)
            return final_feat, "sensor_pool(multimodal:" + ",".join(modal_features.keys()) + ")"
    except Exception as e:
        _l.debug("pdt-multimodal-fail: %s", e)

    # 回退: CAMERA_EYE
    try:
        from common.L4_0_engines.vision.sources.camera_eye import CAMERA_EYE
        frame = getattr(CAMERA_EYE, "_frame_buffer", None)
        if frame is not None and frame.size > 0:
            h, w = frame.shape[:2]
            step_h = max(1, h // 16); step_w = max(1, w // 16)
            small = frame[::step_h, ::step_w, :][:16, :16, :].astype(np.float32) / 255.0
            return small.reshape(-1)[:256].astype(np.float32), "camera"
    except Exception as e:
        _l.debug("pdt-3: %s", e)

    # 回退: learn_orchestrator
    try:
        from common.L2_0_tools.training.learn_orchestrator import UnifiedLearnOrchestrator
        project_root = getattr(self, "_project_root", None) or os.getcwd()
        orch = UnifiedLearnOrchestrator(data_dir=os.path.join(project_root, "data"))
        feature = orch._get_real_sensory()
        if feature is not None:
            return feature.astype(np.float32), "learn_orchestrator"
    except Exception as exc:
        _logger.debug("[Sensory] learn_orchestrator 不可用: %s", exc)

    # 兜底: 从 CameraEye 获取最后一帧
    try:
        from common.L4_0_engines.vision.sources.camera_eye import CAMERA_EYE
        if CAMERA_EYE is not None:
            last = getattr(CAMERA_EYE, "_last_frame", None)
            if last is None:
                last = getattr(CAMERA_EYE, "_display_frame", None)
            if last is not None and last.size > 0:
                import cv2
                small = cv2.resize(last, (32, 32))
                feat = small.astype(np.float32).flatten()[:256] / 255.0
                if feat.size < 256:
                    feat = np.pad(feat, (0, 256 - feat.size))
                return feat.astype(np.float32), "camera_eye_fallback"
    except Exception as e:
        _logger.debug("pdt-4: %s", e)

    # 合成降级
    rand = np.random.default_rng(int(time.time() * 1000) % (2**32)).normal(0, 0.1, 256)
    _logger.info("[Sensory] 无物理设备，使用合成特征")
    return rand.astype(np.float32), "synthetic"
