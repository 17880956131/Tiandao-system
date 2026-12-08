from __future__ import annotations
from common.L1_0_definitions.brand import get_logger
r"""SensoryMixin — 感知数据抽取 Mixin（L2 层，含容错向下懒加载）

从 L5_2_services/orchestrators/learn/orchestrator/sensory.py 下沉到 L2
以消除 L2 LearnerMixin → L5 SensoryMixin 的底层越级继承问题。

对 L4 感知模块的引用均为函数内 try/except 懒加载，
属于容错模式下的反向依赖（INFO 级别，不违反 Rule O）。
"""
from common.L3_0_base import BaseModule

from typing import Any, Dict, Optional

import numpy as np


class SensoryMixin(BaseModule):
    _trainer: Any
    _vision_enc_cache: Any
    _audio_enc_cache: Any

    def _get_real_sensory(self) -> Optional[np.ndarray]:
        feature = None
        try:
            from common.L4_0_engines.vision.sources.camera_eye import CAMERA_EYE
            if CAMERA_EYE._last_frame is not None and CAMERA_EYE._last_frame.size > 0:
                feature = self._extract_from_camera(CAMERA_EYE._last_frame)
        except Exception as e:
            self._log_debug("learn-1: %s", e)
        if feature is None:
            try:
                # v2.0: 配置驱动工厂
                from common.L4_0_engines.cognitive.integrations import get_bridge_class
                # [2026-10-08 接线修复] 工厂自动扫描按类名转 snake_case 注册：
                # PerceptionBridge → "perception_bridge"（不是 "perception"）。
                # 旧名必抛"变体 'perception' 未注册"→ Bridge 画布源永远取不到。
                PERCEPTION_BRIDGE = get_bridge_class("perception_bridge")()
                state = getattr(PERCEPTION_BRIDGE, '_state', None)
                if state and state.get("canvas") is not None:
                    feature = self._extract_from_canvas(state["canvas"])
            except Exception as e:
                self._log_debug("learn-2: %s", e)
        if feature is None:
            try:
                from common.L4_0_engines.cognitive.perception.loops.audio import AUDIO_PERCEPTION
                state = getattr(AUDIO_PERCEPTION, 'get_state', lambda: {})()
                feats = state.get('features', {})
                if feats:
                    feature = self._extract_from_audio(feats)
            except Exception as e:
                self._log_debug("learn-3: %s", e)
        if feature is not None and feature.shape[0] < 256:
            feature = np.pad(feature, (0, 256 - feature.shape[0]), mode='constant')
        return feature.astype(np.float32) if feature is not None else None

    def _extract_from_camera(self, frame) -> Optional[np.ndarray]:
        try:
            from common.L4_1_models.sensory.vision_encoder import VisionEncoder
            import cv2
            if not hasattr(self, '_vision_enc_cache'):
                # [2026-10-08 修正] VisionEncoder 无 _warm_model（幽灵方法）——
                # 旧调用 AttributeError 被吞 → CNN 语义特征从未生效。extract_features
                # 直接可用。
                self._vision_enc_cache = VisionEncoder()
            ve = self._vision_enc_cache
            f24 = cv2.resize(frame, (224, 224))
            result = ve.extract_features(f24)
            vf = result.get("visual_features")
            if vf is not None:
                arr = np.asarray(vf, dtype=np.float32).flatten()
                if arr.shape[0] < 256:
                    arr = np.pad(arr, (0, 256 - arr.shape[0]))
                return arr[:256].astype(np.float32)
        except Exception as e:
            # P543-包4b: 原裸吞 pass —— VisionEncoder 路径失败，回退到原始像素下采样特征。
            # 文件头注释自承这是"CNN 语义特征从未生效"的已知坑。warning 让运维可见。
            get_logger("learn_orchestrator").warning(
                "[P543] 视觉编码器特征提取失败 degraded=vision_raw_pixel_fallback impact=cnn_semantic_features_inactive err=%s",
                str(e)[:160])
        h, w = frame.shape[:2]
        step_h = max(1, h // 16)
        step_w = max(1, w // 16)
        small = frame[::step_h, ::step_w, :][:16, :16, :].astype(np.float32) / 255.0
        return small.reshape(-1)[:256]

    def _extract_from_canvas(self, canvas) -> Optional[np.ndarray]:
        h, w = canvas.shape[:2]
        step_h = max(1, h // 16)
        step_w = max(1, w // 16)
        small = canvas[::step_h, ::step_w, :][:16, :16, :].astype(np.float32) / 255.0
        return small.reshape(-1)[:256]

    def _extract_from_audio(self, feats: Dict) -> Optional[np.ndarray]:
        try:
            # v2.0: 配置驱动工厂
            from common.L4_1_models.sensory import get_sensor_class
            AudioEncoder = get_sensor_class("audio_encoder")
            import torch
            if not hasattr(self, '_audio_enc_cache'):
                self._audio_enc_cache = AudioEncoder(80, 512, 256)
                self._audio_enc_cache.eval()
            ae = self._audio_enc_cache
            raw_audio = np.array(feats.get("waveform", np.zeros(16000)), dtype=np.float32)[:16000]
            if raw_audio.size >= 80:
                raw_audio = raw_audio.reshape(1, 80, -1)
                with torch.no_grad():
                    at = torch.tensor(raw_audio, dtype=torch.float32)
                    af = ae(at).squeeze(0).cpu().numpy()
                arr = af.flatten()
                if arr.shape[0] < 256:
                    arr = np.pad(arr, (0, 256 - arr.shape[0]))
                return arr[:256].astype(np.float32)
        except Exception as e:
            # P543-包4b: 原裸吞 pass —— AudioEncoder 路径失败，回退到 energy/rms/zcr 手工特征。
            get_logger("learn_orchestrator").warning(
                "[P543] 音频编码器特征提取失败 degraded=audio_handcrafted_fallback impact=neural_audio_features_inactive err=%s",
                str(e)[:160])
        feature = np.zeros(256, dtype=np.float32)
        feature[0] = min(feats.get("energy", 0) * 100, 1.0)
        feature[1] = min(feats.get("rms", 0) * 10, 1.0)
        feature[2] = min(feats.get("zcr", 0) * 5, 1.0)
        feature[3] = min(feats.get("spectral_centroid", 0) / 8000, 1.0)
        return feature

    def _log_debug(self, msg: str, *args):
        try:
            import logging
            _l = get_logger("learn_orchestrator")
            _l.debug(msg, *args)
        except Exception as e:
            _l.warning("_log_debug 操作失败: %s", e)
