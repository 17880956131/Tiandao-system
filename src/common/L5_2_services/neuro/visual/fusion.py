# -*- coding: utf-8 -*-
"""
脑电-视觉跨模态融合引擎

实现视频中"脑电拆解视频算法"的核心概念:
  1. 前向通路 (Theta波, 枕叶→额叶): 视觉输入 → 脑电响应
  2. 后向通路 (Beta波, 额叶→枕叶): 脑电反馈 → 视觉注意力调制
  3. 跨频耦合: Theta-Beta耦合强度决定融合权重

架构对标大脑视觉通路:
  视网膜 → LGN → V1 → V2/V3 → V4/V5 → IT → PFC
                          ↑ (反馈连接)
                  额叶beta振荡调控
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L3_0_base.base.encoder.vision.encoder.base import BaseVisionEncoder

import logging
import time
from collections import deque
from typing import Any, Dict, List, Optional

import numpy as np

from common.L4_0_engines.pipelines.neuroflow.align import (
    AttentionDirection,
    EEGFeature,
    FusionConfig,
    FusionMode,
    FusionState,
    VisualFeature,
)

logger = logging.getLogger(__name__)


class VisualEncoder(BaseVisionEncoder):
    """视觉编码模块 - 从视频帧提取多尺度特征"""

    def __init__(self):
        self._video_understanding = None
        self._stats = {"calls": 0, "avg_ms": 0.0}

    def _lazy_init(self):
        if self._video_understanding is not None:
            return
        try:
            from common.L5_2_services.continuous.video.understanding import ContinuousVideoUnderstanding

            self._video_understanding = ContinuousVideoUnderstanding()
        except Exception as e:
            logger.warning("VisualEncoder: 视频理解初始化失败: %s", e)
            self._video_understanding = None

    def encode(self, frame: Any) -> VisualFeature:
        t0 = time.perf_counter()
        self._lazy_init()
        self._stats["calls"] += 1

        try:
            if self._video_understanding is not None and frame is not None:
                result = self._video_understanding.process_frame(frame)
                if result and "cnn_features" in result:
                    features = result["cnn_features"]
                    feat_dim = features.shape[0] if hasattr(features, "shape") else 0
                    confidence = min(0.8, 0.3 + feat_dim / 2000)

                    vf = VisualFeature(
                        features=features,
                        feature_dim=feat_dim,
                        confidence=confidence,
                        timestamp=time.time(),
                    )
                    elapsed = (time.perf_counter() - t0) * 1000
                    self._stats["avg_ms"] = (self._stats["avg_ms"] * (self._stats["calls"] - 1) + elapsed) / self._stats["calls"]
                    return vf
        except Exception as e:
            logger.warning("VisualEncoder 处理失败: %s", e)

        return VisualFeature(
            features=None,
            feature_dim=0,
            confidence=0.1,
            timestamp=time.time(),
        )


class EEGProcessor(BaseModule):
    """脑电信号处理模块 - 提取频段功率和行波特征"""

    def __init__(self, n_electrodes: int = 32):
        self.n_electrodes = n_electrodes
        self._wave_belt = None
        self._stats = {"calls": 0, "avg_ms": 0.0}

    def _lazy_init(self):
        if self._wave_belt is not None:
            return
        try:
            from common.L4_1_models.cognitive.wave.cortical.traveling.belt import (
                CorticalTravelingWaveBelt,
            )

            self._wave_belt = CorticalTravelingWaveBelt(n_electrodes=self.n_electrodes)
        except Exception as e:
            logger.warning("EEGProcessor: 脑电波带初始化失败: %s", e)
            self._wave_belt = None

    def process(self, eeg_signal: Any, action_phase: str = "action") -> EEGFeature:
        t0 = time.perf_counter()
        self._lazy_init()
        self._stats["calls"] += 1

        try:
            if self._wave_belt is not None:
                state = self._wave_belt.process_frame(
                    eeg_signal=eeg_signal, action_phase=action_phase
                )

                wave_power = state.wave_power or {}
                direction = "forward"
                if state.backward_beta and not state.forward_theta:
                    direction = "backward"
                elif state.forward_theta and state.backward_beta:
                    direction = "bidirectional"

                attn_mod = 0.0
                if wave_power.get("theta", 0) > 0.05:
                    attn_mod += wave_power["theta"] * 2
                if wave_power.get("beta", 0) > 0.05:
                    attn_mod += wave_power["beta"] * 1.5

                ef = EEGFeature(
                    wave_state=state,
                    theta_power=wave_power.get("theta", 0.0),
                    beta_power=wave_power.get("beta", 0.0),
                    cross_freq_coupling=state.cross_frequency_coupling,
                    predicted_rt_ms=state.reaction_time_pred_ms,
                    attention_modulation=min(1.0, attn_mod),
                    direction=direction,
                    timestamp=time.time(),
                )
                elapsed = (time.perf_counter() - t0) * 1000
                self._stats["avg_ms"] = (self._stats["avg_ms"] * (self._stats["calls"] - 1) + elapsed) / self._stats["calls"]
                return ef
        except Exception as e:
            logger.warning("EEGProcessor 处理失败: %s", e)

        return EEGFeature(
            theta_power=0.0,
            beta_power=0.0,
            cross_freq_coupling=0.0,
            attention_modulation=0.0,
            direction="idle",
            timestamp=time.time(),
        )


class CrossModalFuser(BaseModule):
    """跨模态融合模块 - 脑电+视觉特征融合"""

    def __init__(self, config: FusionConfig):
        self.config = config
        self._history: deque = deque(maxlen=50)
        self._stats = {"calls": 0, "avg_ms": 0.0}

    def fuse(self, visual: VisualFeature, eeg: EEGFeature) -> FusionState:
        t0 = time.perf_counter()
        self._stats["calls"] += 1

        vis_weight = self.config.visual_weight
        eeg_weight = self.config.eeg_weight

        if self.config.enable_adaptive_weights:
            if visual.confidence > 0.6 and eeg.theta_power > 0.05:
                vis_weight = max(0.4, vis_weight - 0.1)
                eeg_weight = min(0.6, eeg_weight + 0.1)
            elif visual.confidence < 0.3:
                vis_weight = max(0.3, vis_weight - 0.15)
                eeg_weight = min(0.7, eeg_weight + 0.15)

        fused_conf = visual.confidence * vis_weight + eeg.attention_modulation * eeg_weight * 0.5
        fused_conf = min(0.95, max(0.0, fused_conf))

        coupling_strength = 0.0
        if eeg.theta_power > 0 and eeg.beta_power > 0:
            coupling_strength = min(1.0, eeg.cross_freq_coupling * 2)

        dominant_dir = eeg.direction
        if self.config.attention_direction == AttentionDirection.VISUAL_TO_EEG:
            dominant_dir = "visual_to_eeg"
        elif self.config.attention_direction == AttentionDirection.EEG_TO_VISUAL:
            dominant_dir = "eeg_to_visual"

        attention_map = None
        if visual.features is not None and eeg.attention_modulation > 0.1:
            try:
                if hasattr(visual.features, "shape"):
                    attn = np.ones_like(visual.features)
                    boost = 1.0 + eeg.attention_modulation * self.config.theta_modulation_strength
                    attn = attn * boost
                    attention_map = attn
            except Exception as e:
                logger.debug("fuse 操作失败: %s", e)

        state = FusionState(
            visual=visual,
            eeg=eeg,
            fused_features=visual.features,
            fusion_confidence=fused_conf,
            attention_map=attention_map,
            dominant_direction=dominant_dir,
            coupling_strength=coupling_strength,
            processing_latency_ms=(time.perf_counter() - t0) * 1000,
            timestamp=time.time(),
        )

        self._history.append(state)
        elapsed = (time.perf_counter() - t0) * 1000
        self._stats["avg_ms"] = (self._stats["avg_ms"] * (self._stats["calls"] - 1) + elapsed) / self._stats["calls"]

        return state


class NeuroVisualFusionEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。NeuroVisualFusionEngine是脑电-视觉跨模态融合引擎(L5)，theta-beta耦合驱动的跨模态感知融合。)

    脑电-视觉跨模态融合引擎

    实现视频中"脑电拆解视频算法"的核心架构:
      - 前向通路: 视觉输入驱动脑电theta振荡
      - 后向通路: 脑电beta反馈调制视觉注意力
      - 跨频耦合: theta-beta耦合决定融合强度

    用法:
      engine = NeuroVisualFusionEngine()
      state = engine.process(frame, eeg_signal)
      print(state.fusion_confidence, state.dominant_direction)
    """

    def __init__(self, config: Optional[FusionConfig] = None):
        self.config = config or FusionConfig()

        self.visual_encoder = VisualEncoder()
        self.eeg_processor = EEGProcessor()
        self.fuser = CrossModalFuser(self.config)

        self._process_count = 0
        self._fusion_history: deque = deque(maxlen=200)

    def process(self, frame: Any = None, eeg_signal: Any = None,
                action_phase: str = "action") -> FusionState:
        t0 = time.perf_counter()
        self._process_count += 1

        visual = self.visual_encoder.encode(frame)
        eeg = self.eeg_processor.process(eeg_signal, action_phase=action_phase)

        if self.config.fusion_mode == FusionMode.EARLY:
            state = self._early_fusion(visual, eeg)
        elif self.config.fusion_mode == FusionMode.LATE:
            state = self._late_fusion(visual, eeg)
        else:
            state = self._hybrid_fusion(visual, eeg)

        state.processing_latency_ms = (time.perf_counter() - t0) * 1000
        self._fusion_history.append(state)

        return state

    def _early_fusion(self, visual: VisualFeature, eeg: EEGFeature) -> FusionState:
        return self.fuser.fuse(visual, eeg)

    def _late_fusion(self, visual: VisualFeature, eeg: EEGFeature) -> FusionState:
        state = self.fuser.fuse(visual, eeg)
        if state.fusion_confidence < self.config.min_fusion_confidence:
            state.fusion_confidence = max(visual.confidence, eeg.attention_modulation * 0.5)
            state.dominant_direction = "late_fusion_max"
        return state

    def _hybrid_fusion(self, visual: VisualFeature, eeg: EEGFeature) -> FusionState:
        state = self.fuser.fuse(visual, eeg)
        if state.coupling_strength > 0.3:
            boosted_conf = state.fusion_confidence * (1.0 + state.coupling_strength * 0.2)
            state.fusion_confidence = min(0.98, boosted_conf)
        return state

    def modulate_visual_attention(self, features: Any, eeg_state: EEGFeature) -> Any:
        """用脑电信号调制视觉注意力权重"""
        if features is None or eeg_state.attention_modulation < 0.05:
            return features

        try:
            if hasattr(features, "shape"):
                boost = 1.0 + eeg_state.attention_modulation * self.config.theta_modulation_strength
                if eeg_state.direction == "backward":
                    boost *= (1.0 + self.config.beta_modulation_strength)
                return features * boost
        except Exception as e:
            logger.debug("modulate_visual_attention 操作失败: %s", e)

        return features

    def get_fusion_statistics(self) -> Dict[str, Any]:
        if not self._fusion_history:
            return {"total_processed": self._process_count, "history_empty": True}

        recent = list(self._fusion_history)[-50:]
        avg_conf = np.mean([s.fusion_confidence for s in recent])
        avg_coupling = np.mean([s.coupling_strength for s in recent])

        dir_counts: Dict[str, int] = {}
        for s in recent:
            d = s.dominant_direction
            dir_counts[d] = dir_counts.get(d, 0) + 1

        return {
            "total_processed": self._process_count,
            "avg_fusion_confidence": round(float(avg_conf), 4),
            "avg_coupling_strength": round(float(avg_coupling), 4),
            "direction_distribution": dir_counts,
            "config": self.config.to_dict(),
            "visual_stats": self.visual_encoder._stats,
            "eeg_stats": self.eeg_processor._stats,
            "fuser_stats": self.fuser._stats,
        }


_default_fusion_engine: Optional[NeuroVisualFusionEngine] = None


def get_neuro_visual_fusion(config: Optional[FusionConfig] = None) -> NeuroVisualFusionEngine:
    global _default_fusion_engine
    if _default_fusion_engine is None:
        _default_fusion_engine = NeuroVisualFusionEngine(config)
    return _default_fusion_engine


__all__ = [
    "VisualEncoder",
    "EEGProcessor",
    "CrossModalFuser",
    "NeuroVisualFusionEngine",
    "get_neuro_visual_fusion",
]
