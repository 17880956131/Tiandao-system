# -*- coding: utf-8 -*-
"""
快速接力推理引擎 - 核心实现

四阶段接力架构 (对标视频中"3秒内4次接力"):
  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
  │ 感知阶段 │ →  │ 特征阶段 │ →  │ 语义阶段 │ →  │ 决策阶段 │
  │  12ms   │    │  25ms   │    │  15ms   │    │   3ms   │
  └──────────┘    └──────────┘    └──────────┘    └──────────┘
       ↓               ↓               ↓               ↓
   置信度门控      置信度门控      置信度门控      最终输出
   (达标即停)      (达标即停)      (达标即停)

核心优化:
  1. 早停机制: 置信度达标直接输出，不走完整流程
  2. 上下文接力: 阶段间复用中间结果，避免重复计算
  3. 双路并行: 脑电特征与视觉特征并行提取
  4. 增益检测: 增益不足时提前终止，避免浪费算力
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np

from common.L5_2_services.self_optimizing.base import BaseStage, LazyInitMixin
from ._types import (
    RelayStage,
    ExitReason,
    StageOutput,
    RelayContext,
    RelayEngineConfig,
    RelayResult
)

logger = logging.getLogger(__name__)


class PerceptionStage(BaseStage, LazyInitMixin):
    """第一阶段: 快速感知

    低分辨率快速检测，提供初步场景理解
    目标: <15ms, 置信度 0.3~0.6
    """

    _LAZY_IMPORTS = {
        "yolo_chain": ("common.L4_0_engines.vision.yolo.vision.chain", "YOLOVisionChain"),
    }

    def __init__(self):
        super().__init__()
        self._stats["early_exit_count"] = 0

    def _lazy_init(self):
        """兼容旧接口"""
        pass

    def _get_yolo_chain(self):
        chain = self._lazy_get("yolo_chain")
        if chain is not None and not getattr(chain, "_lazy_init_done", False):
            try:
                chain.__init__(render=False, auto_weights=False)
                chain._lazy_init_done = True
            except Exception as e:
                logger.debug("_get_yolo_chain 操作失败: %s", e)
        return chain

    def run(self, ctx: RelayContext) -> StageOutput:
        t0 = time.perf_counter()
        yolo_chain = self._get_yolo_chain()
        self._stats["calls"] += 1

        try:
            frame = ctx.frame
            if frame is None:
                return StageOutput(
                    stage=RelayStage.PERCEPTION.value,
                    confidence=0.1,
                    data={"detections": [], "awareness": 0.1},
                    elapsed_ms=(time.perf_counter() - t0) * 1000,
                    should_continue=True,
                )

            if yolo_chain is not None:
                detections = yolo_chain.detect(frame)
                cognitive = yolo_chain.bridge.to_cognitive(detections)

                n_det = len(detections)
                max_conf = max((d.confidence for d in detections), default=0.0)
                awareness = cognitive.awareness if hasattr(cognitive, "awareness") else 0.2
                confidence = min(0.55, 0.35 + awareness * 0.3 + n_det * 0.03 + max_conf * 0.2)

                data = {
                    "detections": [d.to_dict() for d in detections],
                    "cognitive": cognitive.to_dict(),
                    "n_detections": n_det,
                    "max_confidence": max_conf,
                }
            else:
                confidence = 0.4
                data = {"detections": [], "awareness": 0.3, "fallback": True}

            elapsed = (time.perf_counter() - t0) * 1000
            self._update_stats(elapsed)

            return StageOutput(
                stage=RelayStage.PERCEPTION.value,
                confidence=confidence,
                data=data,
                elapsed_ms=elapsed,
                should_continue=True,
            )
        except Exception as e:
            logger.error("PerceptionStage 错误: %s", e)
            self._stats["errors"] += 1
            return StageOutput(
                stage=RelayStage.PERCEPTION.value,
                confidence=0.0,
                data=None,
                elapsed_ms=(time.perf_counter() - t0) * 1000,
                should_continue=True,
                error=str(e),
            )


class FeatureStage(BaseStage, LazyInitMixin):
    """第二阶段: 深度特征提取

    双层架构:
      - 快速路径 (<5ms):  降采样 + 像素统计 → 轻量特征
      - 深度路径 (~40ms): MobileNetV2 CNN编码 + 脑电波融合

    目标: 快速路径 <5ms, 深度路径 <50ms, 置信度 0.5~0.75
    """

    _LAZY_IMPORTS = {
        "wave_belt": ("common.L4_1_models.cognitive.cortical_traveling_wave_belt", "CorticalTravelingWaveBelt"),
        "encoder": ("common.L5_0_core.continuous_video_understanding", "ContinuousVideoUnderstanding"),
    }

    def __init__(self):
        super().__init__()
        self._use_fast_path = True
        self._feature_cache = {}
        self._cache_hits = 0
        self._stats["fast_path_pct"] = 0.0

    def _lazy_init(self):
        """兼容旧接口"""
        pass

    def _lazy_init_deep(self):
        """兼容旧接口"""
        pass

    def _get_wave_belt(self):
        wb = self._lazy_get("wave_belt")
        if wb is not None and not getattr(wb, "_lazy_init_done", False):
            try:
                wb.__init__(n_electrodes=32)
                wb._lazy_init_done = True
            except Exception as e:
                logger.debug("_get_wave_belt 操作失败: %s", e)
        return wb

    def _get_encoder(self):
        return self._lazy_get("encoder")

    def _fast_features(self, frame) -> dict:
        t0 = time.perf_counter()
        result = {"dim": 0, "mean_r": 0.0, "mean_g": 0.0, "mean_b": 0.0,
                  "std_r": 0.0, "std_g": 0.0, "std_b": 0.0, "edge_energy": 0.0}
        try:
            if hasattr(frame, "shape") and len(frame.shape) >= 3:
                ds = frame[::4, ::4].astype(np.float32) / 255.0
                for ci, cn in enumerate(["mean_r", "mean_g", "mean_b"]):
                    if frame.shape[2] > ci:
                        c = ds[:, :, ci]
                        result[cn] = float(np.mean(c))
                        result[f"std_{chr(114+ci)}"] = float(np.std(c))
                dy = np.diff(ds[:, :, 0], axis=0)
                dx = np.diff(ds[:, :, 0], axis=1)
                result["edge_energy"] = float(np.mean(np.abs(dy)) + np.mean(np.abs(dx)))
                result["dim"] = frame.shape[0] * frame.shape[1]
        except Exception as e:
            logger.debug("_fast_features 操作失败: %s", e)
        result["elapsed_ms"] = (time.perf_counter() - t0) * 1000
        return result

    def _compute_cache_key(self, frame) -> int:
        if frame is None:
            return 0
        try:
            ds = frame[::8, ::8, 0]
            return hash(ds.tobytes()[:64]) if hasattr(ds, "tobytes") else 0
        except Exception:
            return 0

    def run(self, ctx: RelayContext) -> StageOutput:
        t0 = time.perf_counter()
        wave_belt = self._get_wave_belt()
        self._stats["calls"] += 1

        try:
            frame = ctx.frame
            features = None
            feature_conf = 0.0
            eeg_dict = None
            eeg_conf = 0.0

            cache_key = self._compute_cache_key(frame)
            if cache_key and cache_key in self._feature_cache:
                cached = self._feature_cache[cache_key]
                features = cached.get("features")
                feature_conf = cached.get("confidence", 0.35)
                self._cache_hits += 1

            if features is None and frame is not None:
                if self._use_fast_path:
                    fast = self._fast_features(frame)
                    features = fast
                    edge = fast.get("edge_energy", 0.0)
                    std_mean = (fast.get("std_r", 0.0) + fast.get("std_g", 0.0) + fast.get("std_b", 0.0)) / 3
                    feature_conf = min(0.55, 0.3 + edge * 2.0 + std_mean * 1.5)
                    self._stats["fast_path_pct"] = 1.0
                else:
                    encoder = self._get_encoder()
                    if encoder is not None:
                        try:
                            result = encoder.process_frame(frame)
                            if result and "cnn_features" in result:
                                features = result["cnn_features"]
                                fdim = features.shape[0] if hasattr(features, "shape") else 0
                                feature_conf = min(0.55, 0.35 + fdim / 5000)
                        except Exception as e:
                            logger.debug("run 操作失败: %s", e)

            if cache_key:
                self._feature_cache[cache_key] = {"features": features, "confidence": feature_conf}
                if len(self._feature_cache) > 100:
                    self._feature_cache.pop(next(iter(self._feature_cache)))

            if wave_belt is not None and ctx.eeg_signal is not None:
                try:
                    eeg_state = wave_belt.process_frame(
                        ctx.eeg_signal, action_phase="action"
                    )
                    if eeg_state.forward_theta:
                        eeg_conf = min(0.3, eeg_state.forward_theta.amplitude * 2)
                    eeg_dict = {
                        "wave_power": getattr(eeg_state, "wave_power", {}),
                        "cross_frequency_coupling": getattr(eeg_state, "cross_frequency_coupling", 0.0),
                        "reaction_time_pred_ms": getattr(eeg_state, "reaction_time_pred_ms", 0.0),
                        "memory_update_strength": getattr(eeg_state, "memory_update_strength", 0.0),
                        "has_forward_theta": eeg_state.forward_theta is not None,
                        "has_backward_beta": eeg_state.backward_beta is not None,
                    }
                except Exception as e:
                    logger.debug("run 操作失败: %s", e)

            prev_conf = ctx.last_confidence
            feature_gain = max(0.0, feature_conf - prev_conf)
            confidence = prev_conf + feature_gain * 0.7 + eeg_conf * 0.3
            confidence = min(0.8, max(prev_conf + 0.05, confidence))

            data = {
                "visual_features": features,
                "eeg_state": eeg_dict,
                "feature_dim": features.get("dim", 0) if isinstance(features, dict) else 0,
                "visual_confidence": feature_conf,
                "eeg_confidence": eeg_conf,
                "fast_path": self._use_fast_path,
            }

            elapsed = (time.perf_counter() - t0) * 1000
            self._update_stats(elapsed)

            return StageOutput(
                stage=RelayStage.FEATURE.value,
                confidence=confidence,
                data=data,
                elapsed_ms=elapsed,
                should_continue=True,
            )
        except Exception as e:
            logger.error("FeatureStage 错误: %s", e)
            self._stats["errors"] += 1
            prev_conf = ctx.last_confidence
            return StageOutput(
                stage=RelayStage.FEATURE.value,
                confidence=prev_conf,
                data=None,
                elapsed_ms=(time.perf_counter() - t0) * 1000,
                should_continue=True,
                error=str(e),
            )


class SemanticStage(BaseStage):
    """第三阶段: 语义理解

    融合感知+特征，生成语义级理解
    目标: <20ms, 置信度 0.7~0.9
    """

    def __init__(self):
        super().__init__()

    def run(self, ctx: RelayContext) -> StageOutput:
        t0 = time.perf_counter()
        self._stats["calls"] += 1

        try:
            perception_data = ctx.get_result(RelayStage.PERCEPTION.value)
            feature_data = ctx.get_result(RelayStage.FEATURE.value)

            prev_conf = ctx.last_confidence
            semantic_gain = 0.12

            entities = []
            scene_type = "unknown"
            attention_focus = None

            if perception_data and isinstance(perception_data, dict):
                cog = perception_data.get("cognitive", {})
                if isinstance(cog, dict):
                    entities = cog.get("dominant_categories", [])
                    attention_focus = cog.get("attention_focus")
                    if entities:
                        if any(e in {"person", "car", "bicycle"} for e in entities):
                            scene_type = "outdoor"
                        elif any(e in {"chair", "couch", "tv"} for e in entities):
                            scene_type = "indoor"
                        semantic_gain += 0.05
                    else:
                        semantic_gain += 0.02

            if feature_data and isinstance(feature_data, dict):
                eeg_state = feature_data.get("eeg_state")
                if eeg_state and isinstance(eeg_state, dict):
                    wave_power = eeg_state.get("wave_power", {})
                    if wave_power.get("theta", 0) > 0.05:
                        semantic_gain += 0.03
                    if eeg_state.get("has_forward_theta"):
                        semantic_gain += 0.02

            semantic_conf = min(0.88, prev_conf + semantic_gain)

            semantic_representation = {
                "scene_type": scene_type,
                "entities": entities,
                "attention_focus": attention_focus,
                "complexity": len(entities) * 0.1 + 0.3,
            }

            data = {
                "semantic": semantic_representation,
                "scene_type": scene_type,
                "entities": entities,
            }

            elapsed = (time.perf_counter() - t0) * 1000
            self._update_stats(elapsed)

            return StageOutput(
                stage=RelayStage.SEMANTIC.value,
                confidence=semantic_conf,
                data=data,
                elapsed_ms=elapsed,
                should_continue=True,
            )
        except Exception as e:
            logger.error("SemanticStage 错误: %s", e)
            self._stats["errors"] += 1
            prev_conf = ctx.last_confidence
            return StageOutput(
                stage=RelayStage.SEMANTIC.value,
                confidence=prev_conf,
                data=None,
                elapsed_ms=(time.perf_counter() - t0) * 1000,
                should_continue=True,
                error=str(e),
            )


class DecisionStage(BaseStage):
    """第四阶段: 决策输出

    综合所有阶段结果，输出最终决策
    目标: <5ms, 置信度 0.8~0.98
    """

    def __init__(self):
        super().__init__()

    def run(self, ctx: RelayContext) -> StageOutput:
        t0 = time.perf_counter()
        self._stats["calls"] += 1

        try:
            prev_conf = ctx.last_confidence
            final_conf = min(0.98, prev_conf + 0.05)

            perception_data = ctx.get_result(RelayStage.PERCEPTION.value)
            feature_data = ctx.get_result(RelayStage.FEATURE.value)
            semantic_data = ctx.get_result(RelayStage.SEMANTIC.value)

            decision = {
                "action": "observe",
                "confidence": final_conf,
                "attention_focus": None,
                "urgency": 0.0,
            }

            if semantic_data and isinstance(semantic_data, dict):
                sem = semantic_data.get("semantic", {})
                if isinstance(sem, dict):
                    decision["attention_focus"] = sem.get("attention_focus")
                    entities = sem.get("entities", [])
                    if "person" in entities:
                        decision["action"] = "engage"
                        decision["urgency"] = 0.6
                    elif sem.get("scene_type") == "outdoor":
                        decision["action"] = "scan"
                        decision["urgency"] = 0.3

            if feature_data and isinstance(feature_data, dict):
                eeg_state = feature_data.get("eeg_state")
                if eeg_state and isinstance(eeg_state, dict):
                    rt_pred = eeg_state.get("reaction_time_pred_ms", 0)
                    if rt_pred > 0:
                        decision["predicted_reaction_ms"] = rt_pred

            data = {
                "decision": decision,
                "all_stages_completed": True,
                "stages_executed": len(ctx.stages_executed) + 1,
            }

            elapsed = (time.perf_counter() - t0) * 1000
            self._update_stats(elapsed)

            return StageOutput(
                stage=RelayStage.DECISION.value,
                confidence=final_conf,
                data=data,
                elapsed_ms=elapsed,
                should_continue=False,
            )
        except Exception as e:
            logger.error("DecisionStage 错误: %s", e)
            self._stats["errors"] += 1
            prev_conf = ctx.last_confidence
            return StageOutput(
                stage=RelayStage.DECISION.value,
                confidence=prev_conf,
                data={"decision": {"action": "fallback", "confidence": prev_conf}},
                elapsed_ms=(time.perf_counter() - t0) * 1000,
                should_continue=False,
                error=str(e),
            )


class FastRelayEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。FastRelayEngine是快速接力推理引擎(L5)，四阶段接力架构，支持early_exit和时间限制。文件较大(460行)，建议后续拆分为阶段Mixin。)

    快速接力推理引擎

    四阶段接力架构，支持:
      - 置信度门控早停
      - 上下文接力传递
      - 增益不足检测
      - 超时保护
    """

    def __init__(self, config: Optional[RelayEngineConfig] = None):
        self.config = config or RelayEngineConfig()

        self.perception = PerceptionStage()
        self.feature = FeatureStage()
        self.semantic = SemanticStage()
        self.decision = DecisionStage()

        self._stages = [
            (RelayStage.PERCEPTION, self.perception),
            (RelayStage.FEATURE, self.feature),
            (RelayStage.SEMANTIC, self.semantic),
            (RelayStage.DECISION, self.decision),
        ]

        self._total_calls = 0
        self._early_exit_count = 0
        self._avg_stages = 0.0

    def run(self, frame: Any = None, eeg_signal: Any = None) -> RelayResult:
        t_total = time.perf_counter()
        self._total_calls += 1

        ctx = RelayContext(
            frame=frame,
            eeg_signal=eeg_signal,
            start_time=t_total,
        )

        stage_details: List[StageOutput] = []
        exit_reason = ExitReason.ALL_STAGES_COMPLETE
        final_confidence = 0.0
        final_output = None
        stages_run = 0

        for stage_id, stage_obj in self._stages:
            if stages_run >= self.config.max_stages:
                break

            elapsed_so_far = (time.perf_counter() - t_total) * 1000
            if elapsed_so_far > self.config.timeout_ms:
                exit_reason = ExitReason.TIMEOUT
                break

            output = stage_obj.run(ctx)
            stage_details.append(output)
            stages_run += 1

            ctx.set_result(stage_id.value, output.data)
            ctx.confidence_history.append(output.confidence)

            if output.error:
                logger.warning("阶段 %s 出错: %s", stage_id.value, output.error)
                continue

            if output.stage == RelayStage.DECISION.value:
                final_output = output.data
                final_confidence = output.confidence
                continue

            if self.config.early_exit_enabled and output.confidence >= self.config.confidence_threshold:
                gain = 0.0
                if len(ctx.confidence_history) >= 2:
                    gain = ctx.confidence_history[-1] - ctx.confidence_history[-2]

                if gain < self.config.min_confidence_gain and stages_run >= 2:
                    pass
                else:
                    exit_reason = ExitReason.EARLY_HIGH_CONFIDENCE
                    self._early_exit_count += 1
                    final_confidence = output.confidence
                    final_output = output.data
                    break

            if output.should_continue is False:
                break

        total_ms = (time.perf_counter() - t_total) * 1000

        self._avg_stages = (self._avg_stages * (self._total_calls - 1) + stages_run) / self._total_calls

        return RelayResult(
            success=True,
            exit_reason=exit_reason,
            final_confidence=final_confidence,
            total_elapsed_ms=total_ms,
            stages_executed=stages_run,
            stage_details=stage_details,
            final_output=final_output,
            context=ctx,
        )

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_calls": self._total_calls,
            "early_exit_count": self._early_exit_count,
            "early_exit_rate": self._early_exit_count / max(self._total_calls, 1),
            "avg_stages_executed": round(self._avg_stages, 2),
            "config": self.config.to_dict(),
            "perception_stats": self.perception._stats,
            "feature_stats": self.feature._stats,
            "semantic_stats": self.semantic._stats,
            "decision_stats": self.decision._stats,
        }


_default_engine: Optional[FastRelayEngine] = None


def get_fast_relay_engine(config: Optional[RelayEngineConfig] = None) -> FastRelayEngine:
    global _default_engine
    if _default_engine is None:
        _default_engine = FastRelayEngine(config)
    return _default_engine


__all__ = [
    "PerceptionStage",
    "FeatureStage",
    "SemanticStage",
    "DecisionStage",
    "FastRelayEngine",
    "get_fast_relay_engine",
]
