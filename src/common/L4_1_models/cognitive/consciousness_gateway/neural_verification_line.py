# -*- coding: utf-8 -*-
"""神经网络验证线 — 统一NN特征编码, 作为第四条验证线

将感知神经网络（视觉NN/听觉NN/触觉NN/统一NN）的底层特征编码为验证向量，
补充或替换原有的认知频率线（COGNITIVE_FREQUENCY）。

设计动机:
  - 认知频率线: 能量/熵/注意力 → 是"意识状态"，不是"神经网络活动"
  - 用户设想的"神经网络线": 应该是底层的神经元激活模式/特征表示
  - 本模块将感知NN的中间层特征编码为可验证的向量

三条NN子线:
  ┌───────────────────┐
  │ 视觉NN特征:        │
  │ VisionEncoder      │
  │ 中间层激活模式 →    │
  │ 128D归一化向量     │
  ├───────────────────┤
  │ 听觉NN特征:        │
  │ AudioEncoder       │
  │ Conv1D输出 →       │
  │ 64D归一化向量      │
  ├───────────────────┤
  │ 统一NN特征:        │
  │ UnifiedNN          │
  │ 融合特征 →         │
  │ 128D归一化向量     │
  └───────────────────┘
        ↓
  NeuralVerificationLine.evaluate()
        ↓
  [0, 1] 置信分数

与 TripleLineVerification 的关系:
  现有: COGNITIVE_FREQUENCY + KNOWLEDGE_GRAPH + NEURAL_CIRCUIT
  扩展: 上述三条 + NEURAL_NETWORK (本模块提供)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from common.L3_0_base import BaseModule

logger = logging.getLogger("NeuralVerificationLine")


# ═══════════════════════════════════════════════════════════════
# 特征编码器
# ═══════════════════════════════════════════════════════════════

class UnifiedNeuralFeatureEncoder(BaseModule):
    """统一神经网络特征编码器

    将各感知NN的输出编码为统一维度的特征向量。
    使用滑动窗口统计 + 统计矩来捕捉神经网络激活的模式。
    """

    def __init__(self, dim: int = 128, window_size: int = 10):
        self.dim = dim
        self.window_size = window_size
        self._window: List[np.ndarray] = []
        self._projection = np.random.randn(dim, dim).astype(np.float32) * 0.02
        # 正交化投影矩阵 (稳定性优于纯随机)
        u, _, vh = np.linalg.svd(self._projection, full_matrices=False)
        self._projection = (u @ vh).astype(np.float32) * 0.1

    def encode(self, feature_vector: np.ndarray) -> np.ndarray:
        """单帧编码"""
        flat = feature_vector.flatten().astype(np.float32)
        if len(flat) > self.dim:
            flat = flat[:self.dim]
        elif len(flat) < self.dim:
            padded = np.zeros(self.dim, dtype=np.float32)
            padded[:len(flat)] = flat
            flat = padded

        # 投影 + 非线性
        encoded = np.tanh(np.dot(self._projection, flat))
        norm = np.linalg.norm(encoded)
        if norm > 0:
            encoded = encoded / norm
        return encoded

    def encode_with_temporal(self, feature_vector: np.ndarray) -> np.ndarray:
        """带时间上下文的编码"""
        encoded = self.encode(feature_vector)
        self._window.append(encoded)
        if len(self._window) > self.window_size:
            self._window = self._window[-self.window_size:]

        if not self._window:
            return encoded

        # 统计矩: 均值 + 方差 + 一阶差分
        window = np.stack(self._window, axis=0)
        mean = window.mean(axis=0)
        var = window.var(axis=0)
        diff = np.diff(window, axis=0).mean(axis=0) if len(window) > 1 else np.zeros_like(mean)

        temporal = np.concatenate([
            encoded * 0.5,
            mean * 0.3,
            var * 0.1,
            diff * 0.1,
        ])
        if len(temporal) < self.dim:
            temporal = np.pad(temporal, (0, self.dim - len(temporal)))
        elif len(temporal) > self.dim:
            temporal = temporal[:self.dim]

        norm = np.linalg.norm(temporal)
        if norm > 0:
            temporal = temporal / norm
        return temporal

    def reset(self):
        self._window = []


# ═══════════════════════════════════════════════════════════════
# 神经网络验证线
# ═══════════════════════════════════════════════════════════════

class NeuralVerificationLine(BaseModule):
    """神经网络验证线 — 感知NN底层特征的第四验证线

    评估各感知神经网络的激活模式是否与预期一致，
    提供独立于认知频率线的底层验证信号。

    用法:
      nv_line = NeuralVerificationLine(dim=128)

      # 注册视觉/听觉/触觉编码器
      nv_line.register_encoder("visual", vision_encoder)
      nv_line.register_encoder("auditory", audio_encoder)

      # 评估
      features = {
          "visual": vision_features,    # np.ndarray
          "auditory": audio_features,   # np.ndarray (可选)
      }
      score = nv_line.evaluate(features)  # → float [0, 1]
    """

    def __init__(self, dim: int = 128, activation_stability_weight: float = 0.3):
        """
        Args:
            dim: 特征维度
            activation_stability_weight: 激活稳定性权重 (越大越重视激活的一致性)
        """
        self.dim = dim
        self.stability_weight = activation_stability_weight

        # 特征编码器
        self._v_encoder = UnifiedNeuralFeatureEncoder(dim=dim)  # 视觉
        self._a_encoder = UnifiedNeuralFeatureEncoder(dim=64)   # 听觉
        self._t_encoder = UnifiedNeuralFeatureEncoder(dim=32)   # 触觉

        # 参考特征（正常激活模式）
        self._reference_features: Dict[str, np.ndarray] = {}
        self._activation_history: Dict[str, List[np.ndarray]] = {}
        self._history_max = 100

    def register_encoder(self, name: str, encoder):
        """注册自定义编码器"""
        if not hasattr(self, '_custom_encoders'):
            self._custom_encoders = {}
        self._custom_encoders[name] = encoder
        logger.debug("自定义编码器已注册: %s", name)

    def set_reference(self, feature_name: str, reference: np.ndarray):
        """设置参考特征（正常激活模式）"""
        self._reference_features[feature_name] = (
            reference.flatten().astype(np.float32)
        )

    def evaluate(
        self,
        features: Any,
        modality: str = "auto",
    ) -> float:
        """评估神经网络特征的验证分数

        Args:
            features: 特征数据。可以是:
                       - np.ndarray: 单一特征向量
                       - Dict[str, np.ndarray]: 多模态特征 {"visual": ..., "auditory": ...}
                       - Dict[str, Any]: 包含 "features" 键的字典
            modality: 模态 ("visual"/"auditory"/"tactile"/"auto")

        Returns:
            置信分数 [0, 1]
        """
        # ── 解析输入 ──
        if isinstance(features, np.ndarray):
            encoded = self._v_encoder.encode_with_temporal(features)
            stability = self._measure_stability("default", encoded)
            return self._compute_score(encoded, "default", stability)

        if isinstance(features, dict):
            # 多模态
            scores = []

            # 视觉
            if "visual" in features and features["visual"] is not None:
                v_enc = self._v_encoder.encode_with_temporal(
                    features["visual"])
                v_stab = self._measure_stability("visual", v_enc)
                scores.append(self._compute_score(v_enc, "visual", v_stab))

            # 听觉
            if "auditory" in features and features["auditory"] is not None:
                a_enc = self._a_encoder.encode_with_temporal(
                    features["auditory"])
                a_stab = self._measure_stability("auditory", a_enc)
                scores.append(self._compute_score(a_enc, "auditory", a_stab))

            # 触觉
            if "tactile" in features and features["tactile"] is not None:
                t_enc = self._t_encoder.encode_with_temporal(
                    features["tactile"])
                t_stab = self._measure_stability("tactile", t_enc)
                scores.append(self._compute_score(t_enc, "tactile", t_stab))

            # 通用
            if "features" in features:
                enc = self._v_encoder.encode_with_temporal(
                    features["features"])
                stab = self._measure_stability("features", enc)
                scores.append(self._compute_score(enc, "features", stab))

            # 自定义编码器
            if hasattr(self, '_custom_encoders'):
                for name, encoder in self._custom_encoders.items():
                    if name in features:
                        raw = features[name]
                        if hasattr(encoder, 'encode'):
                            encoded = encoder.encode(raw)
                        elif callable(encoder):
                            encoded = encoder(raw)
                        else:
                            continue
                        encoded = np.asarray(encoded, dtype=np.float32).flatten()
                        stab = self._measure_stability(name, encoded)
                        scores.append(self._compute_score(encoded, name, stab))

            if not scores:
                return 0.5
            return float(np.mean(scores))

        # 未识别类型 → 返回默认值
        logger.debug("未识别的特征类型: %s, 返回默认分数", type(features).__name__)
        return 0.5

    def _compute_score(
        self,
        encoded: np.ndarray,
        name: str,
        stability: float,
    ) -> float:
        """计算综合分数 = 参考相似度 × 激活稳定性"""
        # 参考相似度
        if name in self._reference_features:
            ref = self._reference_features[name]
            if len(ref) != len(encoded):
                ref = (ref[:len(encoded)]
                       if len(ref) > len(encoded)
                       else np.pad(ref, (0, len(encoded) - len(ref))))
            ref_sim = 1.0 - float(np.linalg.norm(encoded - ref)) / (
                np.linalg.norm(ref) + 1e-9)
            ref_sim = max(0.0, min(1.0, ref_sim))
        else:
            ref_sim = 0.7  # 无参考时的默认值

        # 综合分数: 参考相似度 + 稳定性加权
        score = (
            ref_sim * (1.0 - self.stability_weight)
            + stability * self.stability_weight
        )
        return float(max(0.0, min(1.0, score)))

    def _measure_stability(self, name: str, encoded: np.ndarray) -> float:
        """测量激活稳定性"""
        if name not in self._activation_history:
            self._activation_history[name] = []
        history = self._activation_history[name]
        history.append(encoded)
        if len(history) > self._history_max:
            history.pop(0)

        if len(history) < 2:
            return 0.5

        # 方差→稳定性映射: 低方差 = 高稳定性
        stacked = np.stack(history[-min(10, len(history)):])
        variance = float(np.var(stacked))
        stability = 1.0 / (1.0 + variance * 10)  # sigmoid-like
        return float(max(0.0, min(1.0, stability)))

    def get_statistics(self) -> Dict[str, Any]:
        """获取验证统计"""
        stats = {}
        for name, history in self._activation_history.items():
            if history:
                stacked = np.stack(history)
                stats[name] = {
                    "samples": len(history),
                    "mean_norm": float(np.mean(np.linalg.norm(stacked, axis=1))),
                    "variance": float(np.var(stacked)),
                    "stability": self._measure_stability(name, history[-1]),
                }
        return stats

    def reset(self):
        self._v_encoder.reset()
        self._a_encoder.reset()
        self._t_encoder.reset()
        self._activation_history = {}
