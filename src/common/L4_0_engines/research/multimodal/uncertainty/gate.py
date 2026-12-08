# -*- coding: utf-8 -*-
"""
多模态不确定性门控 — 对标 EMMA 的三通道互补盲区机制
=======================================================

对标 EMMA 的多模态互补策略:

  EMMA 三条通道互为补充:
    - 视频盲区: 看不到电机指令、摩擦力、坐标系原点
    → 音频补偿: 频率→转速→电机指令
    → 图表补偿: 仿真曲线→数值序列

  Tiandao 增强版:
    各模态输出不确定性估计 → 低置信度模态自动降权
    → 信息充分的模态自动升权 → 盲区互补

  核心算法:
    1. 各模态独立预测 + 不确定性估计 (方差/熵/冲突)
    2. 互信息加权: uncertainty_i ↑ → weight_i ↓
    3. 一致性约束: 模态间冲突检测 → 冲突模态隔离
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class ModalityUncertaintyEstimator(BaseModule):
    """单模态不确定性估计器

    对标 EMMA: 每条感知通道都有天然的盲区。
    不确定性估计识别出各通道的盲区。
    """

    def __init__(self, dim: int = 64, history_size: int = 100):
        self.dim = dim
        self._history: deque = deque(maxlen=history_size)
        self._running_mean: Optional[np.ndarray] = None
        self._running_var: Optional[np.ndarray] = None
        self._alpha = 0.01  # EMA 衰减因子

    def estimate(self, feature: np.ndarray) -> Dict[str, float]:
        """估计当前特征向量的不确定性

        Returns:
          {aleatoric_uncertainty, epistemic_uncertainty, surprise, confidence}
        """
        f = feature.flatten().astype(np.float64)

        # 偶发性不确定性 (数据噪声) — 特征的局部方差
        if self._running_var is not None:
            aleatoric = float(np.mean(np.abs(f - self._running_mean)))
        else:
            aleatoric = 0.5

        # 认知性不确定性 (模型未见过) — 特征的新颖度
        self._history.append(f)
        if len(self._history) >= 5:
            hist = np.array(list(self._history))
            novelty = float(np.mean(np.std(hist[-10:], axis=0)))
        else:
            novelty = 1.0

        # Surprise — 当前特征与历史分布的距离
        if self._running_mean is not None and self._running_var is not None:
            z = (f - self._running_mean) / (np.sqrt(self._running_var) + 1e-6)
            surprise = float(np.mean(z ** 2)) / self.dim
        else:
            surprise = 1.0

        # 置信度
        confidence = 1.0 / (1.0 + aleatoric + surprise * 0.5)

        # 更新移动统计
        if self._running_mean is None:
            self._running_mean = f
            self._running_var = np.ones(self.dim, dtype=np.float64)
        else:
            self._running_mean = (1 - self._alpha) * self._running_mean + self._alpha * f
            delta = f - self._running_mean
            self._running_var = (1 - self._alpha) * self._running_var + self._alpha * (delta ** 2)

        return {
            "aleatoric_uncertainty": round(aleatoric, 4),
            "epistemic_novelty": round(novelty, 4),
            "surprise": round(surprise, 4),
            "confidence": round(confidence, 4),
        }


class MultimodalUncertaintyGate(BaseModule):
    """多模态不确定性门控 — 对标 EMMA 三通道互补

    核心:
      每个模态 → 独立预测 + 不确定性估计
      → 低置信度模态降权 → 盲区互补

    用法:
      gate = MultimodalUncertaintyGate(
          modalities=["camera", "audio", "touch", "screen"],
          dim=64,
      )
      weights = gate.compute_weights(features_dict)
      fused = gate.fuse(features_dict)
    """

    def __init__(self, modalities: List[str] = None,
                 dim: int = 64,
                 base_weights: Optional[Dict[str, float]] = None):
        self._modalities = modalities or ["camera", "audio", "touch", "screen"]
        self._dim = dim

        # 对照感知闭环的默认权重
        self._base_weights = base_weights or {
            "camera": 0.35, "audio": 0.25, "touch": 0.20, "screen": 0.20,
        }

        # 各模态独立的不确定性估计器
        self._estimators = {
            mod: ModalityUncertaintyEstimator(dim=dim)
            for mod in self._modalities
        }

        # 模态间冲突检测
        self._conflict_history: deque = deque(maxlen=100)
        self._fuse_count = 0

    def compute_weights(self,
                         features: Dict[str, np.ndarray]
                         ) -> Dict[str, Dict[str, float]]:
        """计算各模态的自适应权重

        weight_i = base_weight_i · confidence_i / Σ(base_weight_j · confidence_j)

        对标 EMMA 的多模态互补:
          视频: 看不到电机指令 → 不确定性高 → 权重降
          音频: 听得到频率变化 → 不确定性低 → 权重升

        Returns:
          {modality: {weight, confidence, uncertainty, surprise}}
        """
        confidence_map = {}
        for mod in self._modalities:
            f = features.get(mod)
            if f is None or np.all(np.abs(f) < 1e-6):
                # 模态缺失 → 零权重
                confidence_map[mod] = 0.0
                continue

            est = self._estimators[mod].estimate(f)
            confidence_map[mod] = est["confidence"]

        # 归一化权重
        total = sum(
            max(self._base_weights.get(mod, 0.25), 0.01) * max(c, 0.001)
            for mod, c in confidence_map.items()
        )

        result = {}
        for mod in self._modalities:
            base = self._base_weights.get(mod, 0.25)
            conf = confidence_map.get(mod, 0.0)

            if conf > 0 and total > 0:
                weight = (base * conf) / total
            else:
                weight = 0.0

            result[mod] = {
                "weight": round(weight, 4),
                "confidence": round(conf, 4),
                "base_weight": round(base, 4),
            }

        return result

    def fuse(self, features: Dict[str, np.ndarray]
             ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """加权融合多模态特征

        对标 EMMA 的"三条通道输出拼成 100D 多模态特征向量"。

        Args:
            features: {modality: feature_vector}

        Returns:
            (fused_vector, metadata)
        """
        self._fuse_count += 1
        weights_info = self.compute_weights(features)

        fused = np.zeros(self._dim, dtype=np.float32)
        weight_sum = 0.0
        diagnostic = {}

        for mod in self._modalities:
            f = features.get(mod)
            w = weights_info[mod]["weight"]

            if f is not None and w > 0.001:
                f_norm = self._normalize_feature(f)
                fused += w * f_norm
                weight_sum += w

            diagnostic[mod] = {
                "weight": w,
                "conf": weights_info[mod]["confidence"],
                "present": f is not None and not np.all(np.abs(f) < 1e-6),
            }

        if weight_sum > 0.001:
            fused = fused / weight_sum

        # 模态间冲突检测
        conflict_score = self._detect_cross_modal_conflict(features, weights_info)
        diagnostic["cross_conflict"] = round(conflict_score, 4)

        self._conflict_history.append(conflict_score)

        return fused, diagnostic

    def get_blind_spot_map(self,
                            features: Dict[str, np.ndarray]
                            ) -> Dict[str, Any]:
        """输出盲区地图 — 哪些模态在当前场景下不可靠

        对标 EMMA "视频看不到电机指令" 的隐喻:
          返回一个 dict，标识每个模态的盲区覆盖情况。
        """
        blind_spots = {}
        weights = self.compute_weights(features)

        for mod, info in weights.items():
            conf = info["confidence"]
            if conf < 0.3:
                severity = "critical"
            elif conf < 0.5:
                severity = "moderate"
            elif conf < 0.7:
                severity = "mild"
            else:
                severity = "none"

            blind_spots[mod] = {
                "confidence": round(conf, 4),
                "severity": severity,
                "is_blind": conf < 0.5,
                "suggested_compensation": (
                    "audio_to_rpm" if mod == "camera" else
                    "visual_backup" if mod == "audio" else
                    "cross_reference" if mod == "touch" else
                    "nearest_modality"
                ),
            }

        return blind_spots

    def adapt_base_weights(self,
                            features: Dict[str, np.ndarray],
                            lr: float = 0.001):
        """自适应调整基础权重 — 长期学习各模态的可靠性

        对标 EMMA 中"传感器权重自适应调整"。
        """
        weights_info = self.compute_weights(features)

        for mod in self._modalities:
            conf = weights_info[mod]["confidence"]
            if mod in self._base_weights:
                self._base_weights[mod] = (
                    (1 - lr) * self._base_weights[mod] + lr * conf
                )

        # 归一化
        total = sum(self._base_weights.values())
        if total > 0:
            for mod in self._base_weights:
                self._base_weights[mod] /= total

    def _detect_cross_modal_conflict(self,
                                       features: Dict[str, np.ndarray],
                                       weights: Dict) -> float:
        """检测模态间信号冲突

        对标 EMMA 中"不同模态的预测不一致"的检测:
          高冲突 → 需要三线验证介入 → 几何一致性优先
        """
        active_mods = [
            mod for mod in self._modalities
            if features.get(mod) is not None
            and weights[mod]["confidence"] > 0.3
        ]

        if len(active_mods) < 2:
            return 0.0

        features_list = [
            self._normalize_feature(features[mod]) for mod in active_mods
        ]
        mean_feat = np.mean(features_list, axis=0)

        pairwise_dists = []
        for i in range(len(features_list)):
            for j in range(i + 1, len(features_list)):
                dist = np.linalg.norm(features_list[i] - features_list[j])
                pairwise_dists.append(float(dist))

        mean_dist = np.mean(pairwise_dists) if pairwise_dists else 0.0
        conflict = mean_dist / (np.linalg.norm(mean_feat) + 1e-6)
        return min(float(conflict), 1.0)

    def _normalize_feature(self, f: np.ndarray) -> np.ndarray:
        f = f.flatten().astype(np.float64)
        norm = np.linalg.norm(f)
        if norm > 1e-8:
            f = f / norm
        if len(f) < self._dim:
            padded = np.zeros(self._dim, dtype=np.float64)
            padded[:len(f)] = f
            return padded.astype(np.float32)
        return f[:self._dim].astype(np.float32)

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "modalities": self._modalities,
            "fuse_count": self._fuse_count,
            "avg_conflict": round(
                float(np.mean(self._conflict_history)), 4
            ) if self._conflict_history else 0,
            "base_weights": {k: round(v, 4) for k, v in self._base_weights.items()},
        }


__all__ = ["MultimodalUncertaintyGate", "ModalityUncertaintyEstimator"]
