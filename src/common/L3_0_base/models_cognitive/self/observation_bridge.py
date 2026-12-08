# -*- coding: utf-8 -*-
"""
自我观察桥 — 闭环：自形象 → 认知矩阵反向注入
==============================================

这是形象闭环的关键：
  认知状态 ──→ SelfGeneratedAvatar.generate() ──→ RGBA 形象
       ↑                                              │
       │    这边是正向生成                              │
       │                                              │
       └── SelfObservationBridge.inject() ─────────────┘
                   这边是反向注入（闭环）

注入路径:
  avatar RGBA → 降采样 256D 特征 → consciousness.update(..., label="self_observation")
  → 认知矩阵感知到"自己的样子" → 一致性/纯度/熵 产生变化
  → AvatarEvolutionTrainer 利用这个变化作为奖励信号
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

import numpy as np
from common.L3_0_base.base.service.service_locator import get_system

logger = logging.getLogger(__name__)


class SelfObservationBridge:
    """自我观察桥 — 将生成的 avatar 形象注入认知矩阵

    与 PerceptionBridge 互补:
      PerceptionBridge: 外部世界(摄像头/虚拟屏/触觉) → 意识矩阵
      SelfObservationBridge: 自身形象 → 意识矩阵

    这样认知矩阵既能感知外部世界，也能"照镜子"看到自己。
    """

    def __init__(self, size: int = 128):
        self._size = size
        self._inject_count = 0
        self._last_observation_cache: Optional[np.ndarray] = None
        self._stats: Dict[str, Any] = {
            "injections": 0,
            "last_coherence_shift": 0.0,
            "last_entropy_shift": 0.0,
            "last_self_similarity": 0.0,
        }

    def inject(self, avatar_rgba: Optional[np.ndarray],
               system=None) -> Dict[str, Any]:
        """将自生成形象注入认知矩阵

        Args:
            avatar_rgba: RGBA 形象 (H, W, 4) uint8
            system: TiandaoSystem 实例 (可选)

        Returns:
            注入后的状态变化字典
        """
        self._inject_count += 1
        result = {"success": False, "coherence_shift": 0.0, "entropy_shift": 0.0}

        if avatar_rgba is None:
            return result

        try:
            # 1. 形象 → 256D 特征
            feature = self._avatar_to_feature(avatar_rgba)
            if feature is None:
                return result

            # 2. 缓存对比（自我相似度）
            if self._last_observation_cache is not None:
                self._stats["last_self_similarity"] = float(
                    np.dot(feature, self._last_observation_cache) /
                    (np.linalg.norm(feature) * np.linalg.norm(self._last_observation_cache) + 1e-8)
                )
            self._last_observation_cache = feature.copy()

            # 3. 获取认知矩阵
            orch = self._get_learn_orchestrator(system)
            if orch is None:
                return result

            # 4. 记录注入前状态
            prev_coherence = 0.5
            prev_entropy = 0.5
            if orch._consciousness is not None and hasattr(orch._consciousness, 'get_consciousness_state'):
                try:
                    prev_state = orch._consciousness.get_consciousness_state()
                    prev_coherence = float(prev_state.get('coherence', 0.5))
                    prev_entropy = float(prev_state.get('entropy', 0.5))
                except Exception as e:
                    logger.debug("inject 操作失败: %s", e)

            # 5. 注入认知矩阵（与 PerceptionBridge 相同的接口）
            #    但 label 标记为 "self_observation" 以区分外部感知
            try:
                attn = orch._extract_attention_from_model() if hasattr(
                    orch, '_extract_attention_from_model') else None
                stability = orch._get_verification_stability() if hasattr(
                    orch, '_get_verification_stability') else 0.5
            except Exception:
                attn = None
                stability = 0.5

            if hasattr(orch, '_hilbert_bridge') and orch._hilbert_bridge is not None:
                try:
                    hib_result = orch._hilbert_bridge.feed(feature, concept_label="self_observation")
                    hilbert_sf = hib_result.stability_factor
                except Exception:
                    hilbert_sf = stability
            else:
                hilbert_sf = stability

            if orch._consciousness is not None:
                orch._consciousness.update(
                    feature, attention=attn,
                    residual=True, residual_weight=hilbert_sf * 0.35
                )

            # 6. 记录注入后状态变化
            if orch._consciousness is not None and hasattr(orch._consciousness, 'get_consciousness_state'):
                try:
                    post_state = orch._consciousness.get_consciousness_state()
                    post_coherence = float(post_state.get('coherence', 0.5))
                    post_entropy = float(post_state.get('entropy', 0.5))
                    result["coherence_shift"] = post_coherence - prev_coherence
                    result["entropy_shift"] = post_entropy - prev_entropy
                    self._stats["last_coherence_shift"] = result["coherence_shift"]
                    self._stats["last_entropy_shift"] = result["entropy_shift"]
                except Exception as e:
                    logger.debug("inject 操作失败: %s", e)

            self._stats["injections"] += 1
            result["success"] = True

        except Exception as e:
            logger.debug("SelfObservationBridge 注入异常: %s", e)

        return result

    def _avatar_to_feature(self, rgba: np.ndarray) -> Optional[np.ndarray]:
        """RGBA 形象 → 256D 归一化特征向量"""
        try:
            if rgba.ndim != 3 or rgba.shape[-1] < 3:
                return None

            h, w = rgba.shape[:2]
            small_h, small_w = min(h, self._size), min(w, self._size)

            # 多视角特征提取
            features = []

            # 整体颜色直方图 (64D)
            rgb = rgba[:small_h, :small_w, :3].astype(np.float32) / 255.0
            for c in range(3):
                hist, _ = np.histogram(rgb[:, :, c].ravel(), bins=16, range=(0, 1))
                features.append(hist.astype(np.float32) / max(hist.sum(), 1))
            color_feat = np.concatenate(features[:3])  # 48D

            # 结构特征 (降采样 → 64D)
            step_h = max(1, h // 16)
            step_w = max(1, w // 16)
            struct = rgb[::step_h, ::step_w, :]
            struct = struct[:16, :16, :]
            struct_flat = struct.reshape(-1)[:64].astype(np.float32)

            # Alpha 通道特征 (16D)
            if rgba.shape[-1] >= 4:
                alpha = rgba[:small_h, :small_w, 3].astype(np.float32) / 255.0
                alpha_hist, _ = np.histogram(alpha.ravel(), bins=16, range=(0, 1))
                alpha_feat = alpha_hist.astype(np.float32) / max(alpha_hist.sum(), 1)
            else:
                alpha_feat = np.zeros(16, dtype=np.float32)

            # 对称性特征 (16D)
            sym_feat = np.zeros(16, dtype=np.float32)
            mid = w // 2
            left = rgb[:, :mid, :].mean(axis=(0, 1))
            right_flip = rgb[:, mid:, :][:, ::-1, :].mean(axis=(0, 1))
            sym_feat[:3] = 1.0 - np.abs(left - right_flip)
            sym_feat[3:6] = left
            sym_feat[6:9] = right_flip
            sym_feat = sym_feat / (np.linalg.norm(sym_feat) + 1e-8)

            # 拼接
            combined = np.concatenate([color_feat, struct_flat[:64], alpha_feat, sym_feat])
            if combined.size >= 256:
                return combined[:256].astype(np.float32)
            return np.pad(combined, (0, 256 - combined.size)).astype(np.float32)

        except Exception as e:
            logger.debug("avatar_to_feature 失败: %s", e)
            return None

    def _get_learn_orchestrator(self, system=None):
        if system is not None:
            return getattr(system, 'learn_orchestrator', None)
        try:
            s = get_system()
            return getattr(s, 'learn_orchestrator', None)
        except Exception:
            return None

    def get_statistics(self) -> Dict[str, Any]:
        return dict(self._stats)


__all__ = ["SelfObservationBridge"]
