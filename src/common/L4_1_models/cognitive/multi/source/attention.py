# -*- coding: utf-8 -*-
"""多源注意力融合引擎 — 斯坦福A会思路在天道系统中的应用

核心理念（借鉴论文）:
  1. 多源交叉注意力: 每个模态(视觉/知识/物理)独立K/V投影, 共享Q
  2. 动态门控融合: 认知状态(能量/熵/注意力)驱动的自适应权重
  3. 多尺度特征融合: 粗粒度全局 + 细粒度局部 → 分层聚合

设计哲学:
  - 零外部依赖（纯 NumPy, 与认知矩阵的 4D 张量模型兼容）
  - 维对齐: QKV 投影维度 = entity_dim(64), 与 MultimodalCognitiveMatrix 一致
  - 可替换: 直接替换原有静态 alpha/beta/gamma 加权融合
"""

import logging
from common.L1_0_definitions.brand import get_logger
from typing import Any, Dict, List, Optional, Union

import numpy as np

logger = get_logger("multi_source_attention")


from common.L3_0_base import BaseModule
class MultiSourceGate(BaseModule):
    """认知状态驱动的动态门控 — 根据(energy, entropy, attention)输出多源权重

    设计逻辑:
      - 高能量(>0.7): 强化外部感知(视觉权重↑)，主动探索
      - 高熵(>0.5): 强化内部知识(知识权重↑)，发散联想
      - 高注意力(>0.6): 强化物理推理(世界模型权重↑)，精确建模
    """

    def __init__(self, num_sources: int = 3,
                  base_weights: Optional[np.ndarray] = None):
        self._num_sources = num_sources
        self._base_weights = (base_weights if base_weights is not None
                                else np.array([0.3, 0.4, 0.3], dtype=np.float32))
        self._temperature: float = 1.0
        self._history: List[np.ndarray] = []
        self._last_gate: np.ndarray = self._base_weights.copy()

    @property
    def current_weights(self) -> np.ndarray:
        return self._last_gate.copy()

    def forward(self, energy: float, entropy: float, attention: float,
                 source_qualities: Optional[np.ndarray] = None
                 ) -> np.ndarray:
        """计算动态多源权重

        Args:
            energy: 认知能量 [0, 1]
            entropy: 认知熵 [0, 1]
            attention: 注意力聚焦度 [0, 1]
            source_qualities: 各源特征质量 (可选, shape=(num_sources,))

        Returns:
            归一化的多源权重 (shape=(num_sources,))
        """
        energy = float(np.clip(energy, 0.0, 1.0))
        entropy = float(np.clip(entropy, 0.0, 1.0))
        attention = float(np.clip(attention, 0.0, 1.0))

        raw = self._base_weights.copy()

        visual_boost = 1.0 + energy * 0.8
        knowledge_boost = 1.0 + entropy * 0.6
        physics_boost = 1.0 + attention * 0.7

        if self._num_sources >= 1:
            raw[0] *= visual_boost
        if self._num_sources >= 2:
            raw[1] *= knowledge_boost
        if self._num_sources >= 3:
            raw[2] *= physics_boost

        if source_qualities is not None:
            quality = np.asarray(source_qualities, dtype=np.float32).ravel()
            n = min(len(quality), self._num_sources)
            raw[:n] *= (0.5 + 0.5 * quality[:n])

        exp = np.exp(raw / self._temperature)
        gated = exp / (exp.sum() + 1e-8)

        self._last_gate = gated.astype(np.float32)
        self._history.append(self._last_gate.copy())
        if len(self._history) > 200:
            self._history = self._history[-200:]

        return self._last_gate.copy()

    def get_stats(self) -> Dict[str, Any]:
        return {
            "num_sources": self._num_sources,
            "base_weights": self._base_weights.tolist(),
            "current_weights": self._last_gate.tolist(),
            "temperature": self._temperature,
            "history_len": len(self._history),
        }


class MultiSourceFusion(BaseModule):
    """多源交叉注意力融合 — 替代静态加权和的核心模块

    架构:
        主状态(Q_query) → [0. entity_dim, 0. relation_dim, :]
        源1(视觉) ≡ K1/V1 — entity_dim 逐实体
        源2(知识) ≡ K2/V2 — relation_dim 逐关系
        源3(物理) ≡ K3/V3 — state_dim 逐状态

        attention_i = softmax(Q @ K_i^T / sqrt(d_k))
        fused = Σ gate_i × (attention_i @ V_i)

    维对齐:
        d_model = entity_dim = 64
        输出 shape = (entity_dim, relation_dim, state_dim) = 与认知矩阵切片一致
    """

    def __init__(self, entity_dim: int = 64, relation_dim: int = 32,
                  state_dim: int = 128, num_sources: int = 3,
                  use_scaled_dot: bool = True):
        self._entity_dim = entity_dim
        self._relation_dim = relation_dim
        self._state_dim = state_dim
        self._num_sources = num_sources
        self._use_scaled_dot = use_scaled_dot
        self._d_k = entity_dim

        self._K_proj: List[np.ndarray] = []
        self._V_proj: List[np.ndarray] = []
        self._Q_proj = np.eye(entity_dim, dtype=np.float32)

        self._init_projections()

        self._gate = MultiSourceGate(num_sources=num_sources,
                                       base_weights=np.array([0.33, 0.34, 0.33], dtype=np.float32))
        self._suppressor = None

    def bind_suppressor(self, suppressor: Any) -> None:
        self._suppressor = suppressor

    def _init_projections(self) -> None:
        for i in range(self._num_sources):
            K = np.eye(self._entity_dim, dtype=np.float32) * (0.8 + 0.2 * (i + 1) / self._num_sources)
            V = np.eye(self._entity_dim, dtype=np.float32) * (0.9 + 0.1 * (i + 1) / self._num_sources)
            self._K_proj.append(K)
            self._V_proj.append(V)

    @property
    def gate(self) -> MultiSourceGate:
        return self._gate

    def register_source_projections(self, source_index: int,
                                      K: np.ndarray, V: np.ndarray) -> None:
        self._K_proj[source_index] = np.asarray(K, dtype=np.float32)
        self._V_proj[source_index] = np.asarray(V, dtype=np.float32)

    def forward(self, visual_feat: np.ndarray,
                 knowledge_feat: np.ndarray,
                 physics_feat: np.ndarray,
                 cognitive_state: Optional[Dict[str, float]] = None,
                 return_attentions: bool = False) -> Union[np.ndarray, Dict[str, Any]]:
        """多源交叉注意力前向传播

        Args:
            visual_feat: 视觉特征 (天网)
            knowledge_feat: 知识特征 (天书)
            physics_feat: 物理特征 (世界模型)
            cognitive_state: 可选的认知状态 {'energy':, 'entropy':, 'attention':}
            return_attentions: 是否返回中间注意力矩阵

        Returns:
            融合后的 3D 切片 shape=(entity_dim, relation_dim, state_dim)
            或 dict {'fused': ..., 'gate_weights': ..., 'attentions': ...}
        """
        v1 = np.asarray(visual_feat, dtype=np.float32).ravel()
        v1 = self._pad_or_truncate(v1, self._entity_dim)
        k1 = np.asarray(knowledge_feat, dtype=np.float32).ravel()
        k1 = self._pad_or_truncate(k1, self._entity_dim)
        p1 = np.asarray(physics_feat, dtype=np.float32).ravel()
        p1 = self._pad_or_truncate(p1, self._entity_dim)

        source_features = [v1, k1, p1]

        Q_all = np.zeros((3, self._entity_dim), dtype=np.float32)
        for i in range(self._num_sources):
            Q_all[i] = self._Q_proj @ source_features[i]

        raw_scores = Q_all @ Q_all.T
        if self._use_scaled_dot:
            raw_scores = raw_scores / np.sqrt(float(self._d_k))

        if self._suppressor is not None:
            try:
                bias = self._suppressor.compute_attention_guard(
                    num_tokens=self._num_sources,
                    time_tags=None,
                    event_tags=None,
                    fact_ids=[f"src_{i}" for i in range(self._num_sources)])
                n = min(raw_scores.shape[0], bias.shape[0])
                raw_scores[:n, :n] += bias[:n, :n]
            except Exception as e:
                logger.debug("forward 执行失败: %s", e)
                import traceback; import logging
                get_logger("multi_source_attention").debug('skip: %s', traceback.format_exc()[-120:])
        attended_contributions = []
        attention_maps = []

        for i in range(self._num_sources):
            Ki = self._K_proj[i] @ source_features[i]
            self._V_proj[i] @ source_features[i]

            scores = Q_all @ Ki
            if self._use_scaled_dot:
                scores = scores / np.sqrt(float(self._d_k))

            scores_biased = scores + raw_scores[i]

            attn = self._softmax_1d(scores_biased)
            attention_maps.append(attn)

            Vi_basis = Q_all
            attended = np.dot(attn, Vi_basis)
            attended_contributions.append(attended)

        if cognitive_state:
            gate_weights = self._gate.forward(
                energy=cognitive_state.get("energy", 0.5),
                entropy=cognitive_state.get("entropy", 0.3),
                attention=cognitive_state.get("attention", 0.5),
            )
        else:
            gate_weights = self._gate.current_weights

        contributions = np.array(attended_contributions, dtype=np.float32)
        fused_entity = np.sum(
            contributions * gate_weights.reshape(-1, 1), axis=0)

        entity_vec = self._pad_or_truncate(fused_entity.ravel(), self._entity_dim)
        relation_vec = self._pad_or_truncate(
            np.asarray(knowledge_feat, dtype=np.float32).ravel(),
            self._relation_dim)
        state_vec = self._pad_or_truncate(
            np.asarray(physics_feat, dtype=np.float32).ravel(),
            self._state_dim)

        fused = np.zeros(
            (self._entity_dim, self._relation_dim, self._state_dim),
            dtype=np.float32)
        for i in range(self._entity_dim):
            fused[i, :, :] = entity_vec[i] * np.outer(relation_vec, state_vec)

        if return_attentions:
            return {
                "fused": fused,
                "gate_weights": gate_weights,
                "attentions": attention_maps,
                "d_k": self._d_k,
            }
        return fused

    def fused_to_3d(self, entity_vec: np.ndarray,
                     relation_vec: np.ndarray,
                     state_vec: np.ndarray) -> np.ndarray:
        """将三维特征展开为与认知矩阵切片一致的 3D 张量"""
        ev = np.asarray(entity_vec, dtype=np.float32).ravel()[:self._entity_dim]
        rv = np.asarray(relation_vec, dtype=np.float32).ravel()[:self._relation_dim]
        sv = np.asarray(state_vec, dtype=np.float32).ravel()[:self._state_dim]

        fused = np.zeros(
            (self._entity_dim, self._relation_dim, self._state_dim),
            dtype=np.float32)

        fused[:, :, 0] = ev.reshape(-1, 1) * rv.reshape(1, -1)
        for i in range(self._entity_dim):
            fused[i, :, :] += ev[i] * 0.05 * np.outer(rv, sv)

        return fused

    @staticmethod
    def _softmax_1d(vec: np.ndarray) -> np.ndarray:
        v = vec - vec.max()
        exp = np.exp(v)
        return exp / (exp.sum() + 1e-10)

    @staticmethod
    def _pad_or_truncate(vec: np.ndarray, dim: int) -> np.ndarray:
        if len(vec) < dim:
            padded = np.zeros(dim, dtype=np.float32)
            padded[:len(vec)] = vec
            return padded
        return vec[:dim].astype(np.float32)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "entity_dim": self._entity_dim,
            "relation_dim": self._relation_dim,
            "state_dim": self._state_dim,
            "num_sources": self._num_sources,
            "d_k": self._d_k,
            "use_scaled_dot": self._use_scaled_dot,
            "gate": self._gate.get_stats(),
        }


class ScaledOpticalFlow(BaseModule):
    """多尺度光流融合 — 粗/中/细三层, 注意力加权聚合

    借鉴论文思路: 低层细节+高层语义 → 分层融合

    尺度:
      scale=1.0  — 原始分辨率 (细节: 局部运动)
      scale=0.5  — 半分辨率 (中层: 区域运动)
      scale=0.25 — 四分之一分辨率 (全局: 整体运动趋势)

    attn融合: 认知能量状态驱动各层权重
    """

    def __init__(self, scales: Optional[List[float]] = None,
                  use_gaussian_pyramid: bool = False):
        self._scales = scales or [1.0, 0.5, 0.25]
        self._use_gaussian_pyramid = use_gaussian_pyramid
        self._last_flows: Dict[float, np.ndarray] = {}
        self._last_fused: Optional[np.ndarray] = None
        self._compute_count: int = 0

    def compute_single(self, frame_prev: np.ndarray, frame_next: np.ndarray,
                        scale: float = 1.0) -> np.ndarray:
        """计算单一尺度的光流"""
        import cv2
        h, w = frame_prev.shape[:2]
        if scale != 1.0:
            new_w = max(int(w * scale), 8)
            new_h = max(int(h * scale), 8)
            prev_r = cv2.resize(frame_prev, (new_w, new_h))
            next_r = cv2.resize(frame_next, (new_w, new_h))
        else:
            prev_r, next_r = frame_prev, frame_next

        if len(prev_r.shape) == 3:
            prev_gray = cv2.cvtColor(prev_r.astype(np.uint8), cv2.COLOR_BGR2GRAY)
            next_gray = cv2.cvtColor(next_r.astype(np.uint8), cv2.COLOR_BGR2GRAY)
        else:
            prev_gray = prev_r.astype(np.uint8)
            next_gray = next_r.astype(np.uint8)

        poly_n = max(3, min(7, int(5 / scale)))
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, next_gray, None, 0.5, 3, int(15 * scale), 3, poly_n, 1.2, 0)

        if scale != 1.0 and (flow.shape[0] != h or flow.shape[1] != w):
            flow = cv2.resize(flow, (w, h))

        self._last_flows[scale] = flow
        return flow

    def compute_multiscale(self, frame_prev: np.ndarray,
                            frame_next: np.ndarray,
                            cognitive_energy: float = 0.5
                            ) -> Dict[str, Any]:
        """多尺度光流计算 + 认知状态驱动的注意力融合

        Returns:
            dict with 'flow'(H,W,2), 'magnitude'(H,W), 'scale_flows', 'attention_weights'
        """
        self._compute_count += 1
        flows = {}
        for scale in self._scales:
            flows[scale] = self.compute_single(frame_prev, frame_next, scale)

        energy = float(np.clip(cognitive_energy, 0.0, 1.0))

        scale_names = {
            1.0: "fine", 0.5: "mid", 0.25: "coarse", 0.125: "global",
        }

        weights = {}
        for i, scale in enumerate(self._scales):
            base_w = 1.0 / len(self._scales)

            if scale <= 0.25:
                base_w += energy * 0.15
            elif scale <= 0.5:
                base_w += energy * 0.05
            else:
                base_w -= energy * 0.1

            base_w = max(0.1, base_w)
            weights[scale] = base_w

        total_w = sum(weights.values()) + 1e-8
        for s in weights:
            weights[s] /= total_w

        h, w = frame_prev.shape[:2]
        fused_flow = np.zeros((h, w, 2), dtype=np.float32)
        for scale, flow in flows.items():
            fused_flow += flow * weights[scale]

        magnitude = np.sqrt(
            fused_flow[:, :, 0] ** 2 + fused_flow[:, :, 1] ** 2)

        self._last_fused = fused_flow

        return {
            "flow": fused_flow,
            "magnitude": magnitude,
            "mean_magnitude": float(np.mean(magnitude)),
            "scale_flows": {scale_names.get(s, s): f
                            for s, f in flows.items()},
            "attention_weights": {scale_names.get(s, s): w
                                   for s, w in weights.items()},
        }

    def get_stats(self) -> Dict[str, Any]:
        return {
            "scales": self._scales,
            "compute_count": self._compute_count,
            "has_fused": self._last_fused is not None,
            "mean_magnitude": float(np.mean(self._last_fused)) if self._last_fused is not None else 0.0,
        }


def demo_multi_source():
    print("=" * 60)
    print("  🔀 天道系统 - 多源注意力融合演示")
    print("=" * 60)

    msa = MultiSourceFusion(entity_dim=64, relation_dim=32, state_dim=128)

    visual = np.random.randn(64) * 0.2 + 0.5
    knowledge = np.random.randn(32) * 0.15 + 0.4
    physics = np.random.randn(128) * 0.1 + 0.3

    print("\n🧠 静态融合 (无认知状态):")
    fused = msa.forward(visual, knowledge, physics)
    print(f"  融合张量: shape={fused.shape} mean={fused.mean():.4f} std={fused.std():.4f}")
    print(f"  门控权重: {msa.gate.current_weights.round(3).tolist()}")

    print("\n⚡ 动态融合 (高能量/专注状态):")
    result = msa.forward(
        visual, knowledge, physics,
        cognitive_state={"energy": 0.9, "entropy": 0.1, "attention": 0.95},
        return_attentions=True)
    print(f"  门控权重: {result['gate_weights'].round(3).tolist()}")
    print("  权重说明: 高能量→视觉↑ 低熵→知识↓ 高专注→物理↑")

    print("\n🌊 发散联想状态 (高熵/低能量):")
    result2 = msa.forward(
        visual, knowledge, physics,
        cognitive_state={"energy": 0.3, "entropy": 0.9, "attention": 0.2},
        return_attentions=True)
    print(f"  门控权重: {result2['gate_weights'].round(3).tolist()}")
    print("  权重说明: 低能量→视觉↓ 高熵→知识↑ 低专注→物理↓")

    print(f"\n📊 统计: {msa.get_stats()}")

    print("\n🌊 多尺度光流演示 (离线):")
    sof = ScaledOpticalFlow(scales=[1.0, 0.5, 0.25])
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    for s in [1.0, 0.5, 0.25]:
        f = sof.compute_single(frame, frame + 5, scale=s)
        print(f"  scale={s}: mean_mag={np.mean(np.sqrt(f[:,:,0]**2 + f[:,:,1]**2)):.4f}")

    print(f"\n📊 光流统计: {sof.get_stats()}")
    print("=" * 60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    demo_multi_source()
