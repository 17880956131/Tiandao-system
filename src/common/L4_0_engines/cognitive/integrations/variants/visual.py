# -*- coding: utf-8 -*-
"""
视觉→认知脉冲桥 — YOLO检测→脉冲编码→突触滤波→认知矩阵注入

四层管线:
  VisualDetectBridge    — YOLO/TiandaoDetector→标准化Detection向量
  VisualSpikeEncoder    — 速率编码+时间编码+群体编码→脉冲序列
  SynapticCurrentFilter — α函数PSC+指数衰减→连续突触电流
  CognitiveStateInjector — 突触电流→认知矩阵加权注入+相似度匹配+实体激活

数据流 (对应你的五步描述):
  图片 → YOLO → [label/conf/bbox/features] → 脉冲编码(速率+群体)
       → SNN/LNN(可选) → α突触滤波 → 连续电流 I_vis(t)
       → 认知矩阵: M' = α·M + (1-α)·w·I_vis → 状态更新

关键公式:
  速率编码:  P(spike) = value × max_rate × dt  (Poisson)
  时间编码:  t_spike = (1-value) × T           (早=大值)
  α突触:    I(t) = Σ (t-t_i)/τ × exp(-(t-t_i)/τ)  (PSC)
  加权注入:  M_new = EMA(M_old, I_vis × cosine_sim(feat, entity))

用法:
  from common.L5_0_core.visual_cognitive_bridge import VisualToCognitiveBridge
  bridge = VisualToCognitiveBridge(entity_dim=128, time_steps=50)
  visual_state = bridge.process_detections(yolo_detections)
  # → cognitive_matrix updated, returns {awareness, attention, energy, coherence}
"""
from __future__ import annotations
import warnings
warnings.warn(
    "This module is deprecated. Use common.L3_0_base.OmniCrossModalFusion instead.\n"
    "See foundation/omni_cross_modal.py for the unified cross-modal fusion API.",
    DeprecationWarning, stacklevel=2
)

from common.L3_0_base import BaseModule

import time
import logging
from typing import Dict, Optional, Any, List, Tuple

import numpy as np

from ._types import SpikeTrain, SynapticCurrent, VisualCognitiveState

logger = logging.getLogger('VisualCognitiveBridge')


# ═══ 1. VisualDetectBridge ═══

class VisualDetectBridge(BaseModule):
    """标准化检测结果 — 兼容YOLOChain+TiandaoDetector+传统CV"""

    def __init__(self, feature_dim: int = 128):
        self.feature_dim = feature_dim

    def from_yolo_chain(self, yolo_dets: List[Dict[str, Any]]) -> np.ndarray:
        return self._to_matrix(yolo_dets)

    def from_detector_outputs(self, td_dets: List[Dict[str, Any]]) -> np.ndarray:
        return self._to_matrix(td_dets)

    def _to_matrix(self, dets: List[Dict[str, Any]]) -> np.ndarray:
        max_dets = max(len(dets), 1)
        mat = np.zeros((max_dets, self.feature_dim), dtype=np.float32)
        for i, d in enumerate(dets):
            if i >= max_dets:
                break
            conf = d.get("confidence", 0.5)
            bbox = d.get("bbox", (0, 0, 1, 1))
            if len(bbox) == 4:
                bx, by, bw, bh = bbox
                bx0 = float(bx); by0 = float(by)
                bw0 = max(float(bw) - float(bx), 0.01)
                bh0 = max(float(bh) - float(by), 0.01)
            else:
                bx0, by0, bw0, bh0 = 0.0, 0.0, 0.5, 0.5

            cx = bx0 + bw0 / 2; cy = by0 + bh0 / 2
            area = bw0 * bh0; aspect = bw0 / max(bh0, 0.01)

            label_hash = abs(hash(d.get("label", "unknown"))) % 1000 / 1000.0

            feats = np.array([
                conf, cx / 640.0, cy / 640.0, min(bw0 / 640.0, 1.0),
                min(bh0 / 640.0, 1.0), min(area / 409600.0, 1.0),
                min(aspect / 5.0, 1.0), label_hash,
            ], dtype=np.float32)

            if len(feats) < self.feature_dim:
                feats = np.pad(feats, (0, self.feature_dim - len(feats)))
            mat[i, :self.feature_dim] = feats[:self.feature_dim]
        return mat


# ═══ 2. VisualSpikeEncoder ═══

class VisualSpikeEncoderVisual(BaseModule):
    """
    视觉→脉冲编码 — 速率+时间+群体三种编码策略

    编码策略:
      速率编码 (Rate): confidence×max_rate → Poisson脉冲序列
        - 高置信度检测 → 密集脉冲 → 强感知信号
        - 低置信度检测 → 稀疏脉冲 → 弱感知信号

      时间编码 (Temporal): (1-value)×T → 延迟脉冲
        - 高显著目标 → 早发放 → 认知矩阵优先处理
        - 低显著目标 → 晚发放 → 背景信息

      群体编码 (Population): 每维→多神经元, Gaussian偏好
        - 每维坐标/特征分配4个神经元
        - 各神经元有不同偏好中心
        - 群体活动模式唯一编码连续值

    输出格式:
      每个检测 → (entity_dim, time_steps) 脉冲矩阵
      整个场景 → (total_neurons, time_steps) 脉冲矩阵
    """

    def __init__(
        self, entity_dim: int = 128, time_steps: int = 50,
        max_rate: int = 100, dt: float = 0.001,
        pop_size: int = 4,
    ):
        self.entity_dim = entity_dim
        self.time_steps = time_steps
        self.max_rate = max_rate
        self.dt = dt
        self.pop_size = pop_size
        self._pref_centers = np.linspace(-2, 2, pop_size, dtype=np.float32)
        self._pref_width = 1.0 / max(pop_size, 1)

    def encode_detections(self, detection_matrix: np.ndarray) -> SpikeTrain:
        nd, fd = detection_matrix.shape

        per_det_neurons = min(self.entity_dim // max(nd, 1), fd * self.pop_size)
        total_neurons = nd * per_det_neurons
        spikes = np.zeros((total_neurons, self.time_steps), dtype=np.float32)

        for det_i in range(nd):
            offset = det_i * per_det_neurons
            conf = detection_matrix[det_i, 0]
            base_rate = conf * self.max_rate

            for t in range(self.time_steps):
                for feat_j in range(min(fd, per_det_neurons // self.pop_size)):
                    val = detection_matrix[det_i, feat_j]
                    for pop_k in range(self.pop_size):
                        dist = (val - self._pref_centers[pop_k]) / max(self._pref_width, 0.01)
                        rate = base_rate * max(0.0, np.exp(-0.5 * dist * dist))
                        nid = offset + feat_j * self.pop_size + pop_k
                        if nid < total_neurons and np.random.random() < rate * self.dt:
                            spikes[nid, t] = 1.0

        return SpikeTrain(
            data=spikes, time_steps=self.time_steps,
            neuron_count=total_neurons, encoding_method="rate_population",
            source="visual_detections",
        )

    def encode_temporal(self, detection_matrix: np.ndarray) -> SpikeTrain:
        nd, fd = detection_matrix.shape
        per_det_neurons = min(self.entity_dim // max(nd, 1), fd)
        total_neurons = nd * per_det_neurons
        spikes = np.zeros((total_neurons, self.time_steps), dtype=np.float32)

        for det_i in range(nd):
            offset = det_i * per_det_neurons
            detection_matrix[det_i, 0]
            for feat_j in range(min(fd, per_det_neurons)):
                val = detection_matrix[det_i, feat_j]
                nid = offset + feat_j
                if nid >= total_neurons:
                    break
                t_spike = int((1.0 - min(abs(val), 1.0)) * (self.time_steps - 1))
                t_spike = max(0, min(t_spike, self.time_steps - 1))
                spikes[nid, t_spike] = 1.0

        return SpikeTrain(
            data=spikes, time_steps=self.time_steps,
            neuron_count=total_neurons, encoding_method="temporal",
            source="visual_detections",
        )

    def encode_bbox_as_population(self, bboxes: List[Tuple[float, ...]]) -> np.ndarray:
        n_boxes = len(bboxes)
        neurons_per_coord = self.pop_size
        per_box = 4 * neurons_per_coord
        spike_input = np.zeros((n_boxes * per_box, self.time_steps), dtype=np.float32)

        for bi, bbox in enumerate(bboxes):
            coords = [bbox[0], bbox[1],
                      bbox[2] - bbox[0] if len(bbox) == 4 else bbox[2],
                      bbox[3] - bbox[1] if len(bbox) == 4 else bbox[3]]
            for ci, coord_val in enumerate(coords):
                val_norm = coord_val / 640.0
                for pk in range(neurons_per_coord):
                    dist = (val_norm - self._pref_centers[pk]) / max(self._pref_width, 0.01)
                    rate = self.max_rate * max(0.0, np.exp(-0.5 * dist * dist))
                    nid = bi * per_box + ci * neurons_per_coord + pk
                    if nid < spike_input.shape[0]:
                        for t in range(self.time_steps):
                            if np.random.random() < rate * self.dt:
                                spike_input[nid, t] = 1.0
        return spike_input


# ═══ 3. SynapticCurrentFilter ═══

class SynapticCurrentFilter(BaseModule):
    r"""
    α函数突触滤波 — 脉冲→连续突触后电流(PSC)

    公式: I_syn(t) = Σ_i w_i · α(t - t_i)
          其中 α(s) = (s/τ) · exp(-s/τ)  (s≥0)

    实际数值实现 (指数衰减+脉冲叠加):
      I[t] = I[t-1] · exp(-dt/τ) + Σ_spikes w · (dt/τ) · exp(-dt/τ)

    多通道加权:
      每个检测通道有独立的突触权重 w_i (初始化为1.0/n_channels)
      置信度高的检测 → 权重自动偏高 → 电流贡献大
    """

    def __init__(
        self, channel_count: int = 128, tau: float = 15.0,
        dt: float = 0.1, amplitude: float = 1.0,
    ):
        self.channel_count = channel_count
        self.tau = tau
        self.dt = dt
        self.amplitude = amplitude

        self._decay = float(np.exp(-self.dt / self.tau))
        self._alpha_coeff = self.dt / self.tau * self._decay

        self._weights = np.ones(channel_count, dtype=np.float32) / max(channel_count, 1)
        self._current = np.zeros(channel_count, dtype=np.float32)

    def step(self, spike_vector: np.ndarray) -> np.ndarray:
        sv = np.asarray(spike_vector, dtype=np.float32).ravel()
        ch = min(len(sv), self.channel_count)

        self._current[:ch] = self._decay * self._current[:ch]
        self._current[:ch] += self._alpha_coeff * sv[:ch] * self._weights[:ch] * self.amplitude

        return self._current.copy()

    def process_spike_train(self, spike_train: SpikeTrain) -> SynapticCurrent:
        nt = spike_train.neuron_count
        ts = spike_train.time_steps

        ch = min(nt, self.channel_count)
        weights = np.ones(ch, dtype=np.float32) / max(ch, 1)

        current = np.zeros((ch, ts), dtype=np.float32)

        for t in range(ts):
            if t > 0:
                current[:, t] = self._decay * current[:, t - 1]
            spike_vec = spike_train.data[:ch, t]
            current[:, t] += self._alpha_coeff * spike_vec * weights * self.amplitude

        peak = float(np.max(np.abs(current)))
        return SynapticCurrent(
            values=current, time_steps=ts,
            channel_count=current.shape[0],
            peak_amplitude=peak, decay_tau=self.tau,
        )

    def update_weights(self, confidences: np.ndarray):
        conf = np.asarray(confidences, dtype=np.float32).ravel()
        ch = min(len(conf), self.channel_count)
        self._weights[:ch] = conf[:ch] / max(np.sum(conf[:ch]), 1)
        if ch < self.channel_count:
            self._weights[ch:] = 0.0

    def reset(self):
        self._current = np.zeros(self.channel_count, dtype=np.float32)


# ═══ 4. CognitiveStateInjector ═══

class CognitiveStateInjector(BaseModule):
    r"""
    认知状态注入器 — 突触电流→认知矩阵加权更新

    核心公式:
      M_new[entity_i] = α·M_old[entity_i] + (1-α)·similarity_weight_i × I_vis

    similarity_weight_i = cosine_similarity(visual_feature, entity_state_i) × confidence

    实体激活:
      相似度 > threshold → 实体被激活
      最相似实体 → attention_focus
      无匹配 → 创建新实体 (低置信度, 待验证)

    四维认知指标:
      awareness  = 激活实体数 / 总检测数, 置信度加权
      attention  = max(similarity_weight) → 最显著视觉输入
      energy     = Σ(current_amplitude²) → 视觉冲击力
      coherence  = 1 - entropy(similarity分布) → 视觉一致性
    """

    def __init__(
        self, entity_dim: int = 128, state_dim: int = 128,
        ema_alpha: float = 0.90, similarity_thresh: float = 0.3,
    ):
        self.entity_dim = entity_dim
        self.state_dim = state_dim
        self.ema_alpha = ema_alpha
        self.similarity_thresh = similarity_thresh

        self._entities: Dict[str, np.ndarray] = {}
        self._entity_ages: Dict[str, int] = {}
        self._age_counter: int = 0

    def inject(
        self, synaptic_current: SynapticCurrent,
        detection_labels: List[str],
        visual_features: Optional[np.ndarray] = None,
    ) -> VisualCognitiveState:
        self._age_counter += 1

        current_vec = np.mean(synaptic_current.values, axis=1) if synaptic_current.values.ndim == 2 else synaptic_current.values
        current_vec = current_vec.ravel()[:self.entity_dim]

        if len(current_vec) < self.entity_dim:
            current_vec = np.pad(current_vec, (0, self.entity_dim - len(current_vec)))

        energy = float(np.sum(current_vec ** 2)) / max(self.entity_dim, 1)
        peak = synaptic_current.peak_amplitude

        if visual_features is None:
            visual_features = np.eye(min(8, self.entity_dim), self.entity_dim, dtype=np.float32)
        visual_features = np.asarray(visual_features, dtype=np.float32)

        nf = visual_features.shape[0]
        labels = detection_labels[:nf] if detection_labels else [f"obj_{i}" for i in range(nf)]

        sims = []
        active = []
        for i in range(min(nf, len(labels))):
            feat = visual_features[i, :self.entity_dim]
            norm_f = np.linalg.norm(feat)
            if norm_f < 1e-6:
                continue

            best_sim = 0.0
            best_entity = ""
            for ename, evec in self._entities.items():
                ev = evec[:self.entity_dim]
                norm_e = np.linalg.norm(ev)
                if norm_e < 1e-6:
                    continue
                sim = float(np.dot(feat, ev) / (norm_f * norm_e))
                if sim > best_sim:
                    best_sim = sim
                    best_entity = ename

            label = labels[i]
            sims.append(best_sim)

            if best_sim >= self.similarity_thresh:
                if best_entity:
                    ev = self._entities[best_entity][:self.entity_dim]
                    ev_new = self.ema_alpha * ev + (1 - self.ema_alpha) * best_sim * current_vec
                    self._entities[best_entity][:self.entity_dim] = ev_new
                    self._entity_ages[best_entity] = self._age_counter
                    active.append(best_entity)
            else:
                evec = np.zeros(self.entity_dim, dtype=np.float32)
                evec[:len(current_vec)] = current_vec * 0.3
                self._entities[label] = evec
                self._entity_ages[label] = self._age_counter
                active.append(label)

        if not sims:
            return VisualCognitiveState(
                awareness=0.05, attention=0.0, energy=energy,
                coherence=1.0, active_entities=[],
                entity_similarities={}, spike_count=0,
                current_peak=peak, timestamp=time.time(),
            )

        awareness = min(1.0, len(active) / max(len(labels), 1) + peak * 0.2)
        attention = max(sims) if sims else 0.0

        sim_arr = np.array(sims, dtype=np.float32)
        sim_norm = sim_arr / max(sim_arr.sum(), 1e-6)
        entropy = -np.sum(sim_norm * np.log2(sim_norm + 1e-6))
        coherence = 1.0 - min(entropy / 3.0, 1.0)

        return VisualCognitiveState(
            awareness=round(awareness, 4), attention=round(attention, 4),
            energy=round(energy, 4), coherence=round(coherence, 4),
            active_entities=active,
            entity_similarities={labels[i]: sims[i] for i in range(len(sims)) if i < len(labels)},
            spike_count=0,
            current_peak=round(peak, 4), timestamp=time.time(),
        )

    def get_entity_state(self, entity_name: str) -> Optional[np.ndarray]:
        return self._entities.get(entity_name)

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_entities": len(self._entities),
            "active_above_threshold": sum(
                1 for e in self._entities.values() if np.linalg.norm(e) > self.similarity_thresh
            ),
            "ema_alpha": self.ema_alpha,
            "age_counter": self._age_counter,
        }

    def prune_stale(self, max_age: int = 100):
        stale = [e for e, a in self._entity_ages.items()
                 if self._age_counter - a > max_age]
        for e in stale:
            del self._entities[e]
            del self._entity_ages[e]


# ═══ 5. VisualToCognitiveBridge ═══

class VisualToCognitiveBridge(BaseModule):
    """
    视觉→认知脉冲桥 — 四层串联

    YOLO检测 → 标准化 → 脉冲编码 → α突触滤波 → 认知注入

    用法:
      bridge = VisualToCognitiveBridge(entity_dim=128)
      yolo_dets = [{'label':'person','confidence':0.9,'bbox':(10,20,200,300)}]
      state = bridge.pipe(yolo_dets)
    """

    def __init__(
        self, entity_dim: int = 128, time_steps: int = 50,
        tau: float = 15.0, pop_size: int = 4,
        encoding: str = "rate_population",
    ):
        self.bridge_input = VisualDetectBridge(feature_dim=entity_dim)
        self.encoder = VisualSpikeEncoderVisual(
            entity_dim=entity_dim, time_steps=time_steps, pop_size=pop_size,
        )
        self.synapse = SynapticCurrentFilter(
            channel_count=entity_dim, tau=tau,
        )
        self.injector = CognitiveStateInjector(
            entity_dim=entity_dim, state_dim=entity_dim,
        )
        self.time_steps = time_steps
        self._encoding = encoding
        self._stats: Dict[str, Any] = {"pipes": 0}
        self.name = self.__class__.__name__

    def pipe(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        t0 = time.perf_counter()

        det_mat = self.bridge_input.from_yolo_chain(detections)

        if self._encoding == "temporal":
            spike_train = self.encoder.encode_temporal(det_mat)
        else:
            spike_train = self.encoder.encode_detections(det_mat)

        current = self.synapse.process_spike_train(spike_train)

        confidences = np.array([d.get("confidence", 0.5) for d in detections], dtype=np.float32)
        self.synapse.update_weights(confidences)

        labels = [d.get("label", f"obj_{i}") for i, d in enumerate(detections)]
        visual_feats = det_mat

        state = self.injector.inject(current, labels, visual_feats)
        state.spike_count = spike_train.spike_count

        elapsed = (time.perf_counter() - t0) * 1000
        self._stats["pipes"] += 1

        return {
            "cognitive_state": state.to_dict(),
            "spike_count": spike_train.spike_count,
            "spike_mean_rate": round(spike_train.mean_rate, 4),
            "synaptic_peak": round(current.peak_amplitude, 4),
            "synaptic_channels": current.channel_count,
            "time_ms": round(elapsed, 2),
            "encoding": self._encoding,
            "entity_stats": self.injector.get_statistics(),
        }

    def process_multiple_frames(
        self, frames_detections: List[List[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        return [self.pipe(dets) for dets in frames_detections]

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "pipes": self._stats["pipes"],
            "encoding": self._encoding,
            "time_steps": self.time_steps,
            "synapse_tau": self.synapse.tau,
            **self.injector.get_statistics(),
        }

    def reset(self):
        self.synapse.reset()


# ═══ 6. 一键入口 ═══

def create_visual_cognitive_bridge(
    entity_dim: int = 128, time_steps: int = 50,
    tau: float = 15.0, encoding: str = "rate_population",
) -> VisualToCognitiveBridge:
    return VisualToCognitiveBridge(
        entity_dim=entity_dim, time_steps=time_steps,
        tau=tau, encoding=encoding,
    )


# [修复 2026-08-17 代码内部死引用专项]
# 类 VisualSpikeEncoderVisual 为 VisualSpikeEncoder 改名后的实现；
# __all__ 及引用方（cognitive.visual.cognitive.bridge）仍按旧名 VisualSpikeEncoder 导入，
# 补兼容别名。
VisualSpikeEncoder = VisualSpikeEncoderVisual


__all__ = [
    "SpikeTrain", "SynapticCurrent", "VisualCognitiveState",
    "VisualDetectBridge", "VisualSpikeEncoder",
    "SynapticCurrentFilter", "CognitiveStateInjector",
    "VisualToCognitiveBridge", "create_visual_cognitive_bridge",
]
