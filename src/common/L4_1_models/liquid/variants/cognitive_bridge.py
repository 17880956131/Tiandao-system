import logging
from common.L1_0_definitions.brand import get_logger
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import numpy as np

from common.L3_0_base.models_neural.module_builder import ModuleBuilder

logger = logging.getLogger("LiquidCognitiveBridge")

DEFAULT_ENTITY_DIM = 64
DEFAULT_STATE_DIM = 128
DEFAULT_RELATION_DIM = 32
LIF_THRESHOLD = 0.5
LIF_TAU_M = 10.0
LIF_TAU_REF = 2.0
LIF_REST_V = 0.0
LIF_RESET_V = 0.0
STDP_TAU_PRE = 20.0
STDP_TAU_POST = 20.0
STDP_A_PLUS = 0.01
STDP_A_MINUS = 0.012
LATERAL_INHIBITION_STRENGTH = -0.3
LATERAL_EXCITATION_STRENGTH = 0.2
MAX_WEIGHT = 1.0
MIN_WEIGHT = -1.0


from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.liquid.cognitive_bridge_types import SpikeEvent, EntityState


# [P444] 横向连接 STDP 更新为非梯度机制（生物合理性设计），未注册 nn.Parameter，未接入 unified_training
# [P444-torch化 2026-10-01] W_lateral/W_vertical 已注册 nn.Parameter，propagate 可微；STDP 为非梯度更新规则保留；未接入 unified_training
class LateralConnectionMatrix(nn.Module, BaseModule):
    def __init__(self, entity_dim: int = DEFAULT_ENTITY_DIM,
                 relation_dim: int = DEFAULT_RELATION_DIM):
        nn.Module.__init__(self)
        self.entity_dim = entity_dim
        self.relation_dim = relation_dim
        self.W_lateral = nn.Parameter(
            torch.randn(entity_dim, entity_dim) * 0.02)
        self.W_vertical = nn.Parameter(
            torch.randn(relation_dim, relation_dim) * 0.02)
        self.pre_trace = np.zeros(entity_dim, dtype=np.float32)
        self.post_trace = np.zeros(entity_dim, dtype=np.float32)
        self.spike_raster: deque = deque(maxlen=1000)
        self.activation_history: deque = deque(maxlen=500)
        self.stdp_lr: float = 0.005

    def initialize_connections(self, net_type: str = "balanced") -> None:
        if net_type == "balanced":
            sign = np.random.choice([-1, 1], size=(self.entity_dim, self.entity_dim), p=[0.5, 0.5])
            magnitude = np.random.uniform(0.0, 0.1, (self.entity_dim, self.entity_dim))
            W_np = (sign * magnitude).astype(np.float32)
            np.fill_diagonal(W_np, 0.0)
        elif net_type == "small_world":
            W_np = np.random.randn(self.entity_dim, self.entity_dim).astype(
                np.float32) * 0.05
            mask = np.random.random((self.entity_dim, self.entity_dim)) < 0.1
            W_np[~mask] = 0.0
            np.fill_diagonal(W_np, 0.0)
        elif net_type == "hebbian_seed":
            W_np = np.eye(self.entity_dim, dtype=np.float32) * 0.05
            for i in range(self.entity_dim):
                neighbors = [(i + j) % self.entity_dim for j in range(1, 4)]
                for n in neighbors:
                    W_np[i, n] = np.random.uniform(0.01, 0.08)
            np.fill_diagonal(W_np, 0.0)
        else:
            return
        with torch.no_grad():
            self.W_lateral.data.copy_(torch.from_numpy(W_np))

    def propagate(self, entity_activations):
        """横向传播。torch 张量输入走 autograd（W_lateral 可反传）；numpy 输入走兼容路径返回 numpy。"""
        is_tensor = torch.is_tensor(entity_activations)
        if is_tensor:
            act_t = entity_activations
            if act_t.dtype != torch.float32:
                act_t = act_t.float()
        else:
            act_t = torch.from_numpy(np.ascontiguousarray(
                np.asarray(entity_activations, dtype=np.float32)))
        act_t = act_t[:self.entity_dim].contiguous()
        if act_t.numel() < self.entity_dim:
            padded = torch.zeros(self.entity_dim, dtype=torch.float32)
            padded[:act_t.numel()] = act_t
            act_t = padded
        lateral = self.W_lateral @ act_t
        lateral_inh = torch.clamp(lateral, max=0.0)
        lateral_exc = torch.clamp(lateral, min=0.0)
        result = act_t + LATERAL_EXCITATION_STRENGTH * lateral_exc + \
            LATERAL_INHIBITION_STRENGTH * lateral_inh
        result = torch.clamp(result, -2.0, 2.0)
        if not is_tensor:
            return result.detach().numpy().astype(np.float32)
        return result

    def stdp_update(self, pre_spikes: np.ndarray, post_spikes: np.ndarray,
                    dt: float = 1.0) -> np.ndarray:
        pre = np.asarray(pre_spikes, dtype=np.float32)[:self.entity_dim]
        post = np.asarray(post_spikes, dtype=np.float32)[:self.entity_dim]

        pre_decay = np.exp(-dt / STDP_TAU_PRE)
        post_decay = np.exp(-dt / STDP_TAU_POST)

        delta_W = np.zeros((self.entity_dim, self.entity_dim), dtype=np.float32)
        for j in range(self.entity_dim):
            if post[j] > 0:
                delta_W[j, :] += STDP_A_PLUS * self.pre_trace
            if pre[j] > 0:
                delta_W[:, j] -= STDP_A_MINUS * self.post_trace

        self.pre_trace = self.pre_trace * pre_decay + pre
        self.post_trace = self.post_trace * post_decay + post

        with torch.no_grad():
            self.W_lateral.data += self.stdp_lr * torch.from_numpy(delta_W)
            self.W_lateral.data.fill_diagonal_(0.0)
            self.W_lateral.data.clamp_(MIN_WEIGHT, MAX_WEIGHT)
        return delta_W

    def apply_homeostasis(self, target_rate: float = 0.1,
                          homeo_lr: float = 0.0001) -> None:
        if len(self.activation_history) < 10:
            return
        rates = np.zeros(self.entity_dim, dtype=np.float32)
        count = min(100, len(self.activation_history))
        for act in list(self.activation_history)[-count:]:
            act_arr = np.asarray(act, dtype=np.float32)[:self.entity_dim]
            if len(act_arr) < self.entity_dim:
                padded = np.zeros(self.entity_dim, dtype=np.float32)
                padded[:len(act_arr)] = act_arr
                act_arr = padded
            rates += act_arr / count
        with torch.no_grad():
            for i in range(self.entity_dim):
                rate_error = rates[i] - target_rate
                self.W_lateral.data[:, i] -= homeo_lr * rate_error
            self.W_lateral.data.clamp_(MIN_WEIGHT, MAX_WEIGHT)
            self.W_lateral.data.fill_diagonal_(0.0)

    def get_adjacency_stats(self) -> Dict[str, Any]:
        W = self.W_lateral.detach().cpu().numpy()
        return {
            "mean": float(np.mean(np.abs(W))),
            "max": float(np.max(np.abs(W))),
            "sparsity": float(np.mean(np.abs(W) < 0.001)),
            "pos_ratio": float(np.mean(W > 0)),
            "neg_ratio": float(np.mean(W < 0)),
        }

    def get_top_connections(self, top_k: int = 10) -> List[Tuple[int, int, float]]:
        W = self.W_lateral.detach().cpu().numpy()
        abs_W = np.abs(W).copy()
        np.fill_diagonal(abs_W, 0)
        flat_indices = np.argsort(abs_W, axis=None)[-top_k:]
        rows, cols = np.unravel_index(flat_indices, abs_W.shape)
        return [(int(r), int(c), float(W[r, c]))
                for r, c in zip(rows, cols)]


class MembranePotentialDynamics(BaseModule):
    def __init__(self, entity_dim: int = DEFAULT_ENTITY_DIM,
                 state_dim: int = DEFAULT_STATE_DIM,
                 threshold: float = LIF_THRESHOLD,
                 tau_m: float = LIF_TAU_M,
                 tau_ref: float = LIF_TAU_REF):
        self.entity_dim = entity_dim
        self.state_dim = state_dim
        self.threshold = threshold
        self.tau_m = tau_m
        self.tau_ref = tau_ref
        self.V = np.random.uniform(0, 0.1, (entity_dim, state_dim)).astype(np.float32)
        self.refractory = np.zeros(entity_dim, dtype=np.int32)
        self.spike_counts = np.zeros(entity_dim, dtype=np.int32)
        self.last_spike_time = np.zeros(entity_dim, dtype=np.float64)
        self.spike_raster: deque = deque(maxlen=2000)
        self.total_spikes: int = 0
        self.synaptic_input = np.zeros((entity_dim, state_dim), dtype=np.float32)
        self.adaptation_current = np.zeros((entity_dim, state_dim), dtype=np.float32)
        self.adaptation_increment: float = 0.01
        self.adaptation_tau: float = 50.0

    def inject_current(self, external_input: np.ndarray) -> None:
        ext = np.asarray(external_input, dtype=np.float32)
        if ext.ndim == 1:
            ext_2d = np.zeros((self.entity_dim, self.state_dim), dtype=np.float32)
            for i in range(min(self.entity_dim, len(ext))):
                ext_2d[i, :] = ext[i]
            ext = ext_2d
        self.synaptic_input = ext[:self.entity_dim, :self.state_dim]

    def inject_lateral(self, lateral_signal: np.ndarray, scale: float = 0.3) -> None:
        lat = np.asarray(lateral_signal, dtype=np.float32)[:self.entity_dim]
        for i in range(self.entity_dim):
            self.synaptic_input[i, :] += lat[i] * scale

    def step(self, dt: float = 1.0) -> np.ndarray:
        self.refractory = np.maximum(0, self.refractory - int(dt))
        active = self.refractory == 0
        # LIF 精确解的增量形式: V_new = V*decay + I*(1-decay) - A
        # 等价于增量: ΔV = (I - V)*(1-decay) - A
        # 注意: 旧代码 V += V*decay + ... 是错误的 (多了一个 V 项, 导致指数增长)
        decay = np.exp(-dt / self.tau_m)
        dv = ((self.synaptic_input - self.V) * (1 - decay) -
              self.adaptation_current) * active[:, np.newaxis]
        self.V += dv.astype(np.float32)
        self.adaptation_current *= np.exp(-dt / self.adaptation_tau)
        spikes = (self.V > self.threshold) & active[:, np.newaxis]
        num_spikes = int(np.sum(spikes))
        if num_spikes > 0:
            spike_entities = np.any(spikes, axis=1)
            self.V[spikes] = 0.0
            self.refractory[spike_entities] = int(self.tau_ref)
            self.spike_counts[spike_entities] += 1
            self.last_spike_time[spike_entities] = time.time()
            self.adaptation_current[spike_entities] += self.adaptation_increment
            self.total_spikes += num_spikes
            spike_vec = np.zeros(self.entity_dim, dtype=np.float32)
            spike_vec[spike_entities] = 1.0
            self.spike_raster.append(spike_vec)
        self.synaptic_input *= 0.95
        return spikes.astype(np.float32)

    def get_spike_vector(self) -> np.ndarray:
        spike_vector = np.zeros(self.entity_dim, dtype=np.float32)
        if self.spike_raster:
            spike_vector = self.spike_raster[-1].copy()
        return spike_vector

    def get_firing_rates(self, window: int = 100) -> np.ndarray:
        if len(self.spike_raster) == 0:
            return np.zeros(self.entity_dim, dtype=np.float32)
        recent = list(self.spike_raster)[-min(window, len(self.spike_raster)):]
        rate = np.zeros(self.entity_dim, dtype=np.float32)
        for s in recent:
            rate += np.asarray(s, dtype=np.float32)
        return rate / len(recent)

    def get_state_snapshot(self) -> Dict[str, Any]:
        return {
            "V_mean": float(np.mean(np.abs(self.V))),
            "V_max": float(np.max(self.V)),
            "spiking_entities": int(np.sum(self.spike_counts > 0)),
            "total_spikes": self.total_spikes,
            "most_active": int(np.argmax(self.spike_counts)),
            "firing_rate_mean": float(np.mean(self.get_firing_rates(100))),
        }

    def reset(self) -> None:
        self.V = np.random.uniform(0, 0.1, (self.entity_dim, self.state_dim)).astype(np.float32)
        self.refractory = np.zeros(self.entity_dim, dtype=np.int32)
        self.spike_counts = np.zeros(self.entity_dim, dtype=np.int32)
        self.total_spikes = 0
        self.spike_raster.clear()
        self.synaptic_input = np.zeros((self.entity_dim, self.state_dim), dtype=np.float32)
        self.adaptation_current = np.zeros((self.entity_dim, self.state_dim), dtype=np.float32)


class LiquidCognitiveBridge(nn.Module, BaseModule):

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        return [
            {
                'name': 'input_projection',
                'type': 'Linear',
                'args': {'in_features': '${entity_dim}', 'out_features': 128}
            },
            {
                'name': 'liquid_hidden',
                'type': 'Linear',
                'args': {'in_features': 128, 'out_features': 128}
            },
            {
                'name': 'readout_head',
                'type': 'Linear',
                'args': {'in_features': 128, 'out_features': '${state_dim}'}
            },
        ]

    def __init__(self, entity_dim: int = DEFAULT_ENTITY_DIM,
                 state_dim: int = DEFAULT_STATE_DIM,
                 relation_dim: int = DEFAULT_RELATION_DIM,
                 layer_config: Optional[List[Dict[str, Any]]] = None):
        nn.Module.__init__(self)
        BaseModule.__init__(self)
        self.entity_dim = entity_dim
        self.state_dim = state_dim
        self.relation_dim = relation_dim
        self.lateral = LateralConnectionMatrix(entity_dim, relation_dim)
        self.membrane = MembranePotentialDynamics(entity_dim, state_dim)
        self._bound_matrix: Any = None
        self._bound_concept_storage: Any = None
        self._bound_hardening: Any = None
        self.matrix_signal: Optional[np.ndarray] = None
        self.stdp_interval: int = 5
        self.homeostasis_interval: int = 50
        self._tick_count: int = 0
        self._concept_index: Dict[int, str] = {}
        self._history: deque = deque(maxlen=200)

        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入")
        context = {
            'entity_dim': self.entity_dim,
            'state_dim': self.state_dim,
        }
        ModuleBuilder.build_layers(self, layer_config, context=context)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.input_projection(x))
        h = torch.tanh(self.liquid_hidden(h))
        out = self.readout_head(h)
        return out

    def bind_cognitive_matrix(self, matrix: Any) -> None:
        self._bound_matrix = matrix

    def bind_concept_storage(self, storage: Any) -> None:
        self._bound_concept_storage = storage

    def bind_concept_hardening(self, hardening: Any) -> None:
        self._bound_hardening = hardening

    def register_concept_entity(self, entity_idx: int, concept_name: str) -> None:
        self._concept_index[entity_idx] = concept_name

    def extract_matrix_signal(self) -> np.ndarray:
        if self._bound_matrix is None:
            return np.zeros(self.entity_dim, dtype=np.float32)
        try:
            if hasattr(self._bound_matrix, 'matrix'):
                mat = self._bound_matrix.matrix
                current = min(self._bound_matrix.time_idx - 1,
                              max(0, self._bound_matrix.time_steps - 1))
                slice_4d = mat[current, :, :, :]
                signal = np.mean(np.abs(slice_4d), axis=(1, 2)).astype(np.float32)
                signal = signal[:self.entity_dim]
                if len(signal) < self.entity_dim:
                    padded = np.zeros(self.entity_dim, dtype=np.float32)
                    padded[:len(signal)] = signal
                    signal = padded
                self.matrix_signal = signal
                return signal
        except Exception as e:
            logger.debug("extract_matrix_signal 执行失败: %s", e)
            import traceback; import logging
            get_logger("liquid_cognitive_bridge").debug('skip: %s', traceback.format_exc()[-120:])
        return np.zeros(self.entity_dim, dtype=np.float32)

    def push_matrix_update(self, entity_activations: np.ndarray) -> bool:
        if self._bound_matrix is None:
            return False
        try:
            if hasattr(self._bound_matrix, 'matrix'):
                current = min(getattr(self._bound_matrix, 'time_idx', 0),
                              self._bound_matrix.time_steps - 1)
                activation = np.asarray(entity_activations, dtype=np.float32)[:self.entity_dim]
                for i in range(self.entity_dim):
                    self._bound_matrix.matrix[current, i, :, :self.state_dim] += \
                        activation[i] * 0.1
                return True
        except Exception as e:
            logger.debug("push_matrix_update 执行失败: %s", e)
            import traceback; import logging
            get_logger("liquid_cognitive_bridge").debug('skip: %s', traceback.format_exc()[-120:])
        return False

    def push_concept_storage_update(self) -> int:
        if self._bound_concept_storage is None:
            return 0
        rates = self.membrane.get_firing_rates(50)
        updated = 0
        for idx in range(self.entity_dim):
            if rates[idx] > 0.05 and idx in self._concept_index:
                name = self._concept_index[idx]
                _emb = self.lateral.W_lateral[idx, :]
                if hasattr(_emb, 'detach'):
                    embedding = _emb.detach().cpu().numpy()
                else:
                    embedding = np.asarray(_emb).copy()
                try:
                    import torch
                    if hasattr(self._bound_concept_storage, 'update_concept'):
                        self._bound_concept_storage.update_concept(
                            name, torch.tensor(embedding))
                        updated += 1
                except Exception as e:
                    logger.debug("push_concept_storage_update 执行失败: %s", e)
                    import traceback; import logging
                    get_logger("liquid_cognitive_bridge").debug('skip: %s', traceback.format_exc()[-120:])
        return updated

    def tick(self, external_input: Optional[np.ndarray] = None) -> Dict[str, Any]:
        self._tick_count += 1
        if external_input is not None:
            signal = np.asarray(external_input, dtype=np.float32)
        else:
            signal = self.extract_matrix_signal()
        self.membrane.inject_current(signal)
        lateral_signal = self.lateral.propagate(signal)
        self.membrane.inject_lateral(lateral_signal)
        self.membrane.step()
        spike_vector = self.membrane.get_spike_vector()
        if self._tick_count % self.stdp_interval == 0:
            prev_spikes = np.zeros(self.entity_dim, dtype=np.float32)
            if len(self.membrane.spike_raster) >= 2:
                prev_spikes = self.membrane.spike_raster[-2]
            self.lateral.stdp_update(prev_spikes, spike_vector)
            self.lateral.activation_history.append(np.abs(signal))
        if self._tick_count % self.homeostasis_interval == 0:
            self.lateral.apply_homeostasis()
        entity_activations = np.maximum(0, lateral_signal) * self.membrane.get_firing_rates(200)
        self.push_matrix_update(entity_activations)
        storage_updated = self.push_concept_storage_update()
        result: Dict[str, Any] = {
            "tick": self._tick_count,
            "spike_count": int(np.sum(self.membrane.get_spike_vector())),
            "total_spikes": self.membrane.total_spikes,
            "active_entities": int(np.sum(self.membrane.get_spike_vector() > 0)),
            "storage_updated": storage_updated,
            "lateral_mean": float(self.lateral.W_lateral.detach().abs().mean().item()),
        }
        self._history.append(result)
        return result

    def get_liquid_state(self) -> Dict[str, Any]:
        return {
            "membrane": self.membrane.get_state_snapshot(),
            "lateral": self.lateral.get_adjacency_stats(),
            "top_connections": self.lateral.get_top_connections(10),
            "registered_concepts": len(self._concept_index),
            "tick_count": self._tick_count,
        }

    def reset(self) -> None:
        self.membrane.reset()
        self.lateral = LateralConnectionMatrix(self.entity_dim, self.relation_dim)
        self._tick_count = 0
        self._history.clear()
