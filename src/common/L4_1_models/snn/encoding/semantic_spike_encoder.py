# -*- coding: utf-8 -*-
"""
语义脉冲编码器 — 将语言语义编码为 SNN 脉冲序列

填补断点：脉冲编码器只有视觉/听觉/触觉通道，缺少语言语义通道。
教师模型输出的语义嵌入现在可以通过 LIF 神经元编码为脉冲序列，
注入 BrainFluidOrchestrator 的脑液微循环，经液态计算后更新认知矩阵。

编码流程:
  教师语义向量(768d → 64d降维)
      │
      ▼
  频率映射: f_i = sigmoid(W·sem) · max_freq
      │
      ▼
  速率编码: Poisson 脉冲发生 (rate=f, time_steps=16)
      │
      ▼
  LIF脉冲序列 (64 neurons × 16 timesteps)
      │
      ▼
  BrainFluidOrchestrator.tick() → 认知矩阵更新

与现有编码器的关系:
  - VisualSpikeTrain: 视觉→脉冲 (retina_v1)
  - AuditorySpikeTrain: 听觉→脉冲 (cochlea_a1)
  - TouchSpikeTrain: 触觉→脉冲 (skin_s1)
  - SemanticSpikeEncoder: 语言语义→脉冲 (wernicke_area) ← NEW
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Any, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from common.L3_0_base import BaseModule
from common.L4_1_models.snn.lif_neuron import LIFNeuronArray

logger = logging.getLogger("SemanticSpikeEncoder")


class SemanticSpikeEncoder(nn.Module, BaseModule):
    """
    语义脉冲编码器：语言语义 → LIF脉冲序列

    设计原则:
      1. 与感官编码器同构 —— 使用相同的 LIFNeuronArray + 速率编码模式
      2. 语义降维 —— 768d → 64d (与认知矩阵实体维度对齐)
      3. 频率映射可学习 —— Linear投影 + sigmoid非线性
      4. Poisson 编码 —— 概率性脉冲发生，非确定性

    参数:
      semantic_dim: 教师语义向量维度 (默认768, 对应主流embedding)
      neuron_count: LIF神经元数量 (默认64, 对齐认知矩阵entity_dim)
      time_steps: 时间步数 (默认16, 对齐BrainFluidOrchestrator)
      max_frequency: 最大发放频率 (默认0.8, 避免全时发放)
    """

    _tiandao_meta = {
        "name": "semantic_spike_encoder",
        "brain_region": "wernicke_area",
        "brain_function": "Wernicke区 — 语言语义脉冲编码",
        "capabilities": ["spike_encoding", "language", "semantic"],
        "call_site": "encode_pre",
        "call_method": "encode",
        "call_interval": 1,
        "priority": 19,
        "pyramid_direction": "up",
        "target_system": "language_system",
        "trainable": True,
        "train_method": "forward",
        "train_interval": 5,
        "auto_wire": ["inject_to:brain_fluid_orchestrator"],
    }

    def __init__(self,
                 semantic_dim: int = 768,
                 neuron_count: int = 64,
                 time_steps: int = 16,
                 max_frequency: float = 0.8,
                 tau: float = 20.0,
                 threshold: float = 0.5,
                 dt: float = 1.0,
                 refractory_period: float = 2.0):
        nn.Module.__init__(self)
        BaseModule.__init__(self, name='SemanticSpikeEncoder')

        self.semantic_dim = semantic_dim
        self.neuron_count = neuron_count
        self.time_steps = time_steps
        self.max_frequency = max_frequency

        # 语义降维投影层: 768 → 64
        self._semantic_proj = nn.Linear(semantic_dim, neuron_count)

        # LIF神经元阵列
        self._lif = LIFNeuronArray(
            num_neurons=neuron_count,
            tau=tau,
            threshold=threshold,
            reset=0.0,
            dt=dt,
            refractory_period=refractory_period,
        )

        # 统计
        self._encode_count: int = 0
        self._total_spikes: int = 0
        self._last_firing_rates: Optional[np.ndarray] = None

    # ── 前向传播（PyTorch训练路径） ──

    def forward(self, semantic_vector: torch.Tensor) -> torch.Tensor:
        """
        PyTorch训练路径: 语义 → 频率 → 脉冲概率（可微）

        Args:
            semantic_vector: (batch_size, semantic_dim) 或 (semantic_dim,)

        Returns:
            spike_probs: (neuron_count, time_steps) 脉冲概率张量（可微）
        """
        if semantic_vector.dim() == 1:
            semantic_vector = semantic_vector.unsqueeze(0)

        # 降维投影
        projected = self._semantic_proj(semantic_vector.float())
        # (batch, neuron_count)

        # 频率映射: sigmoid → [0, max_frequency]
        frequencies = torch.sigmoid(projected) * self.max_frequency
        # (batch, neuron_count)

        # 扩展到时间步: (batch, neuron_count, time_steps)
        freq_expanded = frequencies.unsqueeze(-1).expand(-1, -1, self.time_steps)

        # Poisson 概率: 每个时间步根据频率决定是否发放
        rand = torch.rand_like(freq_expanded)
        spike_probs = (rand < freq_expanded).float()

        return spike_probs.squeeze(0)  # (neuron_count, time_steps)

    # ── 编码接口（numpy路径，供BrainFluidOrchestrator使用） ──

    def encode(self, semantic_vector: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        将语义向量编码为 LIF 脉冲序列（numpy接口）

        Args:
            semantic_vector: (semantic_dim,) numpy数组

        Returns:
            spikes: (neuron_count, time_steps) 脉冲矩阵
            firing_rates: (neuron_count,) 发放率
        """
        # 确保维度和类型
        sem = np.asarray(semantic_vector, dtype=np.float32).ravel()

        if len(sem) < self.semantic_dim:
            sem = np.pad(sem, (0, self.semantic_dim - len(sem)))
        elif len(sem) > self.semantic_dim:
            sem = sem[:self.semantic_dim]

        # 转换为tensor进行投影
        sem_tensor = torch.tensor(sem, dtype=torch.float32)
        with torch.no_grad():
            projected = self._semantic_proj(sem_tensor)
            frequencies = torch.sigmoid(projected) * self.max_frequency
            freq_np = frequencies.numpy()

        # 输入电流: I_i = gain * f_i + baseline
        gain = 2.0
        baseline = 0.1
        input_current = gain * freq_np + baseline
        input_current = np.clip(input_current, 0.0, 5.0)

        # 扩展为时间序列
        spike_input = np.tile(input_current[:, np.newaxis], (1, self.time_steps))
        spike_tensor = torch.tensor(spike_input, dtype=torch.float32).unsqueeze(0)

        # LIF模拟
        with torch.no_grad():
            spikes, membrane = self._lif.forward(spike_tensor)

        spikes_np = spikes.squeeze(0).numpy()
        firing_rates = spikes_np.sum(axis=1) / self.time_steps

        # 统计
        self._encode_count += 1
        self._total_spikes += int(spikes_np.sum())
        self._last_firing_rates = firing_rates

        logger.debug(
            "语义编码 #%d: 总脉冲=%d, 平均发放率=%.3f",
            self._encode_count, int(spikes_np.sum()), float(firing_rates.mean())
        )

        return spikes_np, firing_rates

    def encode_from_semantic_dict(self, sem_dict: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """
        从语义字典编码（适配教师输出格式）

        Args:
            sem_dict: {
                "embedding": np.ndarray (768d)  — 语义嵌入
                "concepts": List[str]            — 涉及的概念
                "confidence": float              — 置信度
            }

        Returns:
            spikes, firing_rates
        """
        embedding = sem_dict.get("embedding", None)
        if embedding is None:
            # 尝试从概念构建简易嵌入
            embedding = self._build_embedding_from_concepts(
                sem_dict.get("concepts", [])
            )

        confidence = sem_dict.get("confidence", 1.0)
        spikes, rates = self.encode(embedding)

        # 置信度调制: 低置信度降低发放率
        if confidence < 0.5:
            mask = np.random.rand(*spikes.shape) > (1.0 - confidence) * 0.5
            spikes = spikes * mask.astype(spikes.dtype)

        return spikes, rates

    def _build_embedding_from_concepts(self, concepts: List[str]) -> np.ndarray:
        """从概念列表构建简易伪嵌入"""
        embedding = np.zeros(self.semantic_dim, dtype=np.float32)
        for i, concept in enumerate(concepts):
            h = hash(concept) % 10000
            np.random.seed(h)
            embedding += np.random.randn(self.semantic_dim).astype(np.float32) * 0.1
        norm = np.linalg.norm(embedding) + 1e-8
        return embedding / norm

    # ── 统计接口 ──

    def reset(self):
        """重置 LIF 状态和统计"""
        self._lif.reset_state()
        self._encode_count = 0
        self._total_spikes = 0
        self._last_firing_rates = None

    def get_stats(self) -> Dict[str, Any]:
        """获取编码统计"""
        return {
            "encode_count": self._encode_count,
            "total_spikes": self._total_spikes,
            "avg_spikes_per_encode": (
                self._total_spikes / max(1, self._encode_count)
            ),
            "last_firing_rate_mean": (
                float(self._last_firing_rates.mean())
                if self._last_firing_rates is not None else 0.0
            ),
            "last_firing_rate_max": (
                float(self._last_firing_rates.max())
                if self._last_firing_rates is not None else 0.0
            ),
        }


# ── 工厂函数 ──

def create_semantic_spike_encoder(semantic_dim: int = 768,
                                  neuron_count: int = 64,
                                  time_steps: int = 16) -> SemanticSpikeEncoder:
    """创建语义脉冲编码器实例"""
    return SemanticSpikeEncoder(
        semantic_dim=semantic_dim,
        neuron_count=neuron_count,
        time_steps=time_steps,
    )
