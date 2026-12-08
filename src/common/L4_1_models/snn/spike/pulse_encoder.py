# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import logging
import numpy as np
from typing import Optional, List, Dict, Any

from common.L3_0_base import BaseModule
from common.L3_0_base.models_neural.module_builder import ModuleBuilder

logger = logging.getLogger("PulseEncoder")


class PulseEncoder(nn.Module, BaseModule):

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        return [
            {
                'name': 'input_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${input_dim}',
                    'out_features': '${hidden_dim}',
                }
            },
            {
                'name': 'activation',
                'type': 'ReLU',
                'args': {}
            },
            {
                'name': 'output_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${hidden_dim}',
                    'out_features': '${output_dim}',
                }
            },
        ]

    def __init__(self, time_steps=10, max_frequency=1.0,
                 layer_config: Optional[List[Dict[str, Any]]] = None):
        nn.Module.__init__(self)
        BaseModule.__init__(self, name='PulseEncoder')

        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入")

        input_dim = 64
        hidden_dim = 128
        output_dim = 64
        context = {
            'input_dim': input_dim,
            'hidden_dim': hidden_dim,
            'output_dim': output_dim,
        }
        self._layer_config = layer_config
        self._built_layers = ModuleBuilder.build_layers(self, layer_config, context)

        self.time_steps = time_steps

        self.max_frequency = max_frequency

    def encode_rate(self, data):

        if isinstance(data, np.ndarray):

            data = torch.from_numpy(data)

        data = torch.clamp(data, 0.0, 1.0)

        frequencies = data * self.max_frequency

        spike_trains = torch.rand(
            data.shape + (self.time_steps,)) < frequencies.unsqueeze(-1)

        return spike_trains.float()

    def encode_temporal(self, data, threshold=0.5):

        if isinstance(data, np.ndarray):

            data = torch.from_numpy(data)

        spike_trains = torch.zeros(data.shape + (self.time_steps,))

        for t in range(self.time_steps):

            spike_trains[..., t] = (data > threshold).float()

        return spike_trains

    def encode_population(self, data, num_neurons=10):

        if isinstance(data, np.ndarray):

            data = torch.from_numpy(data)

        data = torch.clamp(data, 0.0, 1.0)

        thresholds = torch.linspace(0.0, 1.0, num_neurons + 1)[1:]

        thresholds = thresholds.view(1, -1)

        if data.dim() == 1:

            data = data.view(-1, 1)

        spike_trains = (data.unsqueeze(1) > thresholds).float()

        return spike_trains

    def encode_visual(self, visual_data):

        if isinstance(visual_data, np.ndarray):

            visual_data = torch.from_numpy(visual_data)

        if visual_data.dim() == 3:

            visual_data = visual_data.unsqueeze(0)

        visual_data = torch.clamp(visual_data, 0.0, 1.0)

        frequencies = visual_data * self.max_frequency

        spike_trains = torch.rand(
            visual_data.shape + (self.time_steps,)) < frequencies.unsqueeze(-1)

        return spike_trains.float()

    def encode_audio(self, audio_data):

        if isinstance(audio_data, np.ndarray):

            audio_data = torch.from_numpy(audio_data)

        audio_data = torch.clamp(audio_data, 0.0, 1.0)

        frequencies = audio_data * self.max_frequency

        spike_trains = torch.rand(
            audio_data.shape + (self.time_steps,)) < frequencies.unsqueeze(-1)

        return spike_trains.float()

    def encode_tactile(self, tactile_data):

        if isinstance(tactile_data, np.ndarray):

            tactile_data = torch.from_numpy(tactile_data)

        tactile_data = torch.clamp(tactile_data, 0.0, 1.0)

        frequencies = tactile_data * self.max_frequency

        spike_trains = torch.rand(
            tactile_data.shape + (self.time_steps,)) < frequencies.unsqueeze(-1)

        return spike_trains.float()

    def encode_multimodal(self, multimodal_data):

        encoded_spikes = {}

        for modality, data in multimodal_data.items():

            if data is None:

                continue

            if modality == 'visual':

                encoded_spikes[modality] = self.encode_visual(data)

            elif modality == 'audio':

                encoded_spikes[modality] = self.encode_audio(data)

            elif modality == 'tactile':

                encoded_spikes[modality] = self.encode_tactile(data)

            else:

                encoded_spikes[modality] = self.encode_rate(data)

        return encoded_spikes

    def encode_phase(self, data):
        """相位编码 — 基于正弦波的相位生成脉冲

        Args:
            data: 输入数据 [batch, features] 或 [features]

        Returns:
            脉冲序列 [batch, features, time_steps] 或 [features, time_steps]
        """
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data)

        # 归一化到 [0, 1]
        data = (data - data.min()) / (data.max() - data.min() + 1e-8)

        original_shape = data.shape
        if data.dim() == 1:
            data = data.unsqueeze(0)

        batch_size, input_dim = data.size()
        spike_sequence = torch.zeros(batch_size, input_dim, self.time_steps)

        for b in range(batch_size):
            for i in range(input_dim):
                phase = data[b, i] * 2 * np.pi
                for t in range(self.time_steps):
                    if np.sin(2 * np.pi * t / self.time_steps + phase) > 0.8:
                        spike_sequence[b, i, t] = 1.0

        # 恢复原始形状
        if len(original_shape) == 1:
            return spike_sequence.squeeze(0)
        return spike_sequence

    def encode(self, data, encoding_type='rate'):

        if encoding_type == 'rate':

            return self.encode_rate(data)

        elif encoding_type == 'temporal':

            return self.encode_temporal(data)

        elif encoding_type == 'population':

            return self.encode_population(data)

        elif encoding_type == 'phase':

            return self.encode_phase(data)

        elif encoding_type == 'visual':

            return self.encode_visual(data)

        elif encoding_type == 'audio':

            return self.encode_audio(data)

        elif encoding_type == 'tactile':

            return self.encode_tactile(data)

        else:

            raise ValueError(f"Unknown encoding type: {encoding_type}")

    def decode_spikes(self, spike_trains, decoding_type='sum'):

        if decoding_type == 'sum':

            return spike_trains.sum(dim=-1) / self.time_steps

        elif decoding_type == 'mean':

            return spike_trains.mean(dim=-1)

        elif decoding_type == 'max':

            return spike_trains.max(dim=-1)[0]

        elif decoding_type == 'rate':
            # 速率解码：沿时间维取均值
            return spike_trains.mean(dim=-1)

        elif decoding_type == 'temporal':
            # 时间解码：首个脉冲越早，信号越强
            time_steps = spike_trains.shape[-1]
            first_spike_time = spike_trains.float().argmax(dim=-1).float()
            has_spike = spike_trains.sum(dim=-1) > 0
            signals = torch.where(
                has_spike,
                1.0 - (first_spike_time / max(time_steps - 1, 1)),
                torch.zeros_like(first_spike_time),
            )
            return signals

        elif decoding_type == 'population':
            # 群体解码：沿时间维取均值
            return spike_trains.mean(dim=-1)

        else:

            raise ValueError(f"Unknown decoding type: {decoding_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播：使用动态构建的层进行简单的前向传播

        Args:
            x: 输入张量 [batch_size, input_dim]

        Returns:
            输出张量 [batch_size, output_dim]
        """
        for name, layer in self._built_layers.items():
            x = layer(x)
        return x
