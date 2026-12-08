#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
认知意识矩阵的频率波动机制
"""

import torch
import torch.nn as nn
import logging


class FrequencyFluctuationDecoder(nn.Module):
    """
    认知意识矩阵的频率波动解码器
    用于将Transformer处理结果与频率波动逻辑有机整合
    """

    def __init__(self, hidden_size=512, num_frequency_bands=8):
        """
        初始化频率波动解码器

        Args:
          hidden_size: 隐藏层维度
          num_frequency_bands: 频率带数量
        """
        super(FrequencyFluctuationDecoder, self).__init__()

        self.logger = logging.getLogger('FrequencyFluctuationDecoder')
        self.logger.setLevel(logging.INFO)

        self.hidden_size = hidden_size
        self.num_frequency_bands = num_frequency_bands

        # 频率带生成器
        self.frequency_generator = nn.Linear(hidden_size, num_frequency_bands)

        # 频率-语义映射
        self.frequency_semantic_mapper = nn.Linear(
            num_frequency_bands, hidden_size)

        # 频率波动处理器
        self.fluctuation_processor = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size)
        )

        # 输出层
        self.output_layer = nn.Linear(hidden_size, hidden_size)

    def forward(self, transformer_output, sequence_length=None):
        """
        前向传播

        Args:
          transformer_output: Transformer输出 [batch_size, seq_len, hidden_size]
          sequence_length: 序列长度

        Returns:
          output: 解码后的输出 [batch_size, seq_len, hidden_size]
          frequency_bands: 频率带 [batch_size, seq_len, num_frequency_bands]
        """
        batch_size, seq_len, _ = transformer_output.size()

        # 生成频率带
        frequency_bands = self.frequency_generator(transformer_output)
        frequency_bands = torch.sigmoid(frequency_bands)

        # 频率-语义映射
        frequency_semantics = self.frequency_semantic_mapper(frequency_bands)

        # 整合Transformer输出和频率语义
        combined = torch.cat([transformer_output, frequency_semantics], dim=2)

        # 频率波动处理
        fluctuation_output = self.fluctuation_processor(combined)

        # 最终输出
        output = self.output_layer(fluctuation_output)

        return output, frequency_bands

    def compute(self, transformer_output, sequence_length=None):
        return self.forward(transformer_output, sequence_length)

    def decode_frequency_patterns(self, frequency_bands):
        """
        解码频率模式

        Args:
          frequency_bands: 频率带 [batch_size, seq_len, num_frequency_bands]

        Returns:
          pattern_scores: 模式得分 [batch_size, seq_len]
        """
        # 计算频率带的能量分布
        energy = torch.sum(frequency_bands ** 2, dim=2)

        # 计算频率模式的稳定性
        if frequency_bands.size(1) > 1:
            frequency_diff = torch.abs(
                frequency_bands[:, 1:, :] - frequency_bands[:, :-1, :]),
            stability = 1.0 - torch.mean(frequency_diff, dim=(1, 2))
        else:
            stability = torch.ones(frequency_bands.size(
                0), device=frequency_bands.device)

        return energy, stability

    def generate_frequency_guided_output(self, transformer_output, max_length=512):
        """
        生成频率引导的输出

        Args:
          transformer_output: Transformer输出 [batch_size, seq_len, hidden_size]
          max_length: 最大长度

        Returns:
          guided_output: 引导输出 [batch_size, max_length, hidden_size]
        """
        batch_size, seq_len, hidden_size = transformer_output.size()

        # 初始化输出序列
        guided_output = torch.zeros(
            batch_size, max_length, hidden_size, device=transformer_output.device)

        # 前seq_len个位置使用原始输出
        guided_output[:, :seq_len, :] = transformer_output

        # 对于剩余位置,使用频率引导生成
        if max_length > seq_len:
            # 计算频率带
            _, frequency_bands = self(transformer_output)

            # 计算频率模式
            energy, stability = self.decode_frequency_patterns(frequency_bands)

            # 基于频率模式生成后续输出
            for i in range(seq_len, max_length):
                # 使用前一个位置的信息和频率模式
                prev_output = guided_output[:, i-1, :]

                # 计算频率引导
                frequency_guide = self.frequency_semantic_mapper(
                    frequency_bands[:, -1, :])

                # 生成当前位置的输出
                current_output = self.fluctuation_processor(torch.cat(
                    [prev_output.unsqueeze(1), frequency_guide.unsqueeze(1)], dim=2)).squeeze(1)
                guided_output[:, i, :] = current_output

        return guided_output
