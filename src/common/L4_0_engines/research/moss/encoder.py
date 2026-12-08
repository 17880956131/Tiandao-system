# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
r"""MOSS-TTS DelayPattern — 多通道时序对角偏移编码

MOSS-TTS 核心:
  - 33个通道: 1个文本头 + 32个音频codebook
  - Codebook i 在时间轴上偏移 i 个位置
  - 编码: (T, N) → (T+N-1, N), 对角线放置
  - 解码: (T+N-1, N) → (T, N), 恢复原始对齐

Tiandao 适配:
  - 画图笔触序列 × N层 = 多通道时序对齐
  - 认知输出的多维度(文本+动作+验证)时序同步
  - SNN脉冲多通道延迟编码

下沉到 L4_0_engines/research/moss/ 以消除 L4→L5 反向依赖。
原位置: L5_0_core/moss/encoder.py
"""

import logging
import numpy as np
from typing import Any, Dict, List, Optional

_l = logging.getLogger(__name__)


class MultiStreamDelayEncoder(BaseModule):

    def __init__(self, num_channels: int = 8,
                 pad_token_id: int = 0):
        self._n_channels = num_channels
        self._pad = pad_token_id
        self._delay_state: Dict[int, int] = {}

    def apply_delay(self, codes: np.ndarray) -> np.ndarray:
        if codes.ndim < 2:
            codes = codes.reshape(-1, 1)

        seq_len = codes.shape[0]
        num_ch = min(self._n_channels, codes.shape[1])
        delayed_len = seq_len + num_ch - 1

        delayed = np.full((delayed_len, num_ch), self._pad, dtype=codes.dtype)

        for ch in range(num_ch):
            start = ch
            end = start + seq_len
            delayed[start:end, ch] = codes[:, ch]

        return delayed

    def remove_delay(self, delayed: np.ndarray,
                     original_seq_len: int = None) -> np.ndarray:
        num_ch = min(self._n_channels, delayed.shape[1])
        delayed_len = delayed.shape[0]

        if original_seq_len is None:
            original_seq_len = delayed_len - num_ch + 1

        codes = np.zeros((original_seq_len, num_ch), dtype=delayed.dtype)
        for ch in range(num_ch):
            start = ch
            end = start + original_seq_len
            if end <= delayed_len:
                codes[:, ch] = delayed[start:end, ch]

        return codes

    def get_sampling_mask(self, audio_length: int,
                          delayed_length: int = None) -> np.ndarray:
        if delayed_length is not None:
            mask = np.zeros(self._n_channels, dtype=bool)
            for ch in range(self._n_channels):
                mask[ch] = (ch >= delayed_length)
            return mask

        pre_audio = np.arange(self._n_channels) < audio_length
        return pre_audio

    def state_step(self, audio_length: int,
                   delayed_length: Optional[int] = None) -> Dict[int, bool]:
        sampling_mask = self.get_sampling_mask(audio_length, delayed_length)
        return {ch: bool(sampling_mask[ch]) for ch in range(self._n_channels)}

    def reset(self):
        self._delay_state.clear()

    @property
    def max_delayed_length(self) -> int:
        return self._n_channels - 1

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "num_channels": self._n_channels,
            "max_delay": self.max_delayed_length,
            "state": dict(self._delay_state),
        }


__all__ = ["MultiStreamDelayEncoder"]
