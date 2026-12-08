#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MOSS-TTS 配置类
管理模型参数和配置
"""

from transformers import PretrainedConfig
from typing import Optional


class MossTTSConfig(PretrainedConfig):
    """
    Configuration class for MossTTS models.
    """
    model_type = "moss_tts"

    def __init__(
        self,
        # Language model config
        language_config=None,

        # Audio tokenizer config
        audio_vocab_size: int = 1024,
        n_vq: int = 4,
        sampling_rate: int = 24000,

        # Token IDs
        pad_token_id: int = 0,
        audio_start_token_id: int = 151645,
        audio_end_token_id: int = 151646,
        audio_user_slot_token_id: int = 151647,
        audio_assistant_gen_slot_token_id: int = 151648,
        audio_assistant_delay_slot_token_id: int = 151649,
        audio_pad_code: int = 1024,
        im_start_token_id: int = 151643,
        im_end_token_id: int = 151644,

        # Model config
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        torch_dtype: Optional[str] = None,

        **kwargs,
    ):
        super().__init__(
            pad_token_id=pad_token_id,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            torch_dtype=torch_dtype,
            **kwargs,
        )

        self.language_config = language_config
        self.audio_vocab_size = audio_vocab_size
        self.n_vq = n_vq
        self.sampling_rate = sampling_rate

        # Token IDs
        self.audio_start_token_id = audio_start_token_id
        self.audio_end_token_id = audio_end_token_id
        self.audio_user_slot_token_id = audio_user_slot_token_id
        self.audio_assistant_gen_slot_token_id = audio_assistant_gen_slot_token_id
        self.audio_assistant_delay_slot_token_id = audio_assistant_delay_slot_token_id
        self.audio_pad_code = audio_pad_code
        self.im_start_token_id = im_start_token_id
        self.im_end_token_id = im_end_token_id
