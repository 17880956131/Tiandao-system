#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MOSS-TTS 风格的架构实现
基于 MOSS-TTS 的多头并行 RVQ 预测和延迟模式调度
类型定义已拆分到 moss_tts_types.py
"""

from typing import List, Optional, Union, Tuple
import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss

from transformers.modeling_utils import PreTrainedModel
from transformers.utils import add_start_docstrings, add_start_docstrings_to_model_forward
from transformers.utils.logging import get_logger
from transformers.models.qwen3 import Qwen3Model
from transformers.cache_utils import Cache

from .types import MossTTSOutputWithPast

logger = get_logger(__name__)


class MossTTSPreTrainedModel(PreTrainedModel):
    config_class = None
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3DecoderLayer"]
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn = True
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_flex_attn = True

    def _init_weights(self, module):
        super()._init_weights(module)
        std = 0.02
        if hasattr(self.config, "initializer_range"):
            std = self.config.initializer_range
        elif hasattr(self.config, "language_config") and hasattr(self.config.language_config, "initializer_range"):
            std = self.config.language_config.initializer_range
        if isinstance(module, nn.Embedding):
            if getattr(module, "num_embeddings", None) == self.config.audio_vocab_size + 1:
                nn.init.normal_(module.weight, mean=0.0, std=std)


MOSSTTS_START_DOCSTRING = r"""
  This model inherits from PreTrainedModel. Check the superclass documentation for the generic methods.
"""


@add_start_docstrings("The MossTTS Model architecture tailored for Text-to-Speech generation.", MOSSTTS_START_DOCSTRING)
class MossTTSModel(MossTTSPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        config.language_config.torch_dtype = config.torch_dtype
        self.language_model = Qwen3Model(config.language_config)
        self.emb_ext = nn.ModuleList([
            nn.Embedding(self.config.audio_vocab_size + 1, config.language_config.hidden_size)
            for _ in range(self.config.n_vq)
        ])
        self.lm_heads = nn.ModuleList([
            nn.Linear(config.language_config.hidden_size, config.language_config.vocab_size, bias=False)
        ] + [
            nn.Linear(config.language_config.hidden_size, self.config.audio_vocab_size + 1, bias=False)
            for _ in range(self.config.n_vq)
        ])
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def _compute_input_embeddings(self, input_ids: torch.LongTensor) -> torch.Tensor:
        inputs_embeds = self.get_input_embeddings()(input_ids[..., 0])
        for i, embed_layer in enumerate(self.emb_ext):
            inputs_embeds = inputs_embeds + embed_layer(input_ids[..., i + 1])
        return inputs_embeds

    def set_input_embeddings(self, value):
        self.language_model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_heads

    @add_start_docstrings_to_model_forward(MOSSTTS_START_DOCSTRING)
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, MossTTSOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        if inputs_embeds is None:
            inputs_embeds = self._compute_input_embeddings(input_ids)

        outputs = self.language_model(
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )
        hidden_states = outputs[0] if return_dict else outputs[0]

        logits = [head(hidden_states) for head in self.lm_heads]
        loss = None
        if labels is not None:
            loss = self._compute_loss(logits, labels)

        return MossTTSOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values if return_dict else outputs[1],
            hidden_states=outputs.hidden_states if return_dict else outputs[2],
            attentions=outputs.attentions if return_dict else outputs[3],
        )

    def _compute_loss(self, logits: List[torch.Tensor], labels: torch.LongTensor) -> torch.Tensor:
        loss_fct = CrossEntropyLoss(reduction='none')
        total_loss = torch.zeros(logits[0].shape[0], device=logits[0].device)
        channel_losses = torch.zeros(len(logits), device=logits[0].device)
        # [P1038 §44] 标签沿序列维 dim=1 因果移位，与 logits 的序列维移位对齐；
        # 旧写法 labels[..., 1:] 在 3D [B,T,C] 下误切末维（通道维），序列维 T 未动，
        # flat_labels 元素数 B*T 与 flat_logits B*(T-1) 不匹配 → CE batch_size 报错。
        if labels.dim() == 3:
            # [B, T, C]：移位后 [B, T-1, C]，head i 取第 i 通道 → [B, T-1]
            shift_labels = labels[:, 1:, :].contiguous()
            label_rank = 3
        elif labels.dim() == 2:
            # [B, T]：移位后 [B, T-1]，各 head 共用同一序列标签。
            # 调用方约束：2D 广播时 target id 必须落在各 head 类数内（head0=vocab_size，
            # head1..n_vq=audio_vocab_size+1），否则 CE 会 out-of-bounds。
            shift_labels = labels[:, 1:].contiguous()
            label_rank = 2
        else:
            raise ValueError(
                f"moss_tts labels 仅支持 2D [B,T] 或 3D [B,T,C]，实际 dim={labels.dim()}"
            )
        for i, logit in enumerate(logits):
            flat_logits = logit[..., :-1, :].contiguous().view(-1, logit.size(-1))
            if label_rank == 3:
                flat_labels = shift_labels[:, :, i].contiguous().view(-1)
            else:
                flat_labels = shift_labels.contiguous().view(-1)
            loss = loss_fct(flat_logits, flat_labels)
            total_loss += loss.view(logit.shape[0], -1).mean(dim=-1)
            channel_losses[i] = loss.mean()
        return total_loss.mean()

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        model_inputs = {"input_ids": input_ids}
        if past_key_values is not None:
            model_inputs["past_key_values"] = past_key_values
            model_inputs["input_ids"] = input_ids[:, -1:]
        if inputs_embeds is not None:
            model_inputs["inputs_embeds"] = inputs_embeds
        model_inputs["attention_mask"] = attention_mask
        return model_inputs
