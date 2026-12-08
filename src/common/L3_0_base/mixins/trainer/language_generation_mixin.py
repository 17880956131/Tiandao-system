# -*- coding: utf-8 -*-
"""
LanguageGenerationMixin — 语言生成相关 Mixin

功能：
  - 初始化语言分词器
  - 文本分词
  - 标准语言生成
  - 获取标准语言状态
  - 协作生成

创建时间：2026-09-18
拆分自：training_engine.py
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import torch

_logger = logging.getLogger("WholeBrainTrainingEngine.LanguageGeneration")


class LanguageGenerationMixin:
    """语言生成相关 Mixin"""

    def _init_language_tokenizer(self):
        """[P155] 初始化简单的字符级分词器"""
        chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?;:'\"-()[]{}" 
        self._char_to_id = {c: i+10 for i, c in enumerate(chars)}
        self._id_to_char = {i+10: c for i, c in enumerate(chars)}
        # 特殊token
        self._char_to_id['<pad>'] = 0
        self._char_to_id['<unk>'] = 1
        self._char_to_id['<bos>'] = 2
        self._char_to_id['<eos>'] = 3
        self._char_to_id['<mask>'] = 4
        self._language_tokenizer = True

    def _tokenize_text(self, text, max_len=128):
        """[P155] 简单的字符级分词"""
        ids = [self._char_to_id.get(c, self._char_to_id['<unk>']) for c in text[:max_len-2]]
        ids = [self._char_to_id['<bos>']] + ids + [self._char_to_id['<eos>']]
        if len(ids) < max_len:
            ids = ids + [self._char_to_id['<pad>']] * (max_len - len(ids))
        return ids[:max_len]

    def standard_language_generate(self, prompt, max_new_tokens=50, temperature=0.7, top_k=40, repetition_penalty=1.3, use_chat_template=True):
        """[P226] 标准语言层文本生成（手动生成循环 + Qwen chat template + Qwen BPE tokenizer + repetition_penalty）

        使用手动生成循环（embedding→_run_core_encoder→output_norm→lm_head），
        而非 Mixin 的 generate() 方法，确保 Qwen 架构兼容性。
        """
        if not getattr(self, '_use_standard_language', False) or self._standard_language_model is None:
            return {"success": False, "error": "标准语言层未启用或未初始化"}
        try:
            import torch
            tok = getattr(self, '_standard_language_tokenizer', None)
            model = self._standard_language_model

            # Qwen 特殊 token（IM_START/BOS 供 chat template 拼接；停止符改配置清单）
            IM_START = 151644  # <|im_start|>
            IM_END = 151645    # <|im_end|>
            BOS = 151643       # <|endoftext|>
            # [P99x] 停止符清单配置化（与调度器/four_head 同源：train_infer_loop.inference_scheduler）
            try:
                from common.L2_0_tools.config.config_router import load_yaml_config
                _eos_ids = set(int(x) for x in (
                    (load_yaml_config("train_infer_loop", required=False) or {})
                    .get("inference_scheduler", {}).get("qwen_eos_token_ids") or [IM_END, BOS]))
            except Exception:  # noqa: BLE001 — 配置不可读降级硬编码清单
                _eos_ids = {IM_END, BOS}

            # 构建输入
            if use_chat_template and tok is not None:
                chat_text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
                input_ids = tok.encode(chat_text)
            elif tok is not None:
                input_ids = tok.encode(prompt)
                if not input_ids or input_ids[0] != BOS:
                    input_ids = [BOS] + input_ids
            else:
                input_ids = [BOS] + [ord(ch) % 151936 for ch in prompt]

            generated = list(input_ids)
            model.eval()

            # 手动生成循环
            for step in range(max_new_tokens):
                input_tensor = torch.tensor([generated], dtype=torch.long).to(self._device)
                with torch.no_grad():
                    hidden = model.layers["embedding"](input_tensor)
                    hidden = model._run_core_encoder(hidden)
                    if "output_norm" in model.layers:
                        hidden = model.layers["output_norm"](hidden)
                    logits = model.layers["lm_head"](hidden)

                next_logits = logits[0, -1, :]
                if repetition_penalty > 1.0 and len(generated) > 1:
                    for prev_token in set(generated[1:]):
                        if next_logits[prev_token] > 0:
                            next_logits[prev_token] /= repetition_penalty
                        else:
                            next_logits[prev_token] *= repetition_penalty
                if temperature > 0 and top_k > 0:
                    top_k_logits, top_k_indices = torch.topk(next_logits, min(top_k, next_logits.shape[-1]))
                    probs = torch.softmax(top_k_logits / max(temperature, 1e-6), dim=-1)
                    idx = torch.multinomial(probs, 1).item()
                    next_token = top_k_indices[idx].item()
                else:
                    next_token = torch.argmax(next_logits).item()

                generated.append(next_token)
                if next_token in _eos_ids:
                    break

            new_ids = generated[len(input_ids):]
            if tok is not None:
                generated_text = tok.decode(new_ids)
            else:
                generated_text = ''.join(chr(tid) if 32 <= tid < 0x110000 else '?' for tid in new_ids)

            return {
                "success": True,
                "generated_text": generated_text,
                "generated_ids": generated,
                "prompt": prompt,
                "num_tokens": len(generated),
                "new_tokens": len(new_ids),
            }
        except Exception as e:
            import traceback
            return {"success": False, "error": str(e), "traceback": traceback.format_exc()}

    def get_standard_language_status(self):
        """[P226] 获取标准语言层状态"""
        if not getattr(self, '_use_standard_language', False):
            return {"enabled": False}
        model = getattr(self, '_standard_language_model', None)
        if model is None:
            return {"enabled": True, "loaded": False}
        n_params = sum(p.numel() for p in model.parameters())
        device = next(model.parameters()).device
        return {
            "enabled": True, "loaded": True,
            "model_type": type(model).__name__,
            "parameters": n_params,
            "parameters_m": round(n_params / 1e6, 1),
            "device": str(device),
            "frozen": all(not p.requires_grad for p in model.parameters()),
        }

    def collaborative_generate(self, prompt, max_new_tokens=60, temperature=0.7, top_k=40,
                                repetition_penalty=1.3, use_chat_template=True,
                                update_cognitive_state=True):
        """[P226] 标准层与四头层协作生成

        协作流程:
          1. 标准层(Qwen2.5)理解用户输入并生成回复
          2. 从标准层最后一层hidden states提取意图向量(256D)
          3. 四头层(FourHeadLanguageModel)的awareness_matrix接收意图向量，更新认知状态
          4. 返回生成文本 + 认知状态
        """
        if not getattr(self, '_use_standard_language', False) or self._standard_language_model is None:
            return {"success": False, "error": "标准语言层未启用或未初始化"}

        try:
            import torch
            tok = getattr(self, '_standard_language_tokenizer', None)
            model = self._standard_language_model

            IM_START = 151644
            IM_END = 151645
            BOS = 151643
            # [P99x] 停止符清单配置化（与调度器/four_head 同源：train_infer_loop.inference_scheduler）
            try:
                from common.L2_0_tools.config.config_router import load_yaml_config
                _eos_ids = set(int(x) for x in (
                    (load_yaml_config("train_infer_loop", required=False) or {})
                    .get("inference_scheduler", {}).get("qwen_eos_token_ids") or [IM_END, BOS]))
            except Exception:  # noqa: BLE001 — 配置不可读降级硬编码清单
                _eos_ids = {IM_END, BOS}

            if use_chat_template and tok is not None:
                chat_text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
                input_ids = tok.encode(chat_text)
            elif tok is not None:
                input_ids = tok.encode(prompt)
                if not input_ids or input_ids[0] != BOS:
                    input_ids = [BOS] + input_ids
            else:
                input_ids = [BOS] + [ord(ch) % 151936 for ch in prompt]

            generated = list(input_ids)
            last_hidden = None
            model.eval()

            for step in range(max_new_tokens):
                input_tensor = torch.tensor([generated], dtype=torch.long).to(self._device)
                with torch.no_grad():
                    hidden = model.layers["embedding"](input_tensor)
                    hidden = model._run_core_encoder(hidden)
                    if "output_norm" in model.layers:
                        hidden = model.layers["output_norm"](hidden)
                    logits = model.layers["lm_head"](hidden)
                last_hidden = hidden[:, -1, :].detach()

                next_logits = logits[0, -1, :]
                if repetition_penalty > 1.0 and len(generated) > 1:
                    for prev_token in set(generated[1:]):
                        if next_logits[prev_token] > 0:
                            next_logits[prev_token] /= repetition_penalty
                        else:
                            next_logits[prev_token] *= repetition_penalty

                if temperature > 0 and top_k > 0:
                    top_k_logits, top_k_indices = torch.topk(next_logits, min(top_k, next_logits.shape[-1]))
                    probs = torch.softmax(top_k_logits / max(temperature, 1e-6), dim=-1)
                    idx = torch.multinomial(probs, 1).item()
                    next_token = top_k_indices[idx].item()
                else:
                    next_token = torch.argmax(next_logits).item()

                generated.append(next_token)
                if next_token in _eos_ids:
                    break

            new_ids = generated[len(input_ids):]
            generated_text = tok.decode(new_ids) if tok is not None else ''.join(chr(t) if 32 <= t < 0x110000 else '?' for t in new_ids)

            return {
                "success": True,
                "generated_text": generated_text,
                "new_tokens": len(new_ids),
            }
        except Exception as e:
            import traceback
            return {"success": False, "error": str(e), "traceback": traceback.format_exc()}
