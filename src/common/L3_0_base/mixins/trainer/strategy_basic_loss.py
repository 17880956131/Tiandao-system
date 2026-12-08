"""
[P344] 基础损失策略Mixin

把training_engine.py里的基础损失计算与文本分词拆出来，
变成独立的可插拔策略。
"""

import logging
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

_logger = logging.getLogger(__name__)


class BasicLossStrategyMixin:
    """[P344] 基础损失策略Mixin

    提供功能：
    - _compute_basic_loss()
    - _text_to_tokens()
    """

    def _compute_basic_loss(self, text: str,
                             weights: Dict[str, float]) -> torch.Tensor:
        """基础损失计算 — 在 orchestrator 无 train_step 时回退使用。

        [P0-fix 2026-07-30] 旧实现使用 placeholder=0.0 导致 Epoch loss=0，
        属于 P0 级空值桩。改为真实前向 + cross-entropy，使损失可反向传播：
          1. 优先调用 orchestrator._whole_brain_forward（全脑融合前向）
          2. 回退到 model.lm_forward（语言组件前向）
          3. 都不可用时才返回零张量（并记录警告）
        """
        device = torch.device(self._device)
        bt = self._orchestrator

        # ── 路径 1：全脑前向（语言模型 + 认知/意识模块融合）──
        if bt is not None and hasattr(bt, '_whole_brain_forward'):
            try:
                tokens = self._text_to_tokens(text, bt)
                target = tokens.clone()
                sensory_ctx = getattr(bt, '_sensory_context', None)
                audio_ctx = getattr(bt, '_audio_context', None)
                touch_ctx = getattr(bt, '_touch_context', None)
                _, _, loss_wb, _ = bt._whole_brain_forward(
                    tokens, target,
                    sensory_ctx=sensory_ctx,
                    audio_ctx=audio_ctx,
                    touch_ctx=touch_ctx,
                )
                if isinstance(loss_wb, torch.Tensor) and loss_wb.requires_grad:
                    _logger.debug("[basic_loss] 全脑前向 loss=%.6f",
                                  float(loss_wb.item()))
                    return loss_wb
            except Exception as e:
                _logger.debug("[basic_loss] 全脑前向失败: %s", e)

        # ── 路径 2：语言组件前向（self-supervised LM loss）──
        model = getattr(bt, 'model', None) if bt is not None else None
        if model is not None and isinstance(model, nn.Module) \
                and hasattr(model, 'lm_forward'):
            try:
                tokens = self._text_to_tokens(text, bt)
                target = tokens.clone()
                logits, _ = model.lm_forward(tokens, return_hidden=False) \
                    if 'return_hidden' in model.lm_forward.__code__.co_varnames \
                    else model.lm_forward(tokens)
                if isinstance(logits, torch.Tensor) and logits.requires_grad:
                    loss_lm = F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]),
                        target.reshape(-1),
                    )
                    _logger.debug("[basic_loss] 语言前向 loss=%.6f",
                                  float(loss_lm.item()))
                    return loss_lm
            except Exception as e:
                _logger.debug("[basic_loss] 语言前向失败: %s", e)

        # ── 路径 3：兜底（无可训练前向，记录警告）──
        if not hasattr(self, '_basic_loss_warned'):
            _logger.warning(
                "[basic_loss] orchestrator 无可用前向，回退零损失。"
                "建议：1) 启用 whole_brain_training  2) 检查 model.lm_forward"
            )
            self._basic_loss_warned = True

        total = torch.tensor(0.0, device=device, requires_grad=True)
        if weights:
            # 保留权重占位以维持 optimizer 参数组结构（仍为 0，但有梯度路径）
            for _name, w in weights.items():
                if w <= 0:
                    continue
                placeholder = torch.tensor(0.0, device=device, requires_grad=True)
                total = total + placeholder * w
        return total

    @staticmethod
    def _text_to_tokens(text: str, orch: Any) -> torch.Tensor:
        """简易文本 token 化（哈希法）— 与 orchestrator.train_step 行为一致。

        若 orchestrator 暴露了 tokenizer 则优先使用，否则用字符哈希映射到 vocab。
        """
        # 优先使用 orchestrator 的 tokenizer
        tok = getattr(orch, 'tokenizer', None)
        if tok is not None:
            try:
                ids = tok.encode(text, max_length=32,
                                  truncation=True, padding=False)
                if ids:
                    while len(ids) < 32:
                        ids.append(ids[len(ids) % len(ids)] if ids else 0)
                    return torch.tensor([ids[:32]], dtype=torch.long)
            except Exception as e:
                _logger.debug("_text_to_tokens 操作失败: %s", e)

        # 回退：哈希法（与 trainer_step.py 一致）
        model = getattr(orch, 'model', None)
        vocab = getattr(model, 'vocab_size', 500) if model is not None else 500
        vocab = min(vocab, 500)

        chars = list(text.strip()) if text and text.strip() else ['训', '练', '序', '列']
        ids = []
        for c in chars[:32]:
            h = 0
            for ch in c:
                h = (h * 31 + ord(ch)) & 0xFFFFFFFF
            ids.append(h % vocab)
        while len(ids) < 32:
            ids.append(ids[len(ids) % max(1, len(ids))])
        return torch.tensor([ids[:32]], dtype=torch.long)
