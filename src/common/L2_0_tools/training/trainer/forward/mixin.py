"""
训练器前向传播 Mixin

包含语言模型前向传播、感知上下文注入、认知状态同步等方法。
作为 Mixin 被 UnifiedSingularTrainer 继承，通过 self 访问主类属性。
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase
import logging
from typing import Any, Optional, Tuple

import torch
import numpy as np

try:
    from common.L4_0_engines.cognitive.consciousness import get_consciousness_class
    ConsciousnessConvergenceMonitor = get_consciousness_class("consciousness_convergence_monitor")
except Exception:
    ConsciousnessConvergenceMonitor = None  # type: ignore
try:
    from common.L4_0_engines.vision.shared.vision import shared_vision
except ImportError:
    shared_vision = None  # type: ignore
try:
    from common.L4_0_engines.vision.shared.vision import _get_cognitive_state, _set_cognitive_state
except ImportError:
    _get_cognitive_state = None  # type: ignore
    _set_cognitive_state = None  # type: ignore

_logger = logging.getLogger("UnifiedTrainer")


class ForwardModelMixin(ToolBase):
    """前向传播方法集 — 语言模型推理与认知状态管理"""

    model: Any
    device: Any
    tokenizer: Any
    _eh: Any
    _consciousness_bridge: Any
    _integrator: Any
    _convergence_monitor: Any

    def _lm_forward_hidden(self, token_ids: torch.Tensor,
                           sensory_context=None):
        emb_lstm = self.model.embedding(token_ids)
        lstm_out, _ = self.model.lstm(emb_lstm)

        extra = torch.zeros(lstm_out.size(0), lstm_out.size(1), lstm_out.size(2),
                           device=lstm_out.device, dtype=lstm_out.dtype)
        sensory_injected = False
        if sensory_context is not None:
            sensory_ctx = sensory_context.to(lstm_out.device).float()
            if sensory_ctx.dim() == 1:
                sensory_ctx = sensory_ctx.unsqueeze(0)
            sl = lstm_out.size(1)
            gate = self.model._sensory_gate(sensory_ctx)
            gate = gate.unsqueeze(1).expand(-1, sl, -1)
            extra = extra.add(lstm_out * gate, alpha=0.15)
            sensory_injected = True
        if getattr(self.model, 'ssm', None) is not None:
            self._eh.safe_execute(
                lambda: extra.add(
                    torch.cat([
                        self.model.ssm(self.model.embedding(token_ids).clone()),
                        self.model.ssm(self.model.embedding(token_ids).clone()),
                    ], dim=-1), alpha=0.3))
        if getattr(self.model, 'sparse_attn', None) is not None:
            self._eh.safe_execute(
                lambda: extra.add(
                    self.model.sparse_attn(lstm_out, lstm_out, lstm_out)[0],
                    alpha=0.2))
        if getattr(self.model, 'moe', None) is not None:
            self._eh.safe_execute(
                lambda: extra.add(
                    self.model.moe(lstm_out), alpha=0.15))

        combined = torch.add(lstm_out, extra)
        logits = self.model.lm_head(combined)
        bs, sl, dim = logits.size()
        return logits.reshape(bs * sl, -1), logits, lstm_out, sensory_injected

    def _lm_forward(self, token_ids: torch.Tensor,
                     sensory_context=None) -> Tuple[torch.Tensor, torch.Tensor]:
        flat, full, _, _ = self._lm_forward_hidden(token_ids,
                                                    sensory_context=sensory_context)
        return flat, full

    def _get_lstm_hidden(self, token_ids: torch.Tensor) -> torch.Tensor:
        _, _, hidden, _ = self._lm_forward_hidden(token_ids)
        return hidden

    def _sync_cognitive_state(self, coherence: float, entropy: float, purity: float) -> None:
        cs_existing = _get_cognitive_state() or {}
        cs_existing["training_coherence"] = float(coherence)
        cs_existing["training_entropy"] = float(entropy)
        cs_existing["training_purity"] = float(purity)
        _set_cognitive_state(
            awareness=cs_existing.get("awareness", 0.5),
            attention=cs_existing.get("attention", 0.5),
            energy=cs_existing.get("energy", 0.5),
            coherence=cs_existing.get("coherence", 0.5),
        )
        shared_vision._set_extended_state("training_coherence", float(coherence))
        shared_vision._set_extended_state("training_entropy", float(entropy))
        shared_vision._set_extended_state("training_purity", float(purity))

    def _compute_convergence_impl(
        self, coherence: float, entropy: float, purity: float
    ) -> torch.Tensor:
        cs = _get_cognitive_state()
        if not cs:
            return torch.tensor(0.0, device=self.device)
        sys_a = {
            "coherence": cs.get("coherence", 0.5),
            "attention": cs.get("attention", 0.5),
            "energy": cs.get("energy", 0.5),
        }
        sys_b = {"coherence": coherence, "entropy": entropy, "purity": purity}
        conv_monitor = getattr(self, "_convergence_monitor", None)
        if conv_monitor is None:
            conv_monitor = ConsciousnessConvergenceMonitor()
            self._convergence_monitor = conv_monitor
        result = conv_monitor.compare(sys_a, sys_b)
        cl = torch.tensor(result.coherence_gap * 0.3, device=self.device)
        self._eh.safe_execute(
            lambda: __import__('common.L5_0_core.shared_vision', fromlist=['_set_extended_state'])
            ._set_extended_state("convergence_loss", float(cl.item())))
        return cl
