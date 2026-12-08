# -*- coding: utf-8 -*-
"""认知自然语言生成 - 混合生成"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

from common.L4_0_engines.cognitive.nlg.engine import Intent, NLGResult, CognitiveNLG

logger = logging.getLogger(__name__)


class CognitiveNLGHybrid(CognitiveNLG):
    """
    混合生成: 意识态调制 lm_head 输出 (v4.5)

    如果 TiandaoCoreModel 已绑定，使用 consciousness_modulated_lm()，
    Hilbert 度量 (coh/ent/pur/energy) 直接调制 logits 分布。
    如果模型不可用，降级为纯规则 generate()。
    """

    _lm_model: Any = None

    def bind_model(self, core_model: Any) -> None:
        """绑定 TiandaoCoreModel 实例，启用 lm_head 文本生成。"""
        self._lm_model = core_model

    def generate_hybrid(self,
                        user_message: str,
                        cognitive_signal: Dict[str, float],
                        dialog_context: str = "",
                        introspector: Any = None,
                        max_new_tokens: int = 32,
                        temperature: float = 0.8,
                        ) -> NLGResult:
        if self._lm_model is None:
            return self.generate(user_message, cognitive_signal, dialog_context, introspector)

        t0 = time.time()
        self._total_generations += 1

        try:
            import torch
            tokens = self._tokenize_input(user_message, dialog_context)

            with torch.no_grad():
                modulated = self._lm_model.consciousness_modulated_lm(
                    tokens, cognitive_signal,
                )
                logits = modulated[0, -1, :]
                probs = torch.softmax(logits, dim=-1)

                generated_ids = []
                for _ in range(max_new_tokens):
                    valid_indices = torch.where(torch.isfinite(probs))[0]
                    if len(valid_indices) == 0:
                        break
                    valid_probs = probs[valid_indices]
                    idx = torch.multinomial(valid_probs, 1).item()
                    next_id = valid_indices[idx].item()
                    if next_id <= 1:
                        break
                    generated_ids.append(next_id)

                    next_tensor = torch.tensor([next_id], device=logits.device).unsqueeze(0)
                    full_tokens = torch.cat([tokens, next_tensor], dim=1)
                    modulated_step = self._lm_model.consciousness_modulated_lm(
                        full_tokens, cognitive_signal,
                    )
                    logits = modulated_step[0, -1, :]
                    probs = torch.softmax(logits, dim=-1)

                model_text = " ".join(str(tid) for tid in generated_ids)
        except Exception:
            return self.generate(user_message, cognitive_signal, dialog_context, introspector)

        energy = float(cognitive_signal.get("energy", 0.5))
        entropy = float(cognitive_signal.get("entropy", 0.3))
        attention = float(cognitive_signal.get("attention", 0.5))
        intent, confidence, key_topic = self._recognize_intent(user_message, dialog_context)

        energy_level = self._energy_level(energy)
        entropy_level = self._entropy_level(entropy)
        tone = self._tone_for_levels(energy_level, entropy_level)

        cognitive_suffix = (
            f"  [能量:{energy:.2f}({self._energy_word_cn(energy)})"
            f" 注意力:{attention:.2f} 一致性:{cognitive_signal.get('coherence',0.5):.2f}]"
            if model_text else ""
        )
        reply = model_text.strip() if model_text else "（模型暂时无法生成文本）"

        elapsed = (time.time() - t0) * 1000
        return NLGResult(
            reply=reply if not cognitive_suffix else reply + cognitive_suffix,
            intent=intent, confidence=confidence, emotional_tone=tone,
            cognitive_snapshot={"energy": energy, "entropy": entropy, "attention": attention},
            template_used="lm_head_hybrid", latency_ms=elapsed,
        )

    def _tokenize_input(self, user_message: str, dialog_context: str) -> "torch.Tensor":
        import torch
        full_text = (dialog_context + " " + user_message)[:256]
        ids = [min(abs(hash(ch)) % 500, 499) for ch in full_text if ord(ch) > 32]
        if not ids:
            ids = [1]
        return torch.tensor(ids, dtype=torch.long).unsqueeze(0)

    @staticmethod
    def _tone_for_levels(energy_level: str, entropy_level: str) -> str:
        tones = {
            ("high", "low"): "focused",
            ("high", "high"): "excited",
            ("normal", "normal"): "neutral",
            ("low", "high"): "fatigued",
            ("low", "low"): "calm",
        }
        return tones.get((energy_level, entropy_level), "neutral")


__all__ = ["CognitiveNLGHybrid"]