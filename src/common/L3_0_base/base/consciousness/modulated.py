# -*- coding: utf-8 -*-
"""
意识态调制 Mixin — 用 Hilbert 度量调制语言模型 logits 分布。

提取自 TiandaoCoreModel.consciousness_modulated_lm()，
供 SelfAssemblingModel 等模型共用。

要求宿主类有 self.lm_forward(token_ids) -> logits 方法。
"""
import logging
from common.L1_0_definitions.brand import get_logger
from typing import Dict

import torch

_logger = get_logger("consciousness_modulated")


class ConsciousnessModulatedMixin:
    """Hilbert 意识态调制 logits Mixin。

    宿主类必须实现:
      - self.lm_forward(token_ids) -> Tensor [B, L, vocab]
      - self.last_attention: Dict (用于记录调制参数)
    """

    @torch.no_grad()
    def consciousness_modulated_lm(
        self, token_ids: torch.Tensor,
        consciousness_state: Dict[str, float],
    ) -> torch.Tensor:
        """意识态调制语言模型输出 (v4.5)

        Hilbert 度量直接调制 lm_head 的 logits 分布:
          coherence → 温度缩放 (高coherence=低温=聚焦)
          entropy   → logit噪声 (高entropy=高噪声=发散)
          purity    → top-k 过滤 (低purity=宽分布)
          energy    → 整体增益
        """
        logits = self.lm_forward(token_ids)  # [B, L, vocab]

        energy = float(consciousness_state.get("energy", 0.5))
        entropy = float(consciousness_state.get("entropy", 0.3))
        coherence = float(consciousness_state.get("coherence", 0.5))
        purity = float(consciousness_state.get("purity", 0.8))

        # 温度: coherence↑ → temperature↓ → 分布更尖锐
        temperature = 1.5 - coherence * 1.2
        temperature = max(temperature, 0.3)

        # 熵噪声: entropy↑ → 注入更多随机扰动到 logits
        noise_scale = entropy * 0.4
        noise = torch.randn_like(logits) * noise_scale

        # 纯度收缩: purity↓ → 更多 token 有机会被选中
        topk_ratio = max(0.05, purity * 0.5)
        topk = max(2, int(logits.size(-1) * topk_ratio))

        # 能量增益
        gain = 0.8 + energy * 0.4

        # 调制
        modulated = (logits + noise) * gain / temperature

        # Top-k 截断: 只保留 top-k 个 token 的 logits
        topk_vals, topk_idx = torch.topk(modulated, topk, dim=-1)
        mask = torch.full_like(modulated, float('-inf'))
        mask.scatter_(-1, topk_idx, topk_vals)
        modulated = mask

        if not hasattr(self, 'last_attention'):
            self.last_attention = {}
        self.last_attention["consciousness_mod"] = {
            "temperature": temperature, "noise_scale": noise_scale,
            "topk": topk, "gain": gain,
        }
        return modulated
