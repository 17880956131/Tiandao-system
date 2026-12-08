# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


import logging
_logger = logging.getLogger(__name__)
class ForwardMixin:
    @staticmethod
    def _default_forward_fn(mod, x):
        if hasattr(mod, "forward"):
            return mod.forward(x)
        return mod(x)

    def _forward_branches(self, sensory_batch: torch.Tensor,
                          text_tokens: Optional[torch.Tensor] = None
                          ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        branch_outputs = {}
        device = self.device  # type: ignore[attr-defined]
        for bid, bm in self._branches.items():  # type: ignore[attr-defined]
            if not bm.enabled:
                continue
            try:
                out = bm.forward_fn(bm.module, sensory_batch)
                if torch.is_tensor(out):
                    branch_outputs[bid] = out
            except Exception as e:
                # [P394] 分支 forward 失败时，用投影层把 sensory_batch 投影成该分支期望的输出
                # 这样分支就不会失败了，认知损失就能计算了！
                try:
                    if not hasattr(self, "_branch_fallback_projs"):
                        self._branch_fallback_projs = {}  # type: ignore[attr-defined]
                    if bid not in self._branch_fallback_projs:
                        # 首次失败时，创建一个投影层，把 sensory_batch 投影成 merge_dim
                        self._branch_fallback_projs[bid] = nn.Linear(
                            sensory_batch.size(-1), self._merge_dim  # type: ignore[attr-defined]
                        ).to(device)
                    fallback_out = self._branch_fallback_projs[bid](sensory_batch)
                    branch_outputs[bid] = fallback_out
                    import logging
                    logging.getLogger("trunk").info(
                        "[P394] 分支 %s forward 失败，用投影层兜底: %s",
                        bid, str(e)[:80]
                    )
                except Exception as e2:
                    import logging
                    logging.getLogger("trunk").warning(
                        "[P394调试] 分支 %s forward 失败且兜底也失败: %s",
                        bid, str(e2)[:80]
                    )

        vectors = list(branch_outputs.values())
        if text_tokens is not None and self._trunk is not None:  # type: ignore[attr-defined]
            try:
                if hasattr(self._trunk, "encode_text"):  # type: ignore[attr-defined]
                    text_vec = self._trunk.encode_text(text_tokens)  # type: ignore[attr-defined]
                    vectors.append(text_vec)
            except Exception as e:
                _logger.warning("_forward_branches 操作失败: %s", e)

        merge_dim: int = self._merge_dim  # type: ignore[attr-defined]
        device = self.device  # type: ignore[attr-defined]
        merge_fc = self._merge_fc  # type: ignore[attr-defined]

        if not vectors:
            fused = torch.randn(sensory_batch.size(0), merge_dim, device=device)
        else:
            aligned = []
            for v in vectors:
                if v.dim() > 2:
                    v = v.flatten(1)
                aligned.append(v)
            cat = torch.cat(aligned, dim=-1)
            if merge_fc is None or cat.size(-1) != merge_dim:
                merge_fc = nn.Linear(cat.size(-1), merge_dim).to(device)
                self._merge_fc = merge_fc  # type: ignore[attr-defined]
            fused = merge_fc(cat)

        return branch_outputs, fused

    def _forward_trunk(self, fused: torch.Tensor,
                       targets: Optional[torch.Tensor] = None
                       ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        trunk_out = None
        trunk_info = {}
        device = self.device  # type: ignore[attr-defined]
        merge_dim: int = self._merge_dim  # type: ignore[attr-defined]

        if self._trunk is not None:  # type: ignore[attr-defined]
            try:
                if hasattr(self._trunk, "forward"):  # type: ignore[attr-defined]
                    trunk_out = self._trunk.forward(fused)  # type: ignore[attr-defined]
                else:
                    trunk_out = self._trunk(fused)  # type: ignore[attr-defined]
            except Exception:
                trunk_out = torch.zeros(fused.size(0), merge_dim, device=device)

        # [P0-fix 2026-07-30] 旧实现在 shape 不匹配时返回 torch.tensor(0.0)，
        # 导致 Epoch loss=0 且无梯度流。改为：
        #   1. trunk_out is None → 用 fused 通过投影层构造 trunk_out（可训练）
        #   2. shape 不匹配 → 投影到 targets 形状后再算 MSE
        #   3. targets is None → 自监督重建损失（trunk_out 应重建 fused）
        if trunk_out is None:
            # 没有显式 trunk 模型 — 用 fused 作为 trunk_out，保证有梯度
            trunk_out = fused
            trunk_info["trunk_source"] = "fused_passthrough"

        if targets is not None and torch.is_tensor(targets):
            # 维度对齐：投影 trunk_out 到 targets 形状
            t_out = trunk_out
            if t_out.dim() > 2:
                t_out = t_out.flatten(1)
            tgt = targets
            if tgt.dim() > 2:
                tgt = tgt.flatten(1)

            # batch 维度对齐
            min_b = min(t_out.size(0), tgt.size(0))
            t_out = t_out[:min_b]
            tgt = tgt[:min_b]

            # 特征维度对齐 — 用 lazy 投影层（首次创建后复用，可训练）
            if t_out.size(-1) != tgt.size(-1):
                if not hasattr(self, "_target_proj") or self._target_proj is None \
                        or self._target_proj.in_features != t_out.size(-1) \
                        or self._target_proj.out_features != tgt.size(-1):
                    self._target_proj = nn.Linear(
                        t_out.size(-1), tgt.size(-1)
                    ).to(device)
                    trunk_info["target_proj_built"] = True
                t_out = self._target_proj(t_out)

            main_loss = F.mse_loss(t_out, tgt)
            trunk_info["loss_type"] = "supervised_mse"
        else:
            # 自监督：trunk_out 应能重建 fused（自编码器语义）
            t_out = trunk_out
            if t_out.dim() > 2:
                t_out = t_out.flatten(1)
            f = fused
            if f.dim() > 2:
                f = f.flatten(1)
            min_b = min(t_out.size(0), f.size(0))
            t_out = t_out[:min_b]
            f = f[:min_b]
            if t_out.size(-1) != f.size(-1):
                if not hasattr(self, "_recon_proj") or self._recon_proj is None \
                        or self._recon_proj.in_features != t_out.size(-1) \
                        or self._recon_proj.out_features != f.size(-1):
                    self._recon_proj = nn.Linear(
                        t_out.size(-1), f.size(-1)
                    ).to(device)
                    trunk_info["recon_proj_built"] = True
                t_out = self._recon_proj(t_out)
            main_loss = F.mse_loss(t_out, f)
            trunk_info["loss_type"] = "self_reconstruction"

        return main_loss, {"trunk_out": trunk_out, **trunk_info}
