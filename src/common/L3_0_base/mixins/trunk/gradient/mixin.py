# -*- coding: utf-8 -*-
from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
import time
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim

from common.L1_0_definitions.types.trunk_types import TrunkStepResult

_log = get_logger("trunk")


class GradientMixin:
    _optimizer: Optional[optim.Optimizer]
    _branches: Dict[str, Any]
    _trunk: Any
    _merge_fc: Optional[nn.Module]
    _lr: float
    _wd: float
    _grad_clip: float
    _step: int
    _best_loss: float
    _history: list
    device: str

    def build_optimizer(self) -> bool:
        param_groups = []
        total = 0

        for bid, bm in self._branches.items():
            if not bm.trainable or not bm.enabled:
                continue
            if not isinstance(bm.module, nn.Module):
                continue
            params = [p for p in bm.module.parameters() if p.requires_grad]
            if not params:
                continue
            param_groups.append({
                "params": params, "lr": self._lr * bm.lr_scale,
                "weight_decay": self._wd, "name": bid,
            })
            total += sum(p.numel() for p in params)

        if self._trunk is not None and isinstance(self._trunk, nn.Module):
            tp = [p for p in self._trunk.parameters() if p.requires_grad]
            if tp:
                param_groups.append({
                    "params": tp, "lr": self._lr,
                    "weight_decay": self._wd, "name": "trunk",
                })
                total += sum(p.numel() for p in tp)

        if self._merge_fc is not None:
            mp = [p for p in self._merge_fc.parameters() if p.requires_grad]
            if mp:
                param_groups.append({
                    "params": mp, "lr": self._lr * 0.5,
                    "weight_decay": self._wd, "name": "merge",
                })
                total += sum(p.numel() for p in mp)

        if not param_groups:
            _log.warning("无可训练参数")
            return False

        self._optimizer = optim.AdamW(param_groups, lr=self._lr,
                                       betas=(0.9, 0.999))
        _log.info("优化器: %d组 %d参数 lr=%.6f", len(param_groups), total, self._lr)
        return True

    def train_step(self, sensory_batch: torch.Tensor,
                   targets: Optional[torch.Tensor] = None,
                   text_tokens: Optional[torch.Tensor] = None
                   ) -> TrunkStepResult:
        t0 = time.perf_counter()
        self._step += 1

        # [P394调试] 无条件打印，看看 train_step 有没有被调用
        if self._step <= 3:
            _log.info("[P394调试] train_step 第 %d 步被调用！optimizer=%s", self._step, self._optimizer is not None)

        if self._optimizer is None:
            self.build_optimizer()

        if self._optimizer is None:
            branch_outputs, fused = self._forward_branches(sensory_batch, text_tokens)
            main_loss, _trunk_info = self._forward_trunk(fused, targets)
            loss_val = float(main_loss.detach()) if torch.is_tensor(main_loss) else float(main_loss)
            return TrunkStepResult(
                step=self._step, total_loss=loss_val,
                branch_losses={}, ms=(time.perf_counter() - t0) * 1000,
            )

        self._optimizer.zero_grad(set_to_none=True)

        branch_outputs, fused = self._forward_branches(sensory_batch, text_tokens)  # type: ignore[attr-defined]
        main_loss, trunk_info = self._forward_trunk(fused, targets)  # type: ignore[attr-defined]

        total_loss = main_loss if torch.is_tensor(main_loss) else torch.tensor(main_loss, device=self.device)
        branch_losses = {"main": float(total_loss.item())}

        for bid, out in branch_outputs.items():
            if torch.is_tensor(out) and out.requires_grad:
                bl = out.abs().mean() * 0.01
                total_loss = total_loss + bl
                branch_losses[bid] = float(bl.item())
            elif torch.is_tensor(out):
                branch_losses[bid] = 0.0

        # [P394] 计算多模态认知对齐损失！
        # 从 branch_outputs 里找视觉和语言分支的输出，计算认知对齐损失
        try:
            import torch.nn.functional as F
            visual_feat = None
            language_feat = None
            if self._step <= 3:
                _log.info("[P394调试] branch_outputs keys: %s", list(branch_outputs.keys()))
            for bid, out in branch_outputs.items():
                if not torch.is_tensor(out):
                    if self._step <= 3:
                        _log.info("[P394调试] 分支 %s 不是 tensor，跳过", bid)
                    continue
                bid_lower = bid.lower()
                if self._step <= 3:
                    _log.info("[P394调试] 分支 %s 是 tensor，shape=%s", bid, str(out.shape))
                if 'vision' in bid_lower or 'visual' in bid_lower or 'clip' in bid_lower:
                    visual_feat = out
                elif 'language' in bid_lower or 'text' in bid_lower or 'llm' in bid_lower:
                    language_feat = out

            if visual_feat is not None and language_feat is not None:
                if self._step <= 3:
                    _log.info("[P394调试] 视觉和语言分支都找到了！开始计算认知损失")
                # 对齐维度
                v = visual_feat.reshape(visual_feat.shape[0], -1)
                l = language_feat.reshape(language_feat.shape[0], -1)
                min_d = min(v.shape[-1], l.shape[-1])
                v = v[:, :min_d]
                l = l[:, :min_d]

                # 认知对齐损失 = 0.7 * MSE + 0.3 * (1 - cosine_similarity)
                cog_mse = F.mse_loss(v, l)
                cog_cos = 1.0 - F.cosine_similarity(v, l, dim=-1).mean()
                cognitive_loss_val = 0.7 * cog_mse + 0.3 * cog_cos

                # 权重 0.1 加到总损失里！保持 tensor 类型，真正进计算图！
                cog_weight = 0.1
                total_loss = total_loss + cognitive_loss_val * cog_weight
                branch_losses['cognitive_alignment'] = round(float(cognitive_loss_val.item()), 4)
                _log.info(
                    "[P394] 认知对齐损失: %.4f (权重 %.2f, 已进计算图，会反向传播)",
                    float(cognitive_loss_val.item()), cog_weight
                )
            else:
                if self._step <= 3:
                    _log.info("[P394调试] 视觉或语言分支没找到！visual=%s, language=%s", visual_feat is not None, language_feat is not None)
        except Exception as e:
            _log.warning("[P394] 认知损失计算失败: %s", str(e)[:200])

        if torch.is_tensor(total_loss) and total_loss.requires_grad:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for pg in self._optimizer.param_groups for p in pg["params"]],
                max_norm=self._grad_clip)
            self._optimizer.step()
        elif hasattr(total_loss, 'requires_grad') and not total_loss.requires_grad:
            _log.debug("step %d: no grad, skipping backward (VisionEncoder not torch-based)", self._step)

        branch_grads = {}
        for pg in self._optimizer.param_groups:
            name = pg.get("name", "?")
            gn = sum(p.grad.norm().item() for p in pg["params"]
                     if p.grad is not None)
            branch_grads[name] = gn

        total_val = float(total_loss.item())
        if total_val < self._best_loss:
            self._best_loss = total_val

        self._history.append({"step": self._step, "loss": total_val})

        return TrunkStepResult(
            step=self._step, total_loss=total_val,
            branch_losses=branch_losses, branch_grads=branch_grads,
            ms=(time.perf_counter() - t0) * 1000,
        )
