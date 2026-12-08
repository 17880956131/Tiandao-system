# -*- coding: utf-8 -*-
"""
OnlineSparsity — 训练循环内在线稀疏化
=========================================

[P358] 完整管线：
  在线：每 N 步建掩码，每步执行掩码，掩码存磁盘
  离线：做梦时读在线掩码（不重复剪），离线压缩后保留率回传
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
import os
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger("OnlineSparsity")


class OnlineSparsity:
    """训练循环内在线稀疏化（持久掩码 + 磁盘持久化 + 离线回传）"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        sp_cfg = cfg.get("online_sparsity", {})

        self.enabled: bool = bool(sp_cfg.get("enabled", True))
        self.interval: int = int(sp_cfg.get("interval", 100))
        self.sparsity_ratio: float = float(sp_cfg.get("sparsity_ratio", 0.2))
        self.min_weight_size: int = int(sp_cfg.get("min_weight_size", 100))
        # [动态演化] 重生长比例：被剪参数中按"梯度重要性"恢复的比例。
        # 剪枝(减掉不必要) + 重生长(需要时自己长回来) 成对，才是动态稀疏的完整循环。
        self.regrow_ratio: float = float(sp_cfg.get("regrow_ratio", 0.5))

        self._masks: Dict[int, torch.Tensor] = {}
        self._step_count: int = 0
        self._total_pruned: int = 0
        self._total_regrown: int = 0
        self._feedback_retention: Optional[float] = None
        self._mask_path: str = sp_cfg.get(
            "mask_save_path", "data/cache/sparsity_masks.pt")

        if self.enabled:
            logger.info(
                "[P358] OnlineSparsity: interval=%d, ratio=%.1f",
                self.interval, self.sparsity_ratio,
            )

    def tick(self, global_step: int, params: list,
             force_rebuild: bool = False) -> Dict[str, Any]:
        if not self.enabled or not params:
            return {"skipped": True}

        self._step_count += 1
        self._apply_masks(params)

        if not force_rebuild and self._step_count % self.interval != 0:
            return {"mask_applied": True, "step": self._step_count}

        # 重建掩码——用离线回传的保留率
        prune_ratio = self.sparsity_ratio
        if self._feedback_retention is not None:
            prune_ratio = 1.0 - self._feedback_retention
            logger.info("[P358] 使用离线回传保留率: %.1f%% → 剪枝 %.1f%%",
                        self._feedback_retention * 100, prune_ratio * 100)

        zeros_added = 0
        regrown = 0
        total_params = 0
        self._masks.clear()

        with torch.no_grad():
            for p in params:
                if not hasattr(p, 'data') or p.data.numel() < self.min_weight_size:
                    continue
                w = p.data
                total_params += w.numel()
                flat = w.abs().flatten()
                kth = int(flat.numel() * prune_ratio)
                if kth == 0:
                    continue
                thresh = torch.kthvalue(flat, kth).values.item()
                mask = w.abs() <= thresh

                # [动态演化-重生长] 被剪参数中，梯度重要性高的"长回来"（恢复权重+梯度流动）。
                # 剪枝按幅度(绝对值小=当前不重要)，重生长按梯度(梯度大=未来需要)——
                # 幅度小但梯度大 → 正在被学习/即将变得重要的参数，不能剪死。
                if self.regrow_ratio > 0 and p.grad is not None:
                    grad_abs = p.grad.abs()
                    masked_grad = torch.where(mask, grad_abs, torch.zeros_like(grad_abs))
                    kth_rg = int(mask.sum().item() * self.regrow_ratio)
                    _mask_cnt = int(mask.sum().item())
                    if kth_rg > 0 and _mask_cnt > 0:
                        # 取 mask 内"梯度最大"的 kth_rg 个恢复。
                        # 注意：torch.kthvalue 返回第 k 小值（含大量 0 会误取 0），
                        # 必须用 topk 取第 k 大梯度 —— 幅度小但梯度大 = 正在学习/即将重要，不能剪死。
                        topk_vals, _ = torch.topk(masked_grad.flatten(), min(kth_rg, _mask_cnt))
                        rg_thresh = topk_vals[-1].item()
                        regrow = (masked_grad >= rg_thresh) & mask
                        mask = mask & ~regrow  # 恢复的从剪枝掩码移除（不剪）
                        regrown += regrow.sum().item()

                zeros_added += mask.sum().item()
                w[mask] = 0.0
                if p.grad is not None:
                    p.grad[mask] = 0.0
                self._masks[id(p)] = mask

        self._total_pruned += zeros_added
        self._total_regrown += regrown
        return {
            "step": self._step_count,
            "rebuilt_mask": True,
            "pruned_zeros": zeros_added,
            "regrown": regrown,
            "total_params": total_params,
            "sparsity_ratio": zeros_added / max(total_params, 1),
            "masks_count": len(self._masks),
        }

    def _apply_masks(self, params: list) -> None:
        if not self._masks:
            return
        with torch.no_grad():
            for p in params:
                pid = id(p)
                if pid in self._masks:
                    mask = self._masks[pid]
                    p.data[mask] = 0.0
                    if p.grad is not None:
                        p.grad[mask] = 0.0

    def save_masks_to_disk(self, params: list) -> str:
        """把在线掩码存到磁盘，供离线压缩读取"""
        os.makedirs(os.path.dirname(self._mask_path), exist_ok=True)
        mask_data = {}
        for i, p in enumerate(params):
            if id(p) in self._masks:
                mask_data[f"param_{i}"] = {
                    "shape": list(p.shape),
                    "mask": self._masks[id(p)].cpu(),
                }
        torch.save({
            "masks": mask_data,
            "sparsity_ratio": self.sparsity_ratio,
            "total_pruned": self._total_pruned,
        }, self._mask_path)
        return self._mask_path

    def receive_retention_feedback(self, retention_ratio: float) -> None:
        """离线压缩完，把保留率回传给在线"""
        self._feedback_retention = float(retention_ratio)
        logger.info("[P358] 收到离线保留率回传: %.1f%%", retention_ratio * 100)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "interval": self.interval,
            "sparsity_ratio": self.sparsity_ratio,
            "regrow_ratio": self.regrow_ratio,
            "total_rebuilds": self._step_count // max(self.interval, 1),
            "masks_count": len(self._masks),
            "cumulative_pruned": self._total_pruned,
            "cumulative_regrown": self._total_regrown,
            "feedback_retention": self._feedback_retention,
        }

