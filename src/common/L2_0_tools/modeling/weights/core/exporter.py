# -*- coding: utf-8 -*-
"""
权重导出器 — 从 UnifiedSingularTrainer 中提取的权重管理职责

负责: 模型权重导出(NPY/JSON)、检查点保存/加载、权重兼容性校验
"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from common.L1_0_definitions.constants.path_constants import config_get as configuration_get
from common.L2_0_tools.exception_handler import ExceptionHandler
from common.L1_0_definitions.config.trainer_config import EpochResult

_logger = logging.getLogger("WeightExporter")


class WeightExporter(ToolBase):
    """权重导出器 — 管理模型权重的导出、保存与加载"""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._eh = ExceptionHandler.skip_on_error(_logger, "WeightExporter")

    # ── NPY 权重导出 ──

    def export_npy_weights(
        self,
        model: nn.Module,
        epoch: int,
        step: int,
        history: Any,
    ) -> None:
        """导出模型权重为 NPY 格式，附带 manifest.json"""
        dirpath = str(config_get(
            'paths', 'weights_dir', default='data/weights')) + '/current'
        os.makedirs(dirpath, exist_ok=True)

        def _export():
            with torch.no_grad():
                for name in ["embedding", "lstm", "lm_head", "classifier"]:
                    module = getattr(model, name, None)
                    if module is not None and hasattr(module, "weight"):
                        arr = module.weight.detach().cpu().numpy()
                        np.save(os.path.join(dirpath, f"{name}.npy"), arr)
                        if hasattr(module, "bias") and module.bias is not None:
                            arr_b = module.bias.detach().cpu().numpy()
                            np.save(os.path.join(dirpath, f"{name}_bias.npy"), arr_b)

            last = history.epochs[-1] if history.epochs else None
            manifest = {
                "epoch": epoch,
                "step": step,
                "best_val_loss": history.best_val_loss,
                "train_loss": float(last.train_loss) if last else 1.0,
                "val_loss": float(last.val_loss) if last else 1.0,
                "val_acc": float(last.val_acc) if last and last.val_acc else 0.0,
                "lr": float(last.lr) if last else 0.0,
                "elapsed_s": float(last.elapsed_s) if last else 0.0,
                "files": [f for f in os.listdir(dirpath) if f.endswith(".npy")],
            }
            with open(os.path.join(dirpath, "_weights_manifest.json"), "w",
                      encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)

        self._eh.safe_execute(_export)

    # ── 检查点保存 ──

    def save_checkpoint(
        self,
        path: str,
        model: nn.Module,
        reconstruction_head: Optional[nn.Module],
        optimizer_manager: Any,
        history: Any,
        token_freq: Dict[str, int],
    ) -> None:
        """保存完整训练检查点"""
        os.makedirs(os.path.dirname(path), exist_ok=True)

        # 截断 token_freq 避免过大
        freq_items = list(token_freq.items())
        freq_slice = dict(freq_items[-1000:]) if len(freq_items) > 1000 else token_freq

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer_manager.optimizer.state_dict(),
            "scheduler_state_dict": optimizer_manager.scheduler.state_dict(),
            "checkpoint_schema_version": 2,
            "epoch": len(history.epochs),
            "step": optimizer_manager.current_step,
            "best_val_loss": history.best_val_loss,
            "history": [r.__dict__ for r in history.epochs],
            "token_freq": freq_slice,
        }

        if reconstruction_head is not None:
            checkpoint["reconstruction_head_state_dict"] = reconstruction_head.state_dict()

        torch.save(checkpoint, path)
        _logger.info("[WeightExporter] Checkpoint saved: %s", path)

    # ── 检查点加载 ──

    def load_checkpoint(
        self,
        path: str,
        model: nn.Module,
        reconstruction_head: Optional[nn.Module],
        optimizer_manager: Any,
        history: Any,
        token_freq: Dict[str, int],
    ) -> bool:
        """加载训练检查点，自动处理兼容性问题"""
        if not os.path.isfile(path):
            return False

        try:
            ckpt = torch.load(path, map_location=self.device)
        except Exception as e:
            _logger.warning("[WeightExporter] Checkpoint 读取失败: %s", e)
            return False

        # 加载模型权重（形状兼容）
        model_sd = self._compatible_state_dict(
            ckpt["model_state_dict"], model.state_dict())
        model.load_state_dict(model_sd, strict=False)

        # 加载优化器（状态兼容）
        opt_ok = optimizer_manager.is_compatible(
            ckpt.get("optimizer_state_dict", {}))
        if opt_ok:
            optimizer_manager.optimizer.load_state_dict(
                ckpt["optimizer_state_dict"])
        else:
            _logger.info("[WeightExporter] 优化器状态不兼容，使用全新初始化")

        # 加载重建头
        if reconstruction_head is not None and "reconstruction_head_state_dict" in ckpt:
            head_sd = self._compatible_state_dict(
                ckpt["reconstruction_head_state_dict"],
                reconstruction_head.state_dict())
            reconstruction_head.load_state_dict(head_sd, strict=False)

        # 加载步数
        loaded_step = ckpt.get("step", 0)
        optimizer_manager.current_step = loaded_step
        optimizer_manager.rebuild_scheduler(loaded_step)

        # 加载 token 频率
        token_freq.update(ckpt.get("token_freq", {}))

        # 重建历史
        history.best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        if isinstance(ckpt.get("history", []), list):
            for r in ckpt["history"]:
                if isinstance(r, dict):
                    history.record(self._epoch_result_from_checkpoint(r))

        _logger.info("[WeightExporter] Checkpoint loaded: epoch=%d step=%d",
                     ckpt.get("epoch", 0), loaded_step)
        return True

    @staticmethod
    def _epoch_result_from_checkpoint(raw: Dict[str, Any]):
        """从检查点字典构造 EpochResult"""
        train_loss = float(raw.get("train_loss", 0.0))
        val_accuracy = raw.get("val_accuracy", raw.get("val_acc", 0.0))
        return EpochResult(
            epoch=int(raw.get("epoch", 0)),
            train_loss=train_loss,
            val_loss=float(raw.get("val_loss", 0.0)),
            val_accuracy=float(val_accuracy),
            lm_loss=float(raw.get("lm_loss", train_loss)),
            recon_loss=float(raw.get("recon_loss", 0.0)),
            lr=float(raw.get("lr", 0.0)),
            elapsed_s=float(raw.get("elapsed_s", 0.0)),
            best=bool(raw.get("best", False)),
        )

    @staticmethod
    def _compatible_state_dict(
        ckpt_sd: Dict[str, torch.Tensor],
        target_sd: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """过滤检查点中与目标形状不匹配的张量"""
        matched: Dict[str, torch.Tensor] = {}
        skipped = 0
        for key, ckpt_tensor in ckpt_sd.items():
            target_tensor = target_sd.get(key)
            if target_tensor is not None and ckpt_tensor.shape == target_tensor.shape:
                matched[key] = ckpt_tensor
            else:
                skipped += 1
        if skipped:
            _logger.info("[WeightExporter] 形状过滤: 加载 %d, 跳过 %d",
                        len(matched), skipped)
        return matched

    # ── 嵌入矩阵导出 ──

    @staticmethod
    def get_embedding_matrix(model: nn.Module) -> np.ndarray:
        """获取嵌入层权重矩阵（numpy 格式）"""
        with torch.no_grad():
            return model.embedding.weight.cpu().numpy()
