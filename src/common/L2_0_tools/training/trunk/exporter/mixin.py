# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L2_0_tools.tools_core.tool_base import ToolBase

import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
from typing import Any, Dict

import numpy as np
import torch.nn as nn

_log = get_logger("trunk")


class ExporterMixin(ToolBase):
    _branches: Dict[str, Any]
    _trunk: Any
    _merge_fc: nn.Module
    _step: int
    _epoch: int
    _best_loss: float
    _history: list
    _lr: float
    _wd: float
    _grad_clip: float
    _merge_dim: int
    _serializer: Any

    def _ensure_serializer(self):
        if self._serializer is None:
            try:
                from common.L4_0_engines.infra.schema.versioned.serializer import (
                    SchemaVersionedSerializer,
                )
                self._serializer = SchemaVersionedSerializer(self)
            except ImportError:
                self._serializer = False
        return self._serializer if self._serializer is not False else None

    def export_weights(self, out_dir: str = path_canon.canonicalize("data/weights/per_module")) -> int:
        if not os.path.isabs(out_dir):
            out_dir = str(PROJECT_ROOT / out_dir)
        serializer = self._ensure_serializer()
        if serializer:
            return serializer.export_weights(out_dir)

        os.makedirs(out_dir, exist_ok=True)
        count = 0

        for bid, bm in self._branches.items():
            if isinstance(bm.module, nn.Module):
                sd = bm.module.state_dict()
                np_weights = {k: v.cpu().numpy()
                              for k, v in sd.items()}
            elif hasattr(bm.module, "__dict__"):
                np_weights = {k: np.array(v) if not isinstance(v, np.ndarray) else v
                              for k, v in bm.module.__dict__.items()
                              if isinstance(v, (np.ndarray, int, float))}
            else:
                continue

            if not np_weights:
                continue
            path = os.path.join(out_dir, f"{bid}_v001.npz")
            np.savez_compressed(path, **np_weights)
            _log.info("权重导出: %s (%d 键, %.1f KB)",
                      path, len(np_weights),
                      os.path.getsize(path) / 1024)
            count += 1

        if self._trunk is not None and isinstance(self._trunk, nn.Module):
            trunk_path = os.path.join(out_dir, "trunk_core_v001.npz")
            sd = {k: v.cpu().numpy() for k, v in
                  self._trunk.state_dict().items()}
            np.savez_compressed(trunk_path, **sd)
            _log.info("主干权重导出: %s (%d 键, %.1f KB)",
                      trunk_path, len(sd),
                      os.path.getsize(trunk_path) / 1024)
            count += 1

        if self._merge_fc is not None:
            merge_path = os.path.join(out_dir, "merge_fc_v001.npz")
            sd = {k: v.cpu().numpy() for k, v in
                  self._merge_fc.state_dict().items()}
            np.savez_compressed(merge_path, **sd)
            count += 1

        return count

    def export_params(self, out_path: str = "data/params/trunk_params.json") -> dict:
        if not os.path.isabs(out_path):
            out_path = str(PROJECT_ROOT / out_path)
        serializer = self._ensure_serializer()
        if serializer:
            return serializer.export_params(out_path)

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        params = {
            "pipeline": "TiandaoTrunkPipeline",
            "lr": self._lr,
            "weight_decay": self._wd,
            "grad_clip": self._grad_clip,
            "merge_dim": self._merge_dim,
            "step": self._step,
            "epoch": self._epoch,
            "best_loss": self._best_loss,
            "branches": {
                bid: {"role": bm.role.name, "trainable": bm.trainable,
                      "lr_scale": bm.lr_scale, "loss_weight": bm.loss_weight}
                for bid, bm in self._branches.items()
            },
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(params, f, indent=2, ensure_ascii=False)
        return params

    def export_memories(self, out_path: str = path_canon.canonicalize("data/memory/trunk_memories.json")) -> dict:
        if not os.path.isabs(out_path):
            out_path = str(PROJECT_ROOT / out_path)
        serializer = self._ensure_serializer()
        if serializer:
            return serializer.export_memories(out_path)

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        memories = {
            "source": "TiandaoTrunkPipeline",
            "timestamp": __import__('time').time(),
            "steps": self._step,
            "best_loss": self._best_loss,
            "loss_history": self._history[-500:],
            "branch_activation_counts": {
                bid: sum(1 for e in self._history[-100:]
                         if e.get("branch_losses", {}).get(bid, 0) > 0)
                for bid in self._branches
            },
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(memories, f, indent=2, ensure_ascii=False)
        return memories

    def summary(self) -> str:
        lines = ["=" * 60, "TiandaoTrunkPipeline 状态", "=" * 60,
                 f"设备: {self.device} | 步骤: {self._step} | "  # type: ignore[attr-defined]
                 f"最佳损失: {self._best_loss:.6f}",
                 f"LR={self._lr:.6f} WD={self._wd} "
                 f"GC={self._grad_clip}",
                 ""]
        if self._branches:
            lines.append(f"分支 ({len(self._branches)}):")
            for bid, bm in self._branches.items():
                status = "✓" if bm.enabled else "✗"
                train = "T" if bm.trainable else "F"
                if isinstance(bm.module, nn.Module):
                    n_params = sum(p.numel() for p in bm.module.parameters())
                else:
                    n_params = 0
                lines.append(f"  [{status}{train}] {bid:<25} "
                             f"role={bm.role.name:<10} "
                             f"lr_scale={bm.lr_scale:.2f} "
                             f"params={n_params:,}")
        lines.append("")
        if self._optimizer:  # type: ignore[attr-defined]
            total_p = sum(sum(p.numel() for p in pg["params"])
                          for pg in self._optimizer.param_groups)  # type: ignore[attr-defined]
            lines.append(f"优化器: {len(self._optimizer.param_groups)} 组, "  # type: ignore[attr-defined]
                         f"{total_p:,} 参数")
        lines.append("=" * 60)
        return "\n".join(lines)

