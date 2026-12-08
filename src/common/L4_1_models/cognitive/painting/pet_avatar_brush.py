# -*- coding: utf-8 -*-
"""桌宠形象笔触优化 — [P453] 流程一（训练侧桌宠形象优化闭环）

背景：
  桌宠形象工程（client/desktop-pet/assets/pet_idle.png 等）为静态形象资产，
  缺「可微生成、随训练自演化」能力。本组件把桌宠形象目标图接入统一训练：
  内部持有 DifferentiableBrushRenderer，用可微笔触逼近桌宠形象图，
  学习桌宠形象的可微笔触表达，形象随训练自演化、可换皮（换渲染目标）。

设计约束（P145/P371/P373/P363）：
  - 不建独立模块：本组件走 module_registry + quick_reference + unified_training 配置驱动；
  - 复用 diff_brush 可微渲染，不重复实现笔触渲染；
  - 数据路径走 path_canon.canonicalize()（P382）；
  - 无目标图/不可用 → 零 loss 降级（L8），不破坏统一训练图。
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base import BaseModule
from common.L3_0_base.base.trainer.trainable_component import (
    BaseTrainableComponent,
    TrainStepResult,
)

logger = logging.getLogger("PetAvatarBrushOptimizer")


class PetAvatarBrushOptimizer(BaseTrainableComponent, BaseModule):
    """桌宠形象笔触优化 — 可微画笔逼近桌宠形象图（P453 流程一）"""

    def __init__(
        self,
        target_image_path: Optional[str] = None,
        canvas_size: tuple = (64, 64),
        n_strokes: int = 48,
        sample_points: int = 16,
        enabled: bool = True,
        **kwargs,
    ):
        BaseTrainableComponent.__init__(self)
        BaseModule.__init__(self, name="PetAvatarBrushOptimizer", **kwargs)

        self.enabled = bool(enabled)
        self.canvas_size = tuple(canvas_size)
        self.n_strokes = int(n_strokes)

        # 桌宠形象目标图（静态，仅笔触参数可训练）
        self.target: Optional[torch.Tensor] = None
        if target_image_path:
            self.target = self._load_target(target_image_path, self.canvas_size)

        # 内部可微画笔渲染器（复用 diff_brush，不重复实现）
        from common.L4_1_models.cognitive.painting.diff_brush import (
            DifferentiableBrushRenderer,
        )
        self.brush = DifferentiableBrushRenderer(
            canvas_size=self.canvas_size,
            n_strokes=self.n_strokes,
            sample_points=int(sample_points),
        )

    # ---- P373 标准接口 ----
    def get_component_name(self) -> str:
        return "pet_avatar_brush"

    def is_trainable(self) -> bool:
        return True

    def get_train_config(self):
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(),
            enabled=self.enabled,
            learning_rate=1e-3,
            weight_decay=1e-5,
            freeze=False,
            max_grad_norm=1.0,
        )

    def get_trainable_params(self):
        return list(self.brush.parameters())

    # ---- 桌宠形象目标加载 ----
    def _load_target(
        self, image_path: str, size: tuple
    ) -> Optional[torch.Tensor]:
        """加载桌宠形象图 → resize → (1,3,H,W) 浮点张量。L8：不可用 → None。"""
        try:
            from PIL import Image
            p = self._resolve_path(image_path)
            if not p or not os.path.exists(p):
                logger.warning("桌宠形象目标图不存在（用 None 降级）: %s", image_path)
                return None
            im = Image.open(p).convert("RGB").resize((size[1], size[0]),
                                                     Image.LANCZOS)
            arr = torch.as_tensor(
                bytearray(im.tobytes()), dtype=torch.uint8
            ).view(1, size[0], size[1], 3).permute(0, 3, 1, 2).float() / 255.0
            return arr
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("桌宠形象目标图加载失败（降级）: %s", str(e)[:120])
            return None

    def _resolve_path(self, image_path: str) -> Optional[str]:
        """数据路径走 path_canon（P382）；不可用则保留原相对路径。"""
        try:
            from common.L5_0_core.path_canon import path_canon
            return path_canon.canonicalize(image_path)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_resolve_path 执行失败: %s", e)
            return image_path

    # ---- 统一训练 ----
    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        if not self.enabled or self.target is None:
            # 零 loss 降级（有 grad_fn，不破坏统一图）
            loss = self.brush.pos_params.sum() * 0.0
            return TrainStepResult(loss=loss,
                                   metrics={"pet_avatar_brush_loss": 0.0})

        dev = self.brush.pos_params.device
        target = self.target.to(dev)
        canvas = self.brush()  # (1,3,H,W)
        loss = F.mse_loss(canvas, target)
        return TrainStepResult(
            loss=loss,
            metrics={"pet_avatar_brush_loss": float(loss.item())},
        )


__all__ = ["PetAvatarBrushOptimizer"]
