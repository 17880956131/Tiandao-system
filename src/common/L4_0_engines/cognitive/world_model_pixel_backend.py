# -*- coding: utf-8 -*-
"""像素世界模型后端适配器 — 接入WorldModelGateway

P325: 将像素级世界模型能力集成到原有世界模型体系中
- 作为中间层后端：认知矩阵 → 像素世界模型 → JEPA → KAN → 规则
- 8维认知状态 ↔ 潜在空间的适配层
- 配置驱动，默认关闭，启用时才加载
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger("tiandao.pixel_wm_backend")


class PixelWorldModelBackend:
    """像素世界模型后端适配器

    将像素级世界模型（图像空间）适配为世界模型网关的后端接口（8维状态空间）。
    通过投影层在8维认知状态和潜在空间之间双向映射。
    """

    def __init__(self, state_dim: int = 8, latent_dim: int = 256, config: Optional[Dict] = None):
        self.state_dim = state_dim
        self.latent_dim = latent_dim
        self.ok = False
        self._model = None
        self._state_to_latent = None
        self._latent_to_state = None

        try:
            import torch
            import torch.nn as nn

            # 状态→潜在空间投影
            self._state_to_latent = nn.Linear(state_dim, latent_dim)
            # 潜在空间→状态投影
            self._latent_to_state = nn.Linear(latent_dim, state_dim)

            # 加载像素世界模型
            from common.L4_0_engines.training.whole_brain.pixel_world_model import (
                PixelWorldModelComponent,
            )
            self._model = PixelWorldModelComponent(
                image_size=64,
                in_channels=3,
                latent_dim=latent_dim,
                hidden_dim=512,
            )

            self.ok = True
            logger.info(
                "像素世界模型后端初始化成功: state_dim=%d, latent_dim=%d",
                state_dim, latent_dim
            )
        except Exception as e:
            logger.warning("像素世界模型后端初始化失败: %s", e)
            self.ok = False

    def predict_next(self, current_state: np.ndarray, action: Any = None) -> Optional[np.ndarray]:
        """预测下一状态（适配8维状态接口）"""
        if not self.ok or self._model is None:
            return None

        try:
            import torch

            # 1. 8维状态 → 潜在空间
            state_tensor = torch.from_numpy(np.asarray(current_state, dtype=np.float32))
            if state_tensor.ndim == 1:
                state_tensor = state_tensor.unsqueeze(0)
            # [P608] 装配期权重可能被放到 XPU，输入默认 CPU → 对齐权重设备，输出再回 CPU
            state_tensor = state_tensor.to(self._state_to_latent.weight.device)

            with torch.no_grad():
                latent = self._state_to_latent(state_tensor)

                # 2. 像素世界模型预测下一潜在状态
                # 简化：用当前潜在状态做一步预测
                next_latent = self._model.temporal_predictor(
                    latent, torch.zeros_like(latent)
                )

                # 3. 潜在空间 → 8维状态
                next_state_tensor = self._latent_to_state(next_latent)
                next_state = next_state_tensor.squeeze(0).cpu().numpy()

            return next_state.astype(np.float32)
        except Exception as e:
            logger.debug("像素世界模型预测失败: %s", e)
            return None

    def imagine_image(self, num_samples: int = 1) -> Optional[np.ndarray]:
        """想象生成图像（像素级，网关外使用）"""
        if not self.ok or self._model is None:
            return None

        try:
            with torch.no_grad():
                images = self._model.imagine(num_samples=num_samples)
            return images.numpy()
        except Exception as e:
            logger.debug("像素世界模型想象失败: %s", e)
            return None


def build_pixel_wm_backend(config: Optional[Dict] = None) -> Optional[PixelWorldModelBackend]:
    """构建像素世界模型后端（配置驱动）"""
    cfg = config or {}
    pw_cfg = cfg.get("pixel_world_backend", {})

    if not pw_cfg.get("enabled", False):
        return None

    try:
        state_dim = int(pw_cfg.get("state_dim", 8))
        latent_dim = int(pw_cfg.get("latent_dim", 256))
        backend = PixelWorldModelBackend(state_dim=state_dim, latent_dim=latent_dim, config=cfg)
        return backend if backend.ok else None
    except Exception as e:
        logger.warning("像素世界模型后端构建失败: %s", e)
        return None


__all__ = [
    "PixelWorldModelBackend",
    "build_pixel_wm_backend",
]
