# -*- coding: utf-8 -*-
"""
ConfigLoadingMixin — 配置加载 Mixin
==================================

负责配置加载和默认配置的方法。

包含的方法：
- load_config(): 加载系统配置
- _default_config(): 默认配置

创建时间：2026-09-18
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class ConfigLoadingMixin:
    """配置加载 Mixin"""

    def load_config(self, config_path: Optional[str] = None) -> Dict[str, Any]:
        """加载系统配置

        Args:
            config_path: 配置文件路径

        Returns:
            config: 配置字典
        """
        import yaml

        from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

        if config_path is None:
            config_path = PROJECT_ROOT / "configs" / "system.yaml"

        if Path(config_path).exists():
            with open(config_path, "r", encoding="utf-8") as f:
                self.config = yaml.safe_load(f) or {}
            logger.info("配置加载: %s", config_path)
        else:
            logger.warning("配置文件不存在，使用默认配置: %s", config_path)
            self.config = self._default_config()

        return self.config

    def _default_config(self) -> Dict[str, Any]:
        """默认配置"""
        return {
            "model": {
                "state_dim": 256,
                "vision_latent_dim": 64,
                "image_size": 64,
                "latent_channels": 16,
                "latent_spatial_size": 8,
                "flow_steps": 10,
                "distill_steps": 4,
                "target_resolution": 128,
            },
            "training": {
                "learning_rate": 1e-3,
                "max_grad_norm": 1.0,
                "batch_size": 2,
            },
            "sensors": {
                "camera_enabled": True,
                "microphone_enabled": True,
                "speaker_enabled": True,
                "camera_backend": "DSHOW",
            },
            "system": {
                "device": "auto",
                "log_level": "INFO",
            },
        }
