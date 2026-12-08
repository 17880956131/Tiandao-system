# -*- coding: utf-8 -*-
"""ConfigLoaderMixin — yaml 配置加载（共享层）

从 WholeBrainTrainingEngine 下沉（2026-09-18），通用 yaml 配置加载工具，
其他组件/系统也可继承使用。

提供：
- _load_yaml_config：加载 unified_training.yaml 完整配置 dict
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class ConfigLoaderMixin:
    """yaml 配置加载 Mixin（共享层）

    用法：任何需要加载 unified_training.yaml 配置的组件继承本 Mixin。
    依赖主类持有 _config_path 实例属性。
    """

    def _load_yaml_config(self) -> Optional[Dict[str, Any]]:
        """加载 unified_training.yaml 完整配置 dict（优先显式 _config_path，否则走
        config_router 统一路由，不硬编码候选路径；L8：不可用返回 None）。"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
        except Exception:
            return None

        # 保留调用方显式指定路径的能力
        explicit = getattr(self, "_config_path", None)
        if explicit is not None:
            try:
                import yaml
                with open(str(explicit), "r", encoding="utf-8") as f:
                    return yaml.safe_load(f) or {}
            except Exception as e:
                logger.warning("_load_yaml_config 操作失败: %s", e)

        # 默认走 config_router 统一路由（services/training/unified/unified_training.yaml）
        try:
            cfg = load_yaml_config(
                "services_training_unified_unified_training", required=False)
            return cfg if isinstance(cfg, dict) else None
        except Exception:
            return None
