# -*- coding: utf-8 -*-
"""世界模型配置加载器 — re-export (L2 实现)

正本在 common.L2_0_tools.world.model.config_loader。
"""

from common.L2_0_tools.world.model.config_loader import (
    load_world_model_config,
    get_optical_flow_config,
)

__all__ = ["load_world_model_config", "get_optical_flow_config"]
