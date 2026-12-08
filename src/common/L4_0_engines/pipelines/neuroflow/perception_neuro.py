# -*- coding: utf-8 -*-
"""NeuroTianwang / NeuroVisualState — 感知网关神经模块重导出（感知/天网网关）

[2026-07-31 阶段6] 架构-品牌分离:
  从品牌层动态加载,不硬编码品牌路径。
  品牌路径由 brand_config.yaml 的 PerceptionGateway 决定。
"""

import importlib
import logging

from common.L1_0_definitions.brand import get_c4_brand_path

logger = logging.getLogger(__name__)


def _load_perception_neuro():
    path = get_c4_brand_path("PerceptionGateway")
    if not path:
        logger.warning("PerceptionGateway brand_path 未配置")
        return None, None
    try:
        mod = importlib.import_module(f"{path}.neuro")
        tianwang = getattr(mod, "NeuroTianwang", None)
        visual_state = getattr(mod, "NeuroVisualState", None)
        return tianwang, visual_state
    except ImportError as e:
        logger.debug("_load_perception_neuro 执行失败: %s", e)
        logger.warning("PerceptionGateway neuro not available at %s", path)
        return None, None


NeuroTianwang, NeuroVisualState = _load_perception_neuro()

__all__ = ["NeuroTianwang", "NeuroVisualState"]
