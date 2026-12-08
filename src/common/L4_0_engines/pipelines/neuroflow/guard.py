# -*- coding: utf-8 -*-
"""NeuroGuard — 天眼神经守卫重导出

[2026-07-31 阶段6] 架构-品牌分离:
  从品牌层动态加载,不硬编码 systems.tianyan。
  品牌路径由 brand_config.yaml 的 MonitoringLayer 决定。
"""

import importlib
import logging

from common.L1_0_definitions.brand import get_c4_brand_path

logger = logging.getLogger(__name__)


def _load_neuro_guard():
    path = get_c4_brand_path("MonitoringLayer")
    if not path:
        logger.warning("MonitoringLayer brand_path 未配置")
        return None, None, None
    try:
        mod = importlib.import_module(f"{path}.neuro_guard")
        flow = getattr(mod, "FlowTrajectoryPoint", None)
        guard_result = getattr(mod, "GuardResult", None)
        guard = getattr(mod, "NeuroGuard", None)
        return flow, guard_result, guard
    except ImportError as e:
        logger.debug("_load_neuro_guard 执行失败: %s", e)
        logger.warning("MonitoringLayer neuro_guard not available at %s", path)
        return None, None, None


FlowTrajectoryPoint, GuardResult, NeuroGuard = _load_neuro_guard()

__all__ = [
    "FlowTrajectoryPoint",
    "GuardResult",
    "NeuroGuard",
]
