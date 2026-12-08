# -*- coding: utf-8 -*-
"""兼容重定向 — MODEL_DESKTOP 配置

[2026-07-31 阶段6] 架构-品牌分离:
  MODEL_DESKTOP 从品牌层动态加载,不硬编码 systems.tianshu。
  品牌路径由 brand_config.yaml 的 KnowledgeEngine 决定。
"""
import importlib
import logging

from common.L1_0_definitions.brand import get_c4_brand_path

logger = logging.getLogger(__name__)

try:
    path = get_c4_brand_path("KnowledgeEngine")
    if path:
        mod = importlib.import_module(f"{path}.config")
        MODEL_DESKTOP = getattr(mod, "MODEL_DESKTOP", {})
    else:
        MODEL_DESKTOP = {}
except ImportError as e:
    logger.debug("desktop 执行失败: %s", e)
    MODEL_DESKTOP = {}
