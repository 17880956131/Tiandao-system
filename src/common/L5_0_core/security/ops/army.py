# -*- coding: utf-8 -*-
"""安全子系统 - 天兵执行代理模块

[2026-07-31 阶段6] 架构-品牌分离修复
- 原: 硬编码 from systems.tianbing.arm import TianbingAgent/TianbingArmy (断链+违规)
- 新: 通过 brand_resolver 中性名查询 + 延迟导入,底层不依赖品牌层包名
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import importlib
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from common.L1_0_definitions.brand import get_c4_brand_path, get_logger

logger = get_logger("security_ops.army")


def _load_tianbing_classes() -> tuple:
    """延迟加载天兵执行代理类

    通过 brand_resolver 查询 ExecutionAgency (天兵) 的品牌层包路径,
    动态导入并返回 TianbingAgent, TianbingArmy 类。

    Returns:
        (TianbingAgent, TianbingArmy) 元组;加载失败返回 (None, None)
    """
    path = get_c4_brand_path("ExecutionAgency")
    if not path:
        logger.warning("ExecutionAgency brand_path 未配置")
        return None, None
    try:
        mod = importlib.import_module(f"{path}.army")
        agent_cls = getattr(mod, "TianbingAgent", None)
        army_cls = getattr(mod, "TianbingArmy", None)
        if agent_cls is None or army_cls is None:
            logger.warning("TianbingAgent/TianbingArmy not found at %s.army", path)
            return None, None
        return agent_cls, army_cls
    except ImportError:
        logger.warning("ExecutionAgency modules not available at %s", path)
        return None, None
    except Exception as e:
        logger.warning("ExecutionAgency modules init failed: %s", e)
        return None, None


def get_tianbing_agent_cls():
    """获取 TianbingAgent 类 (延迟加载)"""
    agent_cls, _ = _load_tianbing_classes()
    return agent_cls


def get_tianbing_army_cls():
    """获取 TianbingArmy 类 (延迟加载)"""
    _, army_cls = _load_tianbing_classes()
    return army_cls


__all__ = [
    "get_tianbing_agent_cls",
    "get_tianbing_army_cls",
]
