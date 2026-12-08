# -*- coding: utf-8 -*-
"""全脑权重管道配置读取（设计 §3.8，默认关零回归）。

配置文件：configs/common/weights/weight_pipeline.yaml（物理分离）。
运行时由装配器加载端读取，与 brain_assembler/weight_registry 等联动使用。

约定：
  enabled: false → 现态基线，不做任何干预
  enabled: true  → 统一决策钩子记账（决策进日志/报告），不改加载
  enforce: true  → cold_start 决策阻止该组件注入（逐脑区试点后再开）
"""
from __future__ import annotations

import os
from typing import Any, Dict

_DEFAULT_CFG: Dict[str, Any] = {
    "enabled": False,
    "meta_version": 1,
    "enforce": False,
    "brain_regions": {},
}


import logging
_logger = logging.getLogger(__name__)

from common.L1_0_definitions.strict_init import handle_init_error
def _project_root() -> str:
    # settings.py 位于 src/common/L2_0_tools/modeling/weights/pipeline/ →
    # 上溯 7 级（file+6 目录）到项目根
    _p = os.path.abspath(__file__)
    for _ in range(7):
        _p = os.path.dirname(_p)
    return _p


def load_weight_pipeline_config(path: str = "") -> Dict[str, Any]:
    """读取配置；缺失/异常 → 返回默认（enabled=false 零回归）。L8 不抛。"""
    # P327: 通过配置路由加载，不再硬编码路径
    if path:
        cfg_path = path
    else:
        cfg_path = os.path.join(_project_root(), "configs", "weights", "weight_pipeline.yaml")  # 降级用当前路径
        try:
            from common.L3_0_base.config.config_router import get_config_path
            routed = get_config_path("weight_pipeline", required=False)
            if routed:
                cfg_path = routed
        except Exception as e:  # noqa: BLE001
            handle_init_error("weight_pipeline_router", e, logger=_logger)
            _logger.warning("load_weight_pipeline_config 操作失败: %s", e)
    try:
        if os.path.exists(cfg_path):
            import yaml
            with open(cfg_path, "r", encoding="utf-8") as _f:
                raw = yaml.safe_load(_f) or {}
            out = dict(_DEFAULT_CFG)
            for key in _DEFAULT_CFG:
                if key in raw:
                    out[key] = raw[key]
            return out
    except Exception as e:  # noqa: BLE001
        handle_init_error("weight_pipeline_yaml", e, logger=_logger)
        _logger.warning("load_weight_pipeline_config 操作失败: %s", e)
    return dict(_DEFAULT_CFG)


def pipeline_enabled(cfg: Dict[str, Any]) -> bool:
    try:
        return bool(cfg.get("enabled", False))
    except Exception:  # noqa: BLE001
        return False


def pipeline_enforce(cfg: Dict[str, Any]) -> bool:
    try:
        return bool(cfg.get("enforce", False))
    except Exception:  # noqa: BLE001
        return False
