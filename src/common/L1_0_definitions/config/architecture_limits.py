# -*- coding: utf-8 -*-
"""
架构上限统一配置读取 — Phase 10-补丁12 P0-2

用户方向（2026-08-03）：自组装模型跟随第三方权重语言模型架构变化（词表/维度/层数），
上限由配置驱动而非硬编码，内存预算兜底。

配置：configs/systems/architecture/architecture_limits.yaml
  - max_d_model:   维度上限（Qwen2.5/3 全系列 d_model ≤1024）
  - max_vocab_cpu: 无 GPU 词表上限（原硬编码 50000 → 200000，覆盖 Qwen2.5/3 的 151936）
  - max_vocab_gpu: GPU 词表上限（300000，覆盖 Qwen3.5 的 248320）
  - max_layers:    层数上限（默认 6，对齐 L23 硬约束 n_layers≤6）
  - max_loop_depth: 循环深度上限（P289-②，同权重循环次数，防过拟合+内存兜底）

L8 降级：配置读取失败 → 用安全缺省（1024/200000/300000/6），不 crash。
"""
from __future__ import annotations

import logging
import os
from typing import Dict

import yaml

logger = logging.getLogger("architecture_limits")

# P327: 通过配置路由加载，不再硬编码路径
_DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))),
    "configs", "architecture_limits.yaml",
)

# 尝试用路由查询
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _routed = _get_cfg("architecture_limits", required=False)
    if _routed:
        _CONFIG_PATH = _routed
    else:
        _CONFIG_PATH = _DEFAULT_CONFIG_PATH
except Exception:
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH

_DEFAULTS = {
    "max_d_model": 1024,
    "max_vocab_cpu": 200000,
    "max_vocab_gpu": 300000,
    "max_layers": 6,
    "max_kv_len": 2048,
    "max_loop_depth": 4,
}

_CACHE: Dict[str, int] = {}


def get_limits() -> Dict[str, int]:
    """架构上限（配置驱动；L8 失败回退安全缺省）"""
    if _CACHE:
        return _CACHE
    limits = dict(_DEFAULTS)
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            cfg = data.get("architecture_limits", {}) or {}
            for k in limits:
                v = cfg.get(k)
                if v is not None:
                    limits[k] = max(1, int(v))
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("架构上限配置读取失败（用安全缺省）: %s", e)
    _CACHE.update(limits)
    return _CACHE


__all__ = ["get_limits"]
