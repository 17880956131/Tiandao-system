# -*- coding: utf-8 -*-
"""策略配置加载器 — 容错策略解析入口 (L2 工具层)

统一加载 configs/policy/ 下的三类运行时治理策略:
    - fallback.yaml        降级链
    - circuit_breaker.yaml 熔断阈值
    - rate_limit.yaml      限流

用法:
    from common.L2_0_tools.loader.policy import (
        load_fallback_policies, load_circuit_breakers, load_rate_limits,
    )

    fallbacks = load_fallback_policies()
    cb = get_circuit_breaker("web_fetch")
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

_POLICY_DIR = os.path.join("configs", "policy")


def _load_yaml(path: str) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError:
        return {}
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def load_fallback_policies(config_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    d = config_dir or _POLICY_DIR
    return _load_yaml(os.path.join(d, "fallback.yaml")).get("fallbacks", [])


def load_circuit_breakers(config_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    d = config_dir or _POLICY_DIR
    return _load_yaml(os.path.join(d, "circuit_breaker.yaml")).get(
        "circuit_breakers", [])


def load_rate_limits(config_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    d = config_dir or _POLICY_DIR
    return _load_yaml(os.path.join(d, "rate_limit.yaml")).get("rate_limits", [])


def get_fallback(name: str) -> Optional[Dict[str, Any]]:
    for p in load_fallback_policies():
        if p.get("name") == name:
            return p
    return None


def get_circuit_breaker(target: str) -> Optional[Dict[str, Any]]:
    for cb in load_circuit_breakers():
        if cb.get("target") == target:
            return cb
    return None


def get_rate_limit(target: str) -> Optional[Dict[str, Any]]:
    for rl in load_rate_limits():
        if rl.get("target") == target:
            return rl
    return None
