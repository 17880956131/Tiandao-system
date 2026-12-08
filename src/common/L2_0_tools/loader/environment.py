# -*- coding: utf-8 -*-
"""环境配置加载器 — 多环境 profile 解析入口 (L2 工具层)

复用 ConfigStack 叠加语义:
    最终配置 = base.yaml  +  <env>.yaml (深度覆盖)

环境选择优先级:
    1. 显式传参 load_environment(env="production")
    2. 环境变量 TIANDAO_ENV
    3. base.yaml 的 _meta.default_env (development)

用法:
    from common.L2_0_tools.loader.environment import load_environment

    cfg = load_environment()              # 按 TIANDAO_ENV
    cfg = load_environment("production")  # 显式指定
    print(cfg["runtime"]["log_level"])
"""

from __future__ import annotations

import os
from common.L1_0_definitions.brand import get_env_var
from typing import Any, Dict, Optional

_ENV_DIR = os.path.join("configs", "environment")
_VALID_ENVS = ("development", "staging", "production")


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


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if (key in result and isinstance(result[key], dict)
                and isinstance(value, dict)):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def resolve_env(env: Optional[str] = None) -> str:
    if env is None:
        env = get_env_var("ENV", "").strip()
    if not env:
        base = _load_yaml(os.path.join(_ENV_DIR, "base.yaml"))
        env = base.get("_meta", {}).get("default_env", "development")
    if env not in _VALID_ENVS:
        env = "development"
    return env


def load_environment(env: Optional[str] = None,
                     config_dir: Optional[str] = None) -> Dict[str, Any]:
    env_dir = config_dir or _ENV_DIR
    resolved = resolve_env(env)

    base = _load_yaml(os.path.join(env_dir, "base.yaml"))
    override = _load_yaml(os.path.join(env_dir, f"{resolved}.yaml"))

    merged = _deep_merge(base, override)
    merged.setdefault("_meta", {})["resolved_env"] = resolved
    return merged


def get_active_env() -> str:
    return resolve_env(None)
