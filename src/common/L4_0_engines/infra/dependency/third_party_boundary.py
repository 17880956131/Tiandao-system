# -*- coding: utf-8 -*-
"""[P1052-隔离] 第三方模型统一边界（主开关，默认关闭）。

目的：让自研全脑在装配/训练/验证主链路默认不加载、不调用任何第三方模型
（DeepSeek/Qwen gguf、外部 API、TTS/ASR 外部库、第三方合成语料等），
同时保留将来通过单一开关重新接入的接口；第三方文件本身不删、不移动。

主开关（默认关闭，零第三方）：
  环境变量 TIANDAO_ALLOW_THIRD_PARTY=1/true/yes/on 时才允许第三方组件注册/加载。

本模块只依赖标准库，避免引入重导入链，可在任意装配/路由处安全导入。
"""
from __future__ import annotations

import logging
import os
from typing import Optional

logger = logging.getLogger("third_party_boundary")

_ENV = "TIANDAO_ALLOW_THIRD_PARTY"
_TRUTHY = {"1", "true", "yes", "on"}

# 测试/运行期可在进程内显式覆盖（None=跟随环境变量）
_override: Optional[bool] = None


def third_party_allowed() -> bool:
    """第三方模型是否被允许进入主链路（默认 False）。"""
    if _override is not None:
        return _override
    raw = os.environ.get(_ENV, "")
    return raw.strip().lower() in _TRUTHY


def set_third_party_allowed(allowed: Optional[bool]) -> None:
    """进程内显式设置主开关；传 None 恢复为跟随环境变量。"""
    global _override
    _override = allowed


def gate_third_party(name: str) -> bool:
    """对单个第三方组件做门禁。

    返回 True 表示允许加载；False 表示被隔离（已记日志，调用方应跳过/降级）。
    """
    if third_party_allowed():
        return True
    logger.info("第三方组件默认隔离，跳过: %s（设置 %s=1 可重新接入）", name, _ENV)
    return False


__all__ = [
    "third_party_allowed",
    "set_third_party_allowed",
    "gate_third_party",
]
