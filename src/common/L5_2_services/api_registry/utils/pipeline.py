# -*- coding: utf-8 -*-
"""API Registry 管线与全局函数"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import os
import time
from typing import Any, Dict, Optional

from ..knowledge.knowledge import APIKnowledgeBase
from .parser import APIMarkdownParser, APIFormatValidator
from ..registry.checker import URLChecker

# ── 顶层容错导入 (原函数内延迟导入, 经查无循环依赖, 移至顶层) ──
try:
    from common.L1_0_definitions.constants.path_constants import resolve as _resolve
except Exception as e:
    _resolve = None  # type: ignore[assignment]
    logging.getLogger(__name__).debug("path_constants.resolve 不可用: %s", e)


# ═══════════════════════════════════════════════════════
# 5. 完整管线 — 解析→校验→检测→导出→索引
# ═══════════════════════════════════════════════════════
from common.L5_2_services.api.integration.api_registry import APIKnowledgePipeline


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_pipeline: Optional[APIKnowledgePipeline] = None
_default_kb: Optional[APIKnowledgeBase] = None


def get_api_kb() -> APIKnowledgeBase:
    """获取API知识库 (惰性加载JSON缓存)"""
    global _default_kb
    if _default_kb is None:
        _default_kb = APIKnowledgeBase()
        json_path = _find_registry_json()
        if os.path.exists(json_path):
            _default_kb.load_json(json_path)
        else:
            # 回退: 直接解析README
            pipeline = APIKnowledgePipeline()
            entries = pipeline.parser.parse_file(pipeline._readme_path)
            _default_kb = APIKnowledgeBase(entries)
    return _default_kb


def _find_registry_json() -> str:
    from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
    return str(PROJECT_ROOT / "data" / "external" / "api_registry.json")
