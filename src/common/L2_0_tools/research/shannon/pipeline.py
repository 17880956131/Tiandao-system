# -*- coding: utf-8 -*-
from __future__ import annotations
"""Shannon 认知管道 — 薄壳转发 (P576 dup组D2 归并)

归并记录:
  - 原硬编码 11-agent 实现已与 L4 配置驱动版 (common.L4_0_engines.research.shannon.pipeline)
    合流: L4 版从 configs/model/wiring/shannon_pipeline.yaml 加载, agent 列表与原硬编码一致。
  - 本文件保留为兼容入口, re-export L4 真源, 供 wiring_index.yaml 既有引用方解析。
  - 2026-10-10 P576 D2 归并: 真源 = common_L4_0_engines_research_shannon_pipeline。
"""

# L2→L4 反向依赖容错（与原文件策略一致：L4 不可用时降级为 None）
try:
    from common.L4_0_engines.research.shannon.pipeline import (
        create_whole_brain_cognitive_pipeline,
        get_shannon_engine,
        create_tiandao_cognitive_pipeline,
    )
except Exception:  # pragma: no cover - L4 引擎不可用时降级
    create_whole_brain_cognitive_pipeline = None  # type: ignore
    get_shannon_engine = None  # type: ignore
    create_tiandao_cognitive_pipeline = None  # type: ignore

__all__ = [
    "create_whole_brain_cognitive_pipeline",
    "get_shannon_engine",
    "create_tiandao_cognitive_pipeline",
]
