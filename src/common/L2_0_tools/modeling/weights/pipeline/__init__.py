# -*- coding: utf-8 -*-
"""
全脑权重管道（Phase A 基建，纯函数库，默认关零回归）

设计依据：docs/design/全脑权重管道实现设计.md（§3.1 meta 规范 / §3.2 区域签名 /
§3.4 加载决策矩阵）。

本包只提供纯函数工具：
  - meta:     脑区权重文件统一 meta 规范读写
  - signature:区域架构签名（结构维度 + 算法版本 + 键指纹）采集
  - decision: 失配决策矩阵（直接加载 / 需提纯映射 / 结构性失配→种子冷启动 / 老文件键级 L8）

接入加载链路由装配器（Phase B）完成；本包不产生运行期副作用、不加载权重。
"""
from __future__ import annotations

from .apply_wnpz import (
    build_aligned_state,
    inject_embedding_into,
    load_wnpz_plan,
    verdict_summary,
)
from .decision import decide_load, ACTIONS
from .legacy_extract import (
    char_to_vector_map,
    extract_char_embeddings,
)
from .meta import (
    WEIGHT_META_VERSION,
    build_weight_meta,
    key_fingerprint_of,
    normalize_meta,
)
from .refined import (
    coverage_against,
    load_refined_arrays,
    refined_keys,
    refined_manifest,
    refined_version,
)
from .settings import (
    load_weight_pipeline_config,
    pipeline_enabled,
    pipeline_enforce,
)
from .signature import (
    LANGUAGE_SIG_FIELDS,
    collect_region_signature,
)

__all__ = [
    "WEIGHT_META_VERSION",
    "build_weight_meta",
    "key_fingerprint_of",
    "normalize_meta",
    "collect_region_signature",
    "LANGUAGE_SIG_FIELDS",
    "decide_load",
    "ACTIONS",
    "load_wnpz_plan",
    "build_aligned_state",
    "inject_embedding_into",
    "verdict_summary",
    "extract_char_embeddings",
    "char_to_vector_map",
    "refined_manifest",
    "refined_version",
    "refined_keys",
    "load_refined_arrays",
    "coverage_against",
    "load_weight_pipeline_config",
    "pipeline_enabled",
    "pipeline_enforce",
]
