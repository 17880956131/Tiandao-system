# -*- coding: utf-8 -*-
"""参数提纯流水线 — 类型定义（L1 定义层）

从 L4_0_engines.infra.refine.pipeline 下沉的纯数据类型，包含：
  - RefineConfig: 精炼配置
  - RefineReport: 精炼报告
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from typing import Any  # p1-cleanup auto

from dataclasses import dataclass, field
from typing import List


@dataclass
class RefineConfig:
    prune_threshold: float = 0.005
    prune_percentile: float = 5.0
    quant_bits: int = 16
    target_size_mb: int = 200
    max_chunk_mb: int = 500
    compress_level: int = 6
    primary_dirs: List[str] = field(default_factory=lambda: [
        "data/weights", "data/weights/current"])
    refined_dir: str = path_canon.canonicalize("data/weights/refined")
    shard_dir: str = path_canon.canonicalize("data/weights/shards")
    keep_raw_after_refine: 'Any' = None
    output_dir: 'Any' = None
    source_dirs: 'Any' = None
    version_file: 'Any' = None
    zstd_level: 'Any' = None


@dataclass
class RefineReport:
    status: str = "pending"
    source_files: int = 0
    source_size_mb: float = 0.0
    refined_size_mb: float = 0.0
    reduction_pct: float = 0.0
    phases: List[dict] = field(default_factory=list)
    elapsed_s: float = 0.0
    timestamp: str = ""


# 域前缀别名 — 消除与 training/refinery_types 的命名歧义
InfraRefineConfig = RefineConfig

