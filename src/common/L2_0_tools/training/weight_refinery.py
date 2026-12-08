# -*- coding: utf-8 -*-
"""WeightRefinery — 权重参数后处理精炼管线 (re-export 壳)

职责:
  - 聚合导出所有子模块符号
  - 提供 CLI 入口

使用:
  python -m tiandao.L5_0_core.weight_refinery --source data/weights
  python -m tiandao.L5_0_core.weight_refinery --source data/weights --target 200
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
import os
from pathlib import Path
from typing import List

import numpy as np

# ── 子模块 re-export ────────────────────────────────────────────────────────
from common.L2_0_tools.training.weight.refinery.types import (
    RefineConfig,
    TriggerDecision,
    scan_raw_weights,
)
from common.L2_0_tools.training.weight.refinery.types import scan_raw_weights
from common.L2_0_tools.modeling.weights.refinery.core import (
    prune_weights,
    quantize_weights,
    save_refined,
    run_refinery,
    incremental_refine,
)
from common.L2_0_tools.modeling.weights.refinery.io import (
    load_refined_weights,
    has_refined_version,
    get_refined_version,
    should_run_by_cron,
    is_system_idle,
    should_run_by_backlog,
    is_duplicate_version,
    should_trigger_refine,
    smart_snapshot_hash,
)

logger = logging.getLogger("WeightRefinery")

__all__ = [
    # types
    "RefineConfig",
    "TriggerDecision",
    "scan_raw_weights",
    # core
    "prune_weights",
    "quantize_weights",
    "save_refined",
    "run_refinery",
    "incremental_refine",
    # io
    "load_refined_weights",
    "has_refined_version",
    "get_refined_version",
    "should_run_by_cron",
    "is_system_idle",
    "should_run_by_backlog",
    "is_duplicate_version",
    "should_trigger_refine",
    "smart_snapshot_hash",
]


# ==========================================================================
# CLI
# ==========================================================================

def _cli():
    import argparse
    p = argparse.ArgumentParser(description="权重精炼 — 500MB→200MB")
    p.add_argument("--source", nargs="+", default=[path_canon.canonicalize("data/weights"), path_canon.canonicalize("data/weights/current")])
    p.add_argument("--target", type=int, default=200, help="目标大小 (MB), 默认200")
    p.add_argument("--quant", type=int, default=16, choices=[16, 8], help="量化位数")
    p.add_argument("--prune", type=float, default=0.005, help="剪枝阈值")
    p.add_argument("--root", default=".")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

    if args.dry_run:
        import json
        scanned = scan_raw_weights(args.source, args.root)
        size = sum(np.load(Path(args.root) / r).nbytes
                    for r in scanned.values()) / 1e6
        print(json.dumps({"files": len(scanned), "total_mb": round(size, 2)},
                         indent=2))
        return

    cfg = RefineConfig(
        source_dirs=list(args.source),
        target_size_mb=args.target,
        quant_bits=args.quant,
        prune_threshold=args.prune,
    )
    report = run_refinery(cfg, args.root)

    if args.json:
        import json
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _cli()

