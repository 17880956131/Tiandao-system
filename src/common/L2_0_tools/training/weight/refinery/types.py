# -*- coding: utf-8 -*-
"""权重精炼类型定义 — re-export 桥接
纯类型已下沉到 L1_0_definitions.types.training.refinery_types。
scan_raw_weights 为纯函数，保留 L2。
本文件保留向后兼容，禁止添加新逻辑。
"""
from common.L1_0_definitions.types.training.refinery_types import (
    RefineConfig,
    TriggerDecision,
)

def scan_raw_weights(source_dirs, project_root="."):
    """扫描原始权重文件（保留 L2 实现）"""
    from pathlib import Path
    scanned = {}
    root = Path(project_root)
    for src in source_dirs:
        src_path = root / src
        if not src_path.exists():
            continue
        for fpath in sorted(src_path.rglob("*.npy")):
            if "refined" in str(fpath):
                continue
            rel = str(fpath.relative_to(root))
            name = fpath.stem
            if name.endswith("_meta") or name.startswith("."):
                continue
            scanned[name] = rel
    return scanned


__all__ = ["RefineConfig", "TriggerDecision", "scan_raw_weights"]