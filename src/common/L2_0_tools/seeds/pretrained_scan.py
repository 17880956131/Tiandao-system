# -*- coding: utf-8 -*-
"""
预训练模型扫描与注册 — 从 pretrained_inject.py 拆分 (P37)
"""
from __future__ import annotations
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from common.L2_0_tools.seeds.pretrained_inject import (
    detect_gguf_quant_format,
    evaluate_model_compatibility,
    calculate_max_models,
)

_logger = logging.getLogger("PretrainedScan")


def scan_pretrained_models(search_paths: List[str],
                           model: Any = None,
                           sort_by_match: bool = True,
                           max_models: int = None,
                           ram_mb: int = None) -> List[Dict[str, Any]]:
    """扫描搜索路径，自动发现可用的预训练模型

    如果提供了 model 参数，将按架构匹配度从高到低排序。
    超过 max_models 数量的模型会被截断（按匹配度/大小排序。

    Args:
        search_paths: 搜索路径列表
        model: 目标模型实例（用于匹配度排序）
        sort_by_match: 是否按匹配度排序
        max_models: 最大返回数量，None 时根据 RAM 自动计算
        ram_mb: 可用内存 MB，None 时自动检测

    返回发现的模型列表，每个模型包含: path, format, quant_format, size_mb, match_score
    """
    discovered = []

    for sp in search_paths:
        p = Path(sp)
        if not p.exists():
            continue

        if p.is_file():
            fmt = None
            qf = None
            if p.suffix == ".gguf":
                fmt = "gguf"
                qf = detect_gguf_quant_format(str(p))
            elif p.suffix in (".pt", ".pth"):
                fmt = "pytorch"
                qf = None
            elif p.suffix == ".safetensors":
                fmt = "safetensors"
                qf = None
            else:
                continue

            discovered.append({
                "path": str(p),
                "name": p.stem,
                "format": fmt,
                "quant_format": qf,
                "size_mb": round(p.stat().st_size / 1024 / 1024, 1),
                "match_score": 0.0,
            })

        elif p.is_dir():
            for f in sorted(p.glob("*.safetensors")):
                discovered.append({
                    "path": str(f),
                    "name": f.stem,
                    "format": "safetensors",
                    "quant_format": None,
                    "size_mb": round(f.stat().st_size / 1024 / 1024, 1),
                    "match_score": 0.0,
                })

            for f in sorted(p.glob("*.gguf")):
                qf = detect_gguf_quant_format(str(f))
                discovered.append({
                    "path": str(f),
                    "name": f.stem,
                    "format": "gguf",
                    "quant_format": qf,
                    "size_mb": round(f.stat().st_size / 1024 / 1024, 1),
                    "match_score": 0.0,
                })

            for f in sorted(p.glob("*.pt")):
                discovered.append({
                    "path": str(f),
                    "name": f.stem,
                    "format": "pytorch",
                    "quant_format": None,
                    "size_mb": round(f.stat().st_size / 1024 / 1024, 1),
                    "match_score": 0.0,
                })

    if model is not None and sort_by_match and discovered:
        scored = []
        for item in discovered:
            compat = evaluate_model_compatibility(
                item["path"], model, format_hint=item["format"]
            )
            item["match_score"] = compat.get("match_score", 0.0)
            item["matched_keys"] = compat.get("matched_keys", 0)
            item["shape_matched"] = compat.get("shape_matched", 0)
            scored.append(item)
        discovered = sorted(scored, key=lambda x: x.get("match_score", 0), reverse=True)
    else:
        discovered = sorted(discovered, key=lambda x: x["size_mb"], reverse=True)

    if max_models is None:
        max_models = calculate_max_models(ram_mb=ram_mb)
    if max_models > 0 and len(discovered) > max_models:
        _logger.info(
            "扫描到 %d 个模型，截断为 %d 个（RAM 自适应限制）",
            len(discovered), max_models,
        )
        discovered = discovered[:max_models]

    return discovered


def register_seed_in_registry(model_name: str, gguf_path: str,
                               weights: Dict[str, Any],
                               config: Dict[str, Any],
                               quant_format: str) -> bool:
    """将种子模型注册到 WeightRegistry 和 ProvenanceTracker

    建立 gen0 种子节点，为后续持续演化提供来源追溯。
    """
    try:
        from pathlib import Path
        PROJECT_ROOT = Path(__file__).resolve().parents[5]
    except Exception:
        PROJECT_ROOT = Path(".")

    try:
        from common.L2_0_tools.weights.provenance import ProvenanceTracker
        tracker = ProvenanceTracker(
            storage_dir=str(PROJECT_ROOT / "data" / "seeds" / "provenance")
        )
        node_id = f"seed_{model_name}_{int(time.time())}"
        tracker.register_seed(
            node_id=node_id,
            source_model=model_name,
            license_type=str(config.get("general.license", "apache-2.0")),
            attribution=config.get("general.name", model_name),
            weights=weights,
        )
        _logger.info("种子已注册: %s", node_id)
        return True
    except Exception as e:
        _logger.warning("种子注册跳过: %s", e)
        return False
