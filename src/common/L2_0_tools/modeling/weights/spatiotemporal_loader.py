# -*- coding: utf-8 -*-
"""时空统一编排器 — 时空分片加载 Phase 3（2026-08-21）

统一编排：
  推理路径 → 时空分片（冷启动时间分片 + 运行时空间分片）
  训练路径 → 全量加载（保梯度贯穿）

复用（不重造）：
  - 时间分片（Phase 1）：CognitiveWeightStack.stream_push_from_disk（流式 push + 增量 blend）
  - 空间分片（Phase 2）：LayerStreamingLoader + ParamRefillHook（meta device 层流式）
  - 配置驱动：configs/common/weights/spatiotemporal_loading.yaml（默认关，L8 降级）

优雅降级：世代目录缺失/无 manifest → 全量加载单代，不崩溃。
"""
from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, List, Optional
from common.L1_0_definitions.strict_init import handle_init_error

import torch
import torch.nn as nn

from common.L3_0_base import BaseModule

logger = logging.getLogger("SpatioTemporalLoader")

try:
    import yaml
except Exception as e:  # pragma: no cover  # noqa: BLE001
    handle_init_error("spatiotemporal_loader", e, logger=logger)
    yaml = None


def _resolve_config_path() -> str:
    # [P327] 优先走配置路由（配置文件可能已迁移到子目录）；
    # 路由不可用时降级为默认路径（L8 自护，不崩）。
    try:
        from common.L3_0_base.config.config_router import get_config_path as _get_cfg
        _routed = _get_cfg("spatiotemporal_loading", required=False)
        if _routed:
            return _routed
    except Exception as e:  # noqa: BLE001
        handle_init_error("spatiotemporal_loader", e, logger=logger)
        logger.warning("_resolve_config_path 操作失败: %s", e)
    try:
        from common.L1_0_definitions.constants import PROJECT_ROOT
        return os.path.normpath(os.path.join(
            str(PROJECT_ROOT), "configs", "weights", "spatiotemporal_loading.yaml"))
    except Exception:  # noqa: BLE001
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
        return os.path.normpath(os.path.join(root, "configs", "weights", "spatiotemporal_loading.yaml"))


def _load_config() -> Dict[str, Any]:
    if yaml is None:
        return {}
    p = _resolve_config_path()
    try:
        with open(p, encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except Exception as e:  # noqa: BLE001
        handle_init_error("spatiotemporal_loader", e, logger=logger)
        return {}


class SpatioTemporalLoader(BaseModule):
    """时空统一编排器——推理/训练路径自动选择"""

    def __init__(self, name: str = "SpatioTemporalLoader", **kwargs):
        super().__init__(name=name, **kwargs)
        cfg = _load_config()
        self._temporal_cfg = cfg.get("temporal_sharding", {})
        self._spatial_cfg = cfg.get("spatial_sharding", {})
        self._training_cfg = cfg.get("training_path", {})

        self._spatial_loader = None
        self._stats = {"cold_starts": 0, "spatial_installs": 0,
                       "full_loads": 0, "degraded": 0}

    # ── 路径选择（配置驱动）────────────────────────────
    def resolve_path(self, region: Optional[str] = None) -> str:
        """自动选择路径：推理脑区 → spatiotemporal；训练脑区/未知 → full

        region 若命中 spatial_sharding.apply_to_regions → spatiotemporal；
        命中 exclude_regions 或训练路径 → full。
        """
        exclude = set(self._spatial_cfg.get("exclude_regions", []) or [])
        apply = set(self._spatial_cfg.get("apply_to_regions", []) or [])
        spatial_enabled = bool(self._spatial_cfg.get("enabled", False))
        temporal_enabled = bool(self._temporal_cfg.get("enabled", False))

        if not spatial_enabled and not temporal_enabled:
            return "full"
        if region and region in exclude:
            return "full"
        if region and region not in apply:
            return "full"
        return "spatiotemporal"

    # ── 冷启动：时间分片（Phase 1 复用）────────────────
    def cold_start_temporal(self, directory: str,
                            compute_gradient: bool = True) -> Dict[str, Any]:
        """逐代流式 push + 增量 blend → 返回最终统筹权重（内存 O(2·模型+累加器)）

        L8 降级：目录缺失/无 manifest → 全量加载单代（返回空，调用方兜底）。
        """
        from common.L2_0_tools.modeling.weights.cognitive_stack import (
            CognitiveWeightStack)
        self._stats["cold_starts"] += 1
        try:
            stack = CognitiveWeightStack()
            final_blend: Dict[str, Any] = {}
            last_gradient: Optional[Dict[str, Any]] = None
            for gen, info in stack.stream_push_from_disk(
                    directory, compute_gradient=compute_gradient):
                final_blend = info.get("blend") or {}
                last_gradient = info.get("gradient")
            if not final_blend:
                self._stats["degraded"] += 1
                logger.warning("SpatioTemporalLoader: 流式 blend 为空，降级全量加载单代")
            return {"blend": final_blend, "gradient": last_gradient,
                    "count": stack.size}
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._stats["degraded"] += 1
            logger.warning("SpatioTemporalLoader: 时间分片失败(%s)，降级", e)
            return {"blend": {}, "gradient": None, "count": 0}

    # ── 运行时：空间分片（Phase 2 复用）────────────────
    def install_runtime_spatial(self, model: nn.Module,
                                weight_source: Callable[[str], Optional[Dict[str, torch.Tensor]]],
                                max_loaded_layers: Optional[int] = None) -> bool:
        """推理模型装配空间层流式（meta device + hook 注入/驱逐 + LRU）

        weight_source: layer_name -> state_dict（磁盘分片源，WeightSharder 产物）
        """
        from common.L4_0_engines.infra.refine.layer_streaming_loader import (
            LayerStreamingLoader, ParamRefillHook)
        try:
            n = max_loaded_layers or int(
                self._spatial_cfg.get("max_loaded_layers", 3))
            loader = LayerStreamingLoader(
                weight_source=weight_source, max_loaded_layers=n,
                device="cpu", enabled=bool(self._spatial_cfg.get("enabled", False)))
            loader.install_hooks(model)
            refill = ParamRefillHook(weight_source, device="cpu")
            refill.install(model)
            self._spatial_loader = loader
            self._stats["spatial_installs"] += 1
            return True
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._stats["degraded"] += 1
            logger.warning("SpatioTemporalLoader: 空间分片装配失败(%s)，降级全量", e)
            return False

    # ── 训练：全量加载（不流式，保梯度贯穿）────────────
    def load_for_training(self, model: nn.Module,
                          state_dict: Dict[str, torch.Tensor]) -> bool:
        """训练路径全量加载（标准 load_state_dict，梯度贯穿不切断）"""
        try:
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            self._stats["full_loads"] += 1
            return True
        except Exception as e:  # noqa: BLE001
            self._stats["degraded"] += 1
            logger.warning("SpatioTemporalLoader: 训练全量加载失败(%s)", e)
            return False

    # ── 状态 ───────────────────────────────────────────
    def get_stats(self) -> Dict[str, int]:
        return dict(self._stats)

    def get_activation_report(self) -> Dict[str, Any]:
        spatial = None
        if self._spatial_loader is not None:
            spatial = self._spatial_loader.get_activation_report()
        return {
            "temporal_enabled": bool(self._temporal_cfg.get("enabled", False)),
            "spatial_enabled": bool(self._spatial_cfg.get("enabled", False)),
            "training_streaming": bool(self._training_cfg.get("streaming", False)),
            "spatial_loader": spatial,
            "stats": self.get_stats(),
        }


__all__ = ["SpatioTemporalLoader"]
