# -*- coding: utf-8 -*-
"""
统一维度映射注册中心（P72）— 全链路维度单一来源 + 统一适配

背景：维度不匹配反复出现（R30/R32 扩容、P71 T2 compact 256 vs sem_vec 128、
`_resolve_core` yaml 回退等），根源 = 维度适配散落各层手写截断/pad，无单一来源。

本模块：
  - ArchitectureDims：从 unified_training.yaml `arch_dims` 段加载全链路维度（单例）
    L8：配置缺失 → 默认生产 128 并告警（不 crash）
  - adapt_to_dim(v, target_dim)：统一截断/补齐（唯一实现，取代所有手写 pad/slice）
  - validate_assembly(bridge, core)：装配时校验各层实际维度 vs 配置，不匹配 → 告警

用法：
  from common.L4_1_models.matrix.dim_registry import ArchitectureDims, adapt_to_dim
  dims = ArchitectureDims.get_instance()
  sem = adapt_to_dim(sem_vec, dims.entity_dim)
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("ArchitectureDims")


def _load_arch_dims_config() -> Dict[str, Any]:
    """从 unified_training.yaml `arch_dims` 段加载（走 config_router，不硬编码路径）

    原实现硬编码 `configs/unified_training.yaml`（根路径不存在）→ 实际配置在
    configs/services/training/unified/unified_training.yaml，全靠默认值碰巧对齐，
    是维度漂移隐患。改为统一路由查询（P363 配置化优先）。
    """
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        data = load_yaml_config(
            "services_training_unified_unified_training", required=False) or {}
        return (data.get("arch_dims") or {})
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("arch_dims 配置加载失败(用默认): %s", str(e)[:100])
    return {}


_DEFAULTS = {
    "four_head": {"d_model": 128, "d_k": 32, "num_heads": 4, "num_layers": 1},
    "core": {"entity_dim": 128, "relation_dim": 32, "state_dim": 128, "time_steps": 4},
    "decoder": {"embed_dim": 128, "hidden_dim": 256},
    # language = 语言区 transformer 当前运行规模（对齐 auto_scaling_config language 区域）
    "language": {"d_model": 256, "num_heads": 8, "num_layers": 12, "vocab_size": 2048},
}


class ArchitectureDims(BaseSingleton):
    """全链路维度单一来源（配置驱动，L8 降级默认）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_arch_dims_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self._cfg = cfg
        # four_head
        fh = {**_DEFAULTS["four_head"], **(cfg.get("four_head") or {})}
        self.d_model = int(fh.get("d_model", 128))
        self.d_k = int(fh.get("d_k", 0) or max(8, self.d_model // 4))
        self.num_heads = int(fh.get("num_heads", 4))
        self.num_layers = int(fh.get("num_layers", 1))
        # core
        co = {**_DEFAULTS["core"], **(cfg.get("core") or {})}
        self.entity_dim = int(co.get("entity_dim", 128))
        self.relation_dim = int(co.get("relation_dim", 32))
        self.state_dim = int(co.get("state_dim", 128))
        self.time_steps = int(co.get("time_steps", 4))
        # decoder
        de = {**_DEFAULTS["decoder"], **(cfg.get("decoder") or {})}
        self.embed_dim = int(de.get("embed_dim", 128))
        self.hidden_dim = int(de.get("hidden_dim", 256))
        # language（语言区 transformer 当前运行规模）
        la = {**_DEFAULTS["language"], **(cfg.get("language") or {})}
        self.lang_d_model = int(la.get("d_model", 256))
        self.lang_num_heads = int(la.get("num_heads", 8))
        self.lang_num_layers = int(la.get("num_layers", 12))
        self.lang_vocab_size = int(la.get("vocab_size", 2048))
        # 派生
        self.compact_dim = 2 * self.state_dim   # compact = mean/std 统计压缩 ∈ R^{2D}

        # [P373] 通用脑区维度存储（动态加载所有脑区）
        self._brain_region_dims: Dict[str, Dict[str, int]] = {}
        for key, val in cfg.items():
            if isinstance(val, dict):
                self._brain_region_dims[key] = {k: int(v) for k, v in val.items() if isinstance(v, (int, float))}

        self.ok = True
        logger.info("架构维度注册: d_model=%d entity_dim=%d state_dim=%d "
                    "embed=%d hidden=%d (compact=%d)", self.d_model, self.entity_dim,
                    self.state_dim, self.embed_dim, self.hidden_dim, self.compact_dim)

    # ── 统一适配 ──

    def adapt(self, v: torch.Tensor, target_dim: int) -> torch.Tensor:
        """统一截断/补齐最后一维到 target_dim（保留前导维）"""
        return adapt_to_dim(v, target_dim)

    # ── [P373] 通用脑区维度获取 ──

    def get_brain_region_dims(self, region_name: str) -> Dict[str, int]:
        """获取某个脑区的维度配置
        
        Args:
            region_name: 脑区名称，如 "reward", "attention", "vision"
            
        Returns:
            该脑区的维度字典，如 {"input_dim": 128, "hidden_dim": 64, "output_dim": 1}
            如果没配置，返回空字典
        """
        return self._brain_region_dims.get(region_name, {})

    def get_dim(self, region_name: str, key: str, default: int = 128) -> int:
        """获取某个脑区的某个维度值
        
        Args:
            region_name: 脑区名称
            key: 维度名，如 "input_dim", "hidden_dim"
            default: 默认值
            
        Returns:
            维度值
        """
        dims = self.get_brain_region_dims(region_name)
        return int(dims.get(key, default))

    # ── 装配校验 ──

    def validate_assembly(self, bridge: Any, core: Any) -> Dict[str, Any]:
        """校验各层实际维度 vs 配置（不匹配 → 告警，L8 不 crash）"""
        issues = []
        try:
            if bridge is not None:
                if int(getattr(bridge, "d_model", 0) or 0) != self.d_model:
                    issues.append(f"bridge.d_model={getattr(bridge, 'd_model', None)} != {self.d_model}")
                fh = getattr(bridge, "_four_head", None)
                if fh is not None and hasattr(fh, "num_layers"):
                    if int(getattr(fh, "num_layers", 0) or 0) != self.num_layers:
                        issues.append(f"four_head.num_layers={getattr(fh, 'num_layers', None)} != {self.num_layers}")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("装配校验 bridge 跳过: %s", str(e)[:100])
        try:
            if core is not None:
                if int(getattr(core, "entity_dim", 0) or 0) != self.entity_dim:
                    issues.append(f"core.entity_dim={getattr(core, 'entity_dim', None)} != {self.entity_dim}")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("装配校验 core 跳过: %s", str(e)[:100])
        if issues:
            logger.warning("装配维度不匹配 %s（配置为单一来源，请检查）", issues)
        return {"ok": not issues, "issues": issues}


def adapt_to_dim(v: torch.Tensor, target_dim: int) -> torch.Tensor:
    """统一维度适配：截断/补齐最后一维到 target_dim（保留前导维）"""
    if v is None:
        return v
    if not hasattr(v, "size"):
        return v
    if v.size(-1) == target_dim:
        return v
    if v.size(-1) > target_dim:
        return v[..., :target_dim]
    return F.pad(v, (0, target_dim - v.size(-1)))
