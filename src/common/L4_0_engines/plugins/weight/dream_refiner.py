# -*- coding: utf-8 -*-
"""
DreamWeightRefiner — 做梦模式权重精炼桥接
============================================

[P358] 把 WeightRefinery 接到做梦模式上（替代 cron/CPU空闲触发）。

核心理念（用户强调）：
  训练推理一体循环里没有真正的"离线"。
  做梦模式 = 不做用户推理，只做内部记忆巩固 → 这才是真正的离线窗口。

触发时机：
  GlobalScheduler.tick() 返回 mode == "dream" 时
  → 在做梦开始时跑一次权重精炼

精炼内容：
  1. 在线稀疏化重建掩码（OnlineSparsity.rebuild_mask）
  2. 离线压缩保存（WeightRefinery.run_refinery）
  3. 把精炼后的分布回传给在线稀疏化（下次重建用这个比例）

创建时间：2026-09-20
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger("DreamWeightRefiner")


class DreamWeightRefiner:
    """做梦模式权重精炼桥接

    用法（在训练主循环中）：
        refiner = DreamWeightRefiner(config)
        # 每步 tick 后：
        if decision["mode"] == "dream" and decision.get("should_dream"):
            refiner.on_dream_start(components)
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        self.enabled: bool = bool(cfg.get("enabled", True))
        self._last_refine_step: int = 0
        self._refine_interval: int = int(cfg.get("refine_interval", 1))  # 每次做梦都精炼
        self._refine_count: int = 0

        if self.enabled:
            logger.info("[P358] DreamWeightRefiner: 做梦模式触发权重精炼")

    def on_dream_start(self, components: Dict[str, Any],
                       online_sparsity: Optional[Any] = None,
                       step: int = 0) -> Dict[str, Any]:
        """做梦开始时调用：跑权重精炼

        Args:
            components: 所有训练组件
            online_sparsity: OnlineSparsity 实例（在线掩码）
            step: 当前步数

        Returns: 精炼结果
        """
        if not self.enabled:
            return {"skipped": True}

        # 间隔控制
        if step - self._last_refine_step < self._refine_interval:
            return {"skipped": True, "reason": "间隔未到"}

        self._last_refine_step = step
        result = {
            "step": step,
            "online_rebuild": None,
            "offline_compress": None,
        }

        # 1. 在线稀疏化：做梦时重建掩码（做梦不做用户推理，可以花点时间重建）
        if online_sparsity is not None and hasattr(online_sparsity, 'tick'):
            try:
                params = []
                for comp in components.values():
                    try:
                        if hasattr(comp, 'get_trainable_params'):
                            params.extend(list(comp.get_trainable_params()))
                        elif hasattr(comp, 'parameters'):
                            params.extend(list(comp.parameters()))
                    except Exception as e:
                        logger.warning("on_dream_start 执行失败: %s", e)
                if params:
                    rebuild_result = online_sparsity.tick(step, params, force_rebuild=True)
                    result["online_rebuild"] = {
                        "pruned_zeros": rebuild_result.get("pruned_zeros", 0),
                        "masks_count": rebuild_result.get("masks_count", 0),
                    }
                    logger.info(
                        "[P358] 做梦精炼-在线重建: %d 个掩码, 置零 %d",
                        result["online_rebuild"]["masks_count"],
                        result["online_rebuild"]["pruned_zeros"],
                    )
                    # 1.1 掩码存到磁盘（供离线压缩读取，不重复剪）
                    mask_path = online_sparsity.save_masks_to_disk(params)
                    result["mask_saved_to"] = mask_path
                    logger.info("[P358] 掩码已存到磁盘: %s", mask_path)
            except Exception as e:
                logger.warning("[P358] 在线重建失败: %s", e)

        # 2. 离线压缩保存（调用现有 WeightRefinery）
        try:
            from common.L2_0_tools.training.weight_refinery import (
                RefineConfig, run_refinery,
            )
            # 只在第3次及以后的做梦才跑离线压缩（避免太频繁）
            if self._refine_count % 3 == 0:
                cfg = RefineConfig(
                    prune_threshold=0.005,
                    prune_percentile=5.0,
                    quant_bits=16,
                )
                report = run_refinery(cfg, ".")
                result["offline_compress"] = {
                    "status": report.get("status", "unknown"),
                }
                # 2.1 把离线保留率回传给在线稀疏化
                if online_sparsity is not None and hasattr(online_sparsity, 'receive_retention_feedback'):
                    offline_retained = report.get("retained_ratio", 0.8)
                    online_sparsity.receive_retention_feedback(offline_retained)
                    result["retention_feedback"] = offline_retained
                    logger.info(
                        "[P358] 保留率回传在线: %.1f%%", offline_retained * 100,
                    )
                logger.info("[P358] 做梦精炼-离线压缩完成")
        except Exception as e:
            logger.warning("[P358] 离线压缩失败: %s", str(e)[:100])

        self._refine_count += 1
        return result

    def get_stats(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "refine_count": self._refine_count,
            "last_refine_step": self._last_refine_step,
        }
