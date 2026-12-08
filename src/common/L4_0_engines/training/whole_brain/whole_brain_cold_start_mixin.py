# -*- coding: utf-8 -*-
"""
WholeBrainColdStartMixin — 冷启动适配 Mixin

[P360] 从 ColdStartTrainer 独立训练器迁移，
统一接入 WholeBrainTrainingEngine 的 pipeline_steps。

功能：
- 冷启动阶段参数适配
- 词表初始化
- 语义对齐初始化

依赖：WholeBrainTrainingEngine（通过 self._config / self._device 等）
创建时间：2026-09-21
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch

_log = logging.getLogger(__name__)


class WholeBrainColdStartMixin:
    """冷启动适配 Mixin — 接入全脑训练引擎"""

    def _cold_start_adapt(self, batch: Dict[str, Any], global_step: int) -> Optional[torch.Tensor]:
        """冷启动适配（pipeline_steps 步骤入口）

        从 unified_training.yaml 的 cold_start 配置读取参数。
        默认 enabled: false，只有在冷启动阶段才开启。
        """
        cfg = getattr(self, '_config', {}).get('cold_start', {})
        if not cfg.get('enabled', False):
            return None

        max_steps = cfg.get('max_steps', 1000)
        if global_step > max_steps:
            # 冷启动阶段结束，自动关闭
            cfg['enabled'] = False
            _log.info("[冷启动] 阶段结束，已自动关闭")
            return None

        total_loss = torch.tensor(0.0, device=self._device, requires_grad=True)
        components = cfg.get('components', [])

        for comp_cfg in components:
            if not comp_cfg.get('enabled', False):
                continue

            comp_name = comp_cfg.get('name', '')
            try:
                if comp_name == 'vocab_trainer':
                    loss = self._cold_start_vocab_adapt(batch, comp_cfg)
                elif comp_name == 'semantic_aligner':
                    loss = self._cold_start_semantic_align(batch, comp_cfg)
                else:
                    continue

                if loss is not None:
                    total_loss = total_loss + loss
                    _log.debug(f"[冷启动] {comp_name} loss: {loss.item():.4f}")
            except Exception as e:
                _log.warning(f"[冷启动] {comp_name} 适配失败: {e}")

        # 学习率 warmup
        warmup_steps = cfg.get('warmup_steps', 100)
        if global_step < warmup_steps:
            warmup_factor = global_step / warmup_steps
            _log.debug(f"[冷启动] warmup: {warmup_factor:.2f}")

        return total_loss

    def _cold_start_vocab_adapt(self, batch: Dict[str, Any], cfg: Dict[str, Any]) -> Optional[torch.Tensor]:
        """词表冷启动适配"""
        # 占位实现：实际由具体组件提供
        _log.debug("[冷启动] 词表适配")
        return None

    def _cold_start_semantic_align(self, batch: Dict[str, Any], cfg: Dict[str, Any]) -> Optional[torch.Tensor]:
        """语义冷启动对齐"""
        # 占位实现：实际由具体组件提供
        _log.debug("[冷启动] 语义对齐")
        return None
