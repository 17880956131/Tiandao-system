# -*- coding: utf-8 -*-
"""OptimizerUtilsMixin — 全脑优化器 + 组件冻结

从 WholeBrainTrainingEngine 拆分（2026-09-18），负责：
- 全脑优化器构建（核心参数 + 全脑全参，去重合并）
- 组件冻结（requires_grad=False）

依赖主类持有：_ensure_merged_optimizer() / _ensure_unified_optimizer() /
optimizer / build_optimizer() / _wbc_config() / _orchestrator /
_whole_brain_optimizer
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
from torch import nn, optim

logger = logging.getLogger(__name__)


class OptimizerUtilsMixin:
    """全脑优化器 + 组件冻结 Mixin

    用法：主类继承本 Mixin，即可获得全脑优化器与组件冻结能力。
    依赖主类持有 optimizer / build_optimizer / _orchestrator 等实例属性。
    """

    def _ensure_whole_brain_optimizer(self) -> Optional[optim.Optimizer]:
        """全脑优化器：核心参数（四头+矩阵+全局态+KAN+JEPA）+ 全脑全参
        （build_optimizer 遍历 orchestrator 全部 nn.Module，454M），去重合并。

        [2026-08-19 全脑梯度统一计算图] merge_into_language_graph=true 时
        额外并入 BrainTrainChain 可训练组件参数（语言梯度贯穿全脑的统一
        优化器）。L8：任一不可用返回 None（回退核心专用优化器）。
        """
        # [2026-09-13 三优化器并图] 开启时 ③ 作为合并优化器视图返回（同一对象，
        # 使 ①②③ 收敛）；未开启 → _ensure_merged_optimizer 返回 None，走原路径。
        _merged = self._ensure_merged_optimizer()
        if _merged is not None:
            return _merged
        if getattr(self, "_whole_brain_optimizer", None) is not None:
            return self._whole_brain_optimizer
        try:
            params: List[torch.nn.Parameter] = []
            core_opt = self._ensure_unified_optimizer()
            if core_opt is not None:
                for pg in core_opt.param_groups:
                    params += list(pg["params"])
            if self.optimizer is None:
                if not self.build_optimizer():
                    return None
            for pg in self.optimizer.param_groups:
                params += list(pg["params"])
            # [全脑梯度统一计算图] merge 开启且 orchestrator 可用：BrainTrainChain
            # 组件参数并入（语言梯度经融合通道贯穿组件，同一次 step 更新）。
            # orchestrator 不可用（独立进程）时并入但全脑步不触发 → 组件停训，
            # 故仅在 orchestrator 在岗时并入（独立进程仍走 train_window_step）。
            try:
                _wbc = self._wbc_config()
                if (bool(_wbc.get("merge_into_language_graph", False))
                        and self._orchestrator is not None
                        and hasattr(self._orchestrator, "_whole_brain_forward")):
                    from common.L2_0_tools.training.brain_train_chain import (
                        BrainTrainChain,
                    )
                    chain = BrainTrainChain.get_instance()
                    if not getattr(chain, "_forward_ok", None):
                        chain._probe_all_forward()
                    params += list(chain._collect_participating_params())
            except Exception as e:
                logger.warning("_ensure_whole_brain_optimizer 操作失败: %s", e)
            seen, uniq = set(), []
            for p in params:
                if id(p) in seen or not p.requires_grad:
                    continue
                seen.add(id(p))
                uniq.append(p)
            if not uniq:
                return None
            self._whole_brain_optimizer = optim.AdamW(uniq, lr=1e-4, weight_decay=1e-5)
            logger.info("全脑优化器构建: %d 参数（核心+全脑全参%s）", len(uniq),
                         "+BrainTrainChain" if (params or []) and any(
                             id(p) in seen for p in params) else "")
            return self._whole_brain_optimizer
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("全脑优化器构建失败(回退核心): %s", e)
            return None

    def _freeze_components(self, component_names: list) -> int:
        """冻结指定组件的参数（requires_grad=False），减少反向传播和优化器开销。

        Args:
            component_names: 要冻结的组件名列表

        Returns:
            冻结的参数数量
        """
        bt = self._orchestrator
        if bt is None:
            return 0

        frozen_count = 0
        for name in component_names:
            # 先查已知属性
            mod = getattr(bt, name, None)
            if mod is None:
                # 再查扩展模块
                ext = getattr(bt, "_extension_modules", {})
                mod = ext.get(name) if isinstance(ext, dict) else None
            if mod is None:
                logger.debug("冻结失败：组件不存在: %s", name)
                continue
            if not isinstance(mod, nn.Module):
                logger.debug("冻结失败：非 nn.Module: %s", name)
                continue
            for p in mod.parameters():
                if p.requires_grad:
                    p.requires_grad = False
                    frozen_count += p.numel()
            logger.info("已冻结组件: %s (%d 参数)", name, sum(
                p.numel() for p in mod.parameters()
            ))

        if frozen_count > 0:
            logger.info("参数冻结完成: %d 参数已冻结 (%d 个组件)", frozen_count, len(component_names))
        return frozen_count
