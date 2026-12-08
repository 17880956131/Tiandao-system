# -*- coding: utf-8 -*-
"""UnifiedOptimizerMixin — 统一 e2e 专用优化器 + 懒加载组件参数同步

从 WholeBrainTrainingEngine 拆分（2026-09-18），负责：
- 统一 e2e 专用优化器构建（只覆盖参与 e2e 统一训练损失图的参数，≈3.5M）
- 懒加载组件参数延迟入优化器（液态突触/体态自指/双通道视觉/TTS/跨模态对齐）

依赖主类持有：_ensure_merged_optimizer() / _discover_e2e_param_sources() /
_unified_optimizer / _whole_brain_optimizer / _merged_optimizer / _merged_scheduler
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
from torch import optim

logger = logging.getLogger(__name__)


class UnifiedOptimizerMixin:
    """统一 e2e 专用优化器 + 懒加载组件参数同步 Mixin

    用法：主类继承本 Mixin，即可获得统一优化器构建与懒组件参数同步能力。
    依赖主类持有 _unified_optimizer / _discover_e2e_param_sources 等实例属性。
    """

    def _ensure_unified_optimizer(self) -> Optional[optim.Optimizer]:
        """[Phase 10-补丁8-4][自动发现 2026-08-24] 统一 e2e 专用优化器。

        只覆盖"参与 e2e 统一训练损失图"的参数（四头+认知意识矩阵+全局意识态
        ≈3.5M，对应 checkpoint 77 键）。全参 454M 优化器每步 zero_grad/step 遍历
        开销过大（CPU 数分钟/步）→ 专用优化器将单步降到亚秒级，50 步落盘从数
        小时级降到分钟级。

        [自动发现 2026-08-24] 参数来源由 _discover_e2e_param_sources() 集中收集
        （替代原内联手工白名单枚举）。新增机制只需在发现方法登记，或由运行时
        梯度诊断（_run_gradient_whitespace_diag）捕获后并入候选自愈，无需再改
        本方法，避免"新机制漏登记统一优化器→梯度白算→整体断链"。L8：任一环节
        不可用返回 None（回退全参优化器）。
        """
        # [2026-09-13 三优化器并图] 开启时 ② 作为合并优化器视图返回（同一对象）；
        # 未开启 → _ensure_merged_optimizer 返回 None，走原路径（零回归）。
        _merged = self._ensure_merged_optimizer()
        if _merged is not None:
            return _merged
        if getattr(self, "_unified_optimizer", None) is not None:
            return self._unified_optimizer
        try:
            params = self._discover_e2e_param_sources()
            seen = set()
            uniq = []
            for p in params:
                if id(p) in seen:
                    continue
                seen.add(id(p))
                if p.requires_grad:
                    uniq.append(p)
            if not uniq:
                return None
            self._unified_optimizer = optim.AdamW(uniq, lr=0.001, weight_decay=1e-5)
            logger.info("统一 e2e 专用优化器构建: %d 参数", len(uniq))
            return self._unified_optimizer
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("统一 e2e 专用优化器构建失败(回退全参): %s", e)
            return None

    def _sync_lazy_optimizer_params(self) -> None:
        """[修复 2026-08-17 全脑断点 P1-1] 懒加载组件参数延迟入优化器。

        液态突触整合器/体态自指旁路/双通道视觉编码器均为感知路径懒加载组件
        （首次感知激活才构建），而统一优化器在 run_unified_step 第一步（loss
        计算前）构建——组件未就绪 → 参数不在优化器 → 之后激活也不入已构建的
        优化器（梯度每步在算但参数永不更新=白算）。

        机制：每次 run_unified_step 前检测这些组件是否已构建且其参数未入优化器，
        若有缺失 → 置空优化器缓存（下次 _ensure_unified_optimizer 重建，此时
        组件已就绪参数进入）。幂等 + L8：无优化器/组件未构建/异常均安全返回。
        """
        opt = getattr(self, "_unified_optimizer", None)
        # [2026-09-13 三优化器并图] 并图开启时 _unified_optimizer 恒为 None（② 视图收敛
        # 到 _merged_optimizer）→ 解析合并优化器，保留懒组件缺失检测（防梯度白算）。
        if opt is None:
            opt = getattr(self, "_merged_optimizer", None)
        if opt is None:
            return
        try:
            from common.L4_0_engines.cognitive.e2e_language_bridge import (
                E2ELanguageBridge,
            )
            bridge = E2ELanguageBridge.get_instance()
            new_params: List[torch.nn.Parameter] = []
            _li = getattr(bridge, "_liquid_integrator", None)
            if _li is not None:
                new_params += list(_li.parameters())
            _bsr = getattr(bridge, "_body_self_ref", None)
            if _bsr is not None and hasattr(_bsr, "proj"):
                new_params += list(_bsr.proj.parameters())
            try:
                from common.L4_0_engines.cognitive.dual_channel_vision import (
                    DualChannelVisionEncoder,
                )
                _dc = DualChannelVisionEncoder.get_instance()
                for _attr in ("detail_branch", "semantic_branch", "fusion_gate"):
                    _m = getattr(_dc, _attr, None)
                    if _m is not None:
                        new_params += list(_m.parameters())
            except Exception as e:
                logger.warning("_sync_lazy_optimizer_params 操作失败: %s", e)
            # [P80-TTS 2026-08-23] TTS 半环解码器为训练期懒构建组件：首次 _tts_loss
            # 才构造（run_unified_step 中 loss 计算晚于 _sync_lazy_optimizer_params）。
            # 其参数进 e2e 梯度图但常未入优化器 → 下一步检测缺失并重建（防梯度白算）。
            try:
                from common.L4_0_engines.cognitive.modality_align_trainer import (
                    ModalityAlignTrainer,
                )
                _mat_sync = ModalityAlignTrainer.get_instance()
                _tts_dec_sync = getattr(_mat_sync, "_tts_decoder", None)
                if getattr(_mat_sync, "ok", False) and _tts_dec_sync is not None:
                    new_params += list(_tts_dec_sync.parameters())
            except Exception as e:
                logger.warning("_sync_lazy_optimizer_params 操作失败: %s", e)
            # [读文本脑内多模态想象 A 2026-08-25] 统一跨模态对齐层投影为训练期懒构建
            # 组件（首次 compute_loss 才构造）：就绪但参数未入优化器 → 重建（防梯度白算）。
            try:
                from common.L4_0_engines.cognitive.unified_cross_modal_align import (
                    UnifiedCrossModalLatentAligner,
                )
                _ucma_sync = UnifiedCrossModalLatentAligner.get_instance()
                if getattr(_ucma_sync, "ok", False):
                    new_params += list(_ucma_sync.parameters())
            except Exception as e:
                logger.warning("_sync_lazy_optimizer_params 操作失败: %s", e)
            # [P348-P0B] MTP 多 Token 预测头为训练期懒构建组件：首次 _compute_mtp_loss
            # 才创建（晚于 _sync_lazy_optimizer_params）。其参数进 e2e 梯度图但常未入
            # 优化器 → 下一步检测缺失并重建（防梯度白算）。头挂在训练引擎上。
            try:
                _mtp_head_sync = getattr(self, "_mtp_head", None)
                if _mtp_head_sync is not None:
                    new_params += list(_mtp_head_sync.parameters())
            except Exception as e:
                logger.warning("_sync_lazy_optimizer_params 操作失败: %s", e)
            if not new_params:
                return
            opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
            missing = [p for p in new_params
                       if id(p) not in opt_ids and p.requires_grad]
            if missing:
                logger.info(
                    "懒加载组件 %d 参数未入统一优化器 → 重建统一/全脑优化器",
                    len(missing))
                self._unified_optimizer = None
                # [并图 2026-08-23] 全脑优化器缓存的是旧统一优化器参数快照——
                # 懒组件激活后该快照不含新参数。仅重置统一优化器时，WB 步仍会
                # 命中旧的 _whole_brain_optimizer 复合（新组件梯度在算却不下），
                # 构成"梯度白算"。一并置空 → 下个 WB 步 _ensure_whole_brain_optimizer
                # 以更新后的统一优化器重建，新组件参数进入复合优化器。
                self._whole_brain_optimizer = None
                # [2026-09-13 三优化器并图] 并图时合并优化器缓存的是旧参数快照（不含
                # 新激活懒组件）→ 一并置空，下步 _ensure_merged_optimizer 重建时
                # 经 _discover_e2e_param_sources 纳入新组件参数（防梯度白算）。
                self._merged_optimizer = None
                self._merged_scheduler = None
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("懒加载参数同步跳过（L8）: %s", e)
