# -*- coding: utf-8 -*-
"""MergedOptimizerMixin — 三优化器并图 + 全脑训练链调度

从 WholeBrainTrainingEngine 拆分（2026-09-18），负责：
- 三优化器并图（main/core/chain 合并为一个优化器）
- 全脑训练链调度（BrainTrainChain 窗口训练）
- 全脑步触发门控 + 失败隔离

依赖主类持有：optimizer / build_optimizer() / _discover_e2e_param_sources() /
_orchestrator / _wb_config() / _scope() / _global_step / _wb_fail_streak /
_wb_quarantined / _load_yaml_config() / _ensure_unified_optimizer()
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
from torch import optim

logger = logging.getLogger(__name__)


class MergedOptimizerMixin:
    """三优化器并图 + 全脑训练链调度 Mixin

    用法：主类继承本 Mixin，即可获得并图优化器与全脑链调度能力。
    依赖主类持有 optimizer / _orchestrator / _global_step 等实例属性。
    """

    def _opt_merge_config(self) -> Dict[str, Any]:
        """[2026-09-13 三优化器并图] 并图门控配置
        （unified_training.yaml unified_engine.optimizer_merge 段，缓存；L8 异常回退空）
        [2026-09-18 P168] 改为调用 ConfigCacheMixin 通用方法，消除重复实现。"""
        return self._load_cached_yaml_section(
            "unified_engine.optimizer_merge", "_opt_merge_cfg_cache")

    def _opt_merge_enabled(self) -> bool:
        """[2026-09-13 三优化器并图] 总开关（默认关；异常一律回退关，零回归）"""
        try:
            return bool(self._opt_merge_config().get("enabled", False))
        except Exception:  # noqa: BLE001 — L8
            return False

    def _build_merged_scheduler(self) -> None:
        """[2026-09-13 三优化器并图] 为合并优化器重建调度器。

        修缺 P3：WB 步原先因 `opt is self.optimizer` 守卫为假而 LR 冻结。合并优化器
        取代 ① 后调度器须绑到合并优化器并逐步推进。L8：重建失败仅置 None（不阻塞）。
        """
        try:
            base_lr = 1e-3
            try:
                base_lr = float(self.optimizer.param_groups[0].get("lr", 1e-3))
            except Exception as e:
                logger.warning("_build_merged_scheduler 操作失败: %s", e)
            _cfg = self._load_yaml_config() or {}
            sched_cfg = _cfg.get("scheduler", {}) or {}
            if sched_cfg.get("kind", "cosine_warm_restarts") != "cosine_warm_restarts":
                self._merged_scheduler = None
                return
            self._merged_scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self._merged_optimizer,
                T_0=int(sched_cfg.get("T_0", 400)),
                T_mult=int(sched_cfg.get("T_mult", 1)),
                eta_min=base_lr * float(sched_cfg.get("eta_min_factor", 0.05)))
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("并图调度器重建跳过(L8): %s", e)
            self._merged_scheduler = None

    def _ensure_merged_optimizer(self) -> Optional[optim.Optimizer]:
        """[2026-09-13 三优化器并图] 合并优化器——把三个并存优化器的调度权收敛为一个。

        门控：unified_engine.optimizer_merge.enabled（默认 false → 本方法返回 None，
        调用方维持原分轨路径，零回归）。开启后按**来源分组建组**：
          - main   ← self.optimizer（主链全参，各组保留各自 lr/wd）
          - core   ← 统一 e2e 专用集（_discover_e2e_param_sources，lr=1e-3）
          - chain  ← BrainTrainChain 组件（merge_into_language_graph 且 orchestrator 在岗）
        跨组按 id 去重（先到先得）。修缺 P2（不再拍平为 1e-4/1e-5）。

        反递归：core 直接经 _discover_e2e_param_sources 收集，不经 _ensure_unified_optimizer
        （后者已加并图视图分支）。L8：任一环节不可用返回 None（回退分轨）。
        """
        if not self._opt_merge_enabled():
            return None
        if getattr(self, "_merged_optimizer", None) is not None:
            return self._merged_optimizer
        try:
            mc = self._opt_merge_config()
            preserve = bool(mc.get("preserve_group_lr", True))
            # ① 主链全参（确保 self.optimizer 已构建）
            if self.optimizer is None and not self.build_optimizer():
                return None
            main_groups = list(getattr(self.optimizer, "param_groups", []) or [])
            # ② 统一 e2e 专用集（直接发现，避免经 _ensure_unified_optimizer 递归）
            core_params = self._discover_e2e_param_sources()
            # ③ 全脑链组件（merge_into_language_graph 且 orchestrator 在岗）
            chain_params: List[torch.nn.Parameter] = []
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
                    chain_params = list(chain._collect_participating_params())
            except Exception:  # noqa: BLE001 — L8 组件不可用不阻塞
                chain_params = []
            seen: set = set()
            groups: List[Dict[str, Any]] = []

            def _mk_group(name, params, lr, wd):
                uniq = []
                for p in params:
                    if p is None or not isinstance(p, torch.nn.Parameter):
                        continue
                    if not p.requires_grad or id(p) in seen:
                        continue
                    seen.add(id(p))
                    uniq.append(p)
                if uniq:
                    groups.append({"params": uniq, "lr": float(lr),
                                   "weight_decay": float(wd), "name": name})

            _base_lr = float(main_groups[0].get("lr", 1e-3)) if main_groups else 1e-3
            if preserve:
                for _i, pg in enumerate(main_groups):
                    _mk_group(f"merged.main.{pg.get('name', _i)}",
                              list(pg.get("params", [])),
                              pg.get("lr", _base_lr),
                              pg.get("weight_decay", 1e-5))
            else:
                _all_main = [p for pg in main_groups for p in pg.get("params", [])]
                _mk_group("merged.main", _all_main, _base_lr, 1e-5)
            _mk_group("merged.core", core_params, 1e-3, 1e-5)
            _mk_group("merged.chain", chain_params,
                      float(self._wbc_config().get("lr", 1e-3)), 1e-5)
            if not groups:
                return None
            self._merged_optimizer = optim.AdamW(groups, lr=_base_lr, weight_decay=1e-5)
            logger.info("三优化器并图: 合并优化器构建 %d 组 / %d 参数",
                        len(groups), sum(len(g["params"]) for g in groups))
            if bool(mc.get("step_scheduler", True)):
                self._build_merged_scheduler()
            return self._merged_optimizer
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("并图合并优化器构建失败(回退分轨): %s", e)
            self._merged_optimizer = None
            self._merged_scheduler = None
            return None

    def _use_whole_brain_step(self) -> bool:
        """全脑前向集成触发：配置启用 && orchestrator 有全脑前向 && 间隔步

        [2026-08-20 L8 防死循环] `_wb_quarantined`（连续失败隔离）时直接返回
        False——全脑步 backward 崩溃会卡死 `_global_step`（None 步不递增），
        每步恒触发全脑步形成死循环；隔离后退化为纯语言 e2e，训练继续。
        """
        if getattr(self, "_wb_quarantined", False):
            return False
        wb = self._wb_config()
        if not bool(wb.get("enabled", True)):
            return False
        # [2026-08-25 统一训练引擎·scope] scope 门控：language 禁全脑前向（纯语言区域
        # 梯度）；video/image 为单独模态训练 → 全脑前向每步触发（不受 forward_interval
        # 间隔限制，用户显式选择了该模态须每步拿到该区域梯度）；full 走原生间隔调度。
        scope = self._scope()
        # [2026-08-29 统一计算图] 移除 language scope 硬禁用，允许全脑前向
        bt = self._orchestrator
        if bt is None or not hasattr(bt, "_whole_brain_forward"):
            return False
        if scope in ("video", "image"):
            return True
        interval = max(1, int(wb.get("forward_interval", 50)))
        _hit = self._global_step > 0 and self._global_step % interval == 0
        if _hit:
            self._diag_merge_log("use_wb_true", f"step={self._global_step} eng={id(self)}")
        return _hit

    def _mark_wb_failure(self) -> None:
        """[2026-08-20 L8 防死循环] 记录全脑步失败。

        全脑步 backward 崩溃 → run_unified_step 返回 None → `_global_step` 不递增
        → 若卡在全脑间隔倍数则每步恒触发全脑步 → 全部 None 死循环。
        连续失败 ≥2 → 隔离全脑（`_wb_quarantined`），退化为纯语言 e2e 继续训练
        （L8：记录降级原因，不 crash 不阻塞）。引擎重建时恢复全脑。
        """
        self._wb_fail_streak += 1
        if self._wb_fail_streak >= 2 and not self._wb_quarantined:
            self._wb_quarantined = True
            logger.warning("全脑步连续失败 %d 次 → 隔离全脑训练（L8 降级为纯语言 e2e）",
                           self._wb_fail_streak)
            self._diag_merge_log("wb_quarantine", f"streak={self._wb_fail_streak}")

    def _wbc_config(self) -> Dict[str, Any]:
        """[2026-08-19 双链合一] 全脑训练链合一调度配置
        （unified_training.yaml whole_brain_chain 段，缓存；L8 异常回退空 dict）
        [2026-09-18 P168] 改为调用 ConfigCacheMixin 通用方法，消除重复实现。"""
        return self._load_cached_yaml_section(
            "whole_brain_chain", "_wbc_cfg_cache")

    def _maybe_train_whole_brain_chain(self) -> Dict[str, Any]:
        """[2026-08-19 双链合一] 按配置间隔调度全脑 39 组件训练链单步窗口训练。

        主训练链（run_unified_step）每 interval_steps 步调用 BrainTrainChain
        的 train_window_step：全脑组件与主语言训练同循环，但使用独立优化器
        （避免 1.9 亿参数进主优化器 zero_grad/step 遍历开销——补丁8-4 教训）。

        参数与主链完全独立（BrainTrainChain 冷启动独立加载 39 组件实例，
        与 orchestrator/bridge 无共享参数）→ 调度不影响主链 backward 图。

        [2026-08-19 全脑梯度统一计算图] merge_into_language_graph=true 且
        orchestrator 可用（全脑前向在岗）时跳过本调度：组件参数已并入全脑
        优化器（_ensure_whole_brain_optimizer），由语言梯度经融合通道驱动——
        若同时走 train_window_step 独立优化器，同一批参数会在全脑步被两个
        优化器各 step 一次（双重优化器冲突）。orchestrator 不可用（独立进程）
        时回退独立窗口训练（全脑前向不在岗，组件不能停训）。
        L8：全脑链不可用/异常 → 记录降级原因，不阻塞主训练。
        """
        cfg = self._wbc_config()
        if not bool(cfg.get("enabled", True)):
            return {"ok": False, "reason": "disabled"}
        # [2026-08-21 统一训练图] merge_loss_into_main=true：窗口 loss 并入主链
        # 同图（一次 backward + 统一优化器），与 merge_into_language_graph 并列；
        # 两种 merge 均跳过独立窗口优化器（防同批参数双重 step）
        merge_into_main = bool(cfg.get("merge_loss_into_main", False))
        if ((bool(cfg.get("merge_into_language_graph", False))
                or merge_into_main)
                and self._orchestrator is not None
                and hasattr(self._orchestrator, "_whole_brain_forward")):
            return {"ok": False, "reason": "merged_into_language_graph"}
        interval = max(1, int(cfg.get("interval_steps", 10)))
        if self._global_step == 0 or self._global_step % interval != 0:
            return {"ok": False, "reason": "not_interval"}
        try:
            from common.L2_0_tools.training.brain_train_chain import BrainTrainChain
            chain = BrainTrainChain.get_instance()
            stats = getattr(self, "_chain_stats", None)
            if stats is None:
                stats = {"calls": 0, "ok": 0, "fail": 0,
                         "last_loss": None, "last_window": None,
                         "last_data_source": None}
                self._chain_stats = stats
            if merge_into_main and self._orchestrator is None:
                # [2026-08-21 统一训练图] 同图并入：只算窗口 loss，存待并入主链
                # e2e_loss（同图一次 backward；组件参数已在统一优化器）
                result = chain.compute_window_loss(
                    batch_size=int(cfg.get("batch_size", 6)))
                if result.get("ok") and result.get("loss") is not None:
                    self._chain_window_loss = result["loss"]
                    stats["calls"] += 1
                    stats["ok"] += 1
                    stats["last_loss"] = float(result["loss"].detach().item())
                    stats["last_window"] = result.get("window_idx")
                    stats["last_data_source"] = result.get("data_source")
                    return result
                stats["calls"] += 1
                stats["fail"] += 1
                stats["last_error"] = result.get("error") or result.get("reason")
                return result
            result = chain.train_window_step(
                batch_size=int(cfg.get("batch_size", 6)),
                lr=float(cfg.get("lr", 1e-3)),
                grad_clip=float(cfg.get("grad_clip", 1.0)),
            )
            stats["calls"] += 1
            if result.get("ok"):
                stats["ok"] += 1
                stats["last_loss"] = result.get("loss")
                stats["last_window"] = result.get("window_idx")
                stats["last_data_source"] = result.get("data_source")
            else:
                stats["fail"] += 1
                stats["last_error"] = result.get("error") or result.get("reason")
            return result
        except Exception as e:  # noqa: BLE001 — L8 优雅降级
            logger.debug("全脑训练链调度降级(跳过): %s", e)
            return {"ok": False, "reason": f"exception: {e}"}
