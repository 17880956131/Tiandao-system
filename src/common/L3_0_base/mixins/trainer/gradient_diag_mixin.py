# -*- coding: utf-8 -*-
"""GradientDiagMixin — 运行时梯度白算诊断

从 WholeBrainTrainingEngine 拆分（2026-09-18），负责：
- 运行时梯度白算诊断（发现"梯度在算却从不被 step"的断点参数）
- 自愈机制（自动把白算参数并入优化器候选集）

依赖主类持有：_grad_diag / _grad_diag_interval / _grad_diag_auto_heal /
_global_step / _orchestrator / _resolve_core() / _whitespace_grad_captures /
_grad_diag_stats / _whitespace_grad_params / _unified_optimizer /
_whole_brain_optimizer / _merged_optimizer
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
from torch import nn, optim

logger = logging.getLogger(__name__)


class GradientDiagMixin:
    """运行时梯度白算诊断 Mixin

    用法：主类继承本 Mixin，即可获得梯度白算诊断与自愈能力。
    依赖主类持有 _grad_diag / _global_step / _orchestrator 等实例属性。
    """

    def _run_gradient_whitespace_diag(self, opt) -> None:
        """[自动发现 2026-08-24] 运行时梯度白算诊断——自动发现机制的运行时兜底。

        白算 = 参数在本次 e2e 全脑 backward 后产生了 .grad（进入损失图）但不在当前
        step 所采用的优化器 opt 参数集内 → 梯度在算却从不被 step（断点根因）。

        做法：遍历"广阔候选池"（orchestrator 已知模块 + _extension_modules + bridge/
        core/global_space 命名参数），对每个参数判定：requires_grad 且 .grad 非空 且
        id 不在 opt 内。命中即白算 → 记录审计清单（_whitespace_grad_captures）+ 累计
        （_grad_diag_stats）+ 写入 gradient_merge_diag.log（_diag_merge_log）；若
        auto_heal 开启，把该参数引用并入 _whitespace_grad_params 并置空统一/全脑优化器
        缓存 → 下次 _ensure_unified_optimizer 重建时纳入（断点自动闭合）。

        幂等 + 无增长循环：白算被闭环（并入优化器后梯度被 step）不再触发。
        L8：任何异常仅记录降级，绝不阻塞训练主流程。
        """
        if not self._grad_diag:
            return
        if self._global_step <= 0 or self._global_step % self._grad_diag_interval != 0:
            return
        opt = opt or getattr(self, "_unified_optimizer", None)
        if opt is None:
            return
        try:
            opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
        except Exception:  # noqa: BLE001 — L8
            logger.debug("梯度白算诊断降级(opt 解析): skip")
            return
        try:
            # 广阔候选池：覆盖"新机制注册到 orchestrator 但漏登记统一优化器"的漏网场景
            named_pairs: List[tuple] = []
            bt = self._orchestrator
            if bt is not None:
                for _attr in ("model", "bridge", "vision_model", "audio_model",
                              "touch_model", "H"):
                    _m = getattr(bt, _attr, None)
                    if _m is not None and isinstance(_m, nn.Module):
                        for _pn, _p in _m.named_parameters():
                            named_pairs.append((f"{_attr}.{_pn}", _p))
                _ext = getattr(bt, "_extension_modules", {})
                if isinstance(_ext, dict):
                    for _ename, _emod in _ext.items():
                        if isinstance(_emod, nn.Module):
                            for _pn, _p in _emod.named_parameters():
                                named_pairs.append((f"ext.{_ename}.{_pn}", _p))
            # bridge / core / global_space 命名参数（不触发懒构建的轻量源）
            try:
                from common.L4_0_engines.cognitive.e2e_language_bridge import (
                    E2ELanguageBridge,
                )
                _br = E2ELanguageBridge.get_instance()
                for _pn, _p in _br.named_parameters():
                    named_pairs.append((f"bridge.{_pn}", _p))
            except Exception as e:
                logger.debug("_run_gradient_whitespace_diag 操作失败: %s", e)
            try:
                _core = self._resolve_core()
                if _core is not None:
                    for _pn, _p in _core.named_parameters():
                        named_pairs.append((f"core.{_pn}", _p))
            except Exception as e:
                logger.debug("_run_gradient_whitespace_diag 操作失败: %s", e)
            try:
                from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
                _gs = ConsciousnessRegistry.get_instance().global_space
                if _gs is not None:
                    if isinstance(_gs, nn.Module):
                        for _pn, _p in _gs.named_parameters():
                            named_pairs.append((f"gs.{_pn}", _p))
                    else:
                        for _attr in ("_state_vec_param", "input_proj", "hamiltonian"):
                            _m = getattr(_gs, _attr, None)
                            if isinstance(_m, torch.nn.Parameter):
                                named_pairs.append((f"gs.{_attr}", _m))
                            elif _m is not None and hasattr(_m, "named_parameters"):
                                for _pn, _p in _m.named_parameters():
                                    named_pairs.append((f"gs.{_attr}.{_pn}", _p))
            except Exception as e:
                logger.debug("_run_gradient_whitespace_diag 操作失败: %s", e)
            seen = set()
            ws_pairs: List[tuple] = []
            for _name, _p in named_pairs:
                if _p is None or not isinstance(_p, torch.nn.Parameter):
                    continue
                if id(_p) in opt_ids:
                    continue
                if id(_p) in seen:
                    continue
                if not getattr(_p, "requires_grad", False):
                    continue
                _g = getattr(_p, "grad", None)
                if _g is None:
                    continue
                seen.add(id(_p))
                ws_pairs.append((_name, _p))
            self._grad_diag_stats["runs"] += 1
            if not ws_pairs:
                return
            for _name, _p in ws_pairs:
                _gn = 0.0
                try:
                    _gn = float(_p.grad.detach().norm().item())
                except Exception:  # noqa: BLE001 — L8
                    _gn = 0.0
                self._whitespace_grad_captures.append({
                    "step": self._global_step,
                    "name": _name,
                    "numel": int(_p.numel()),
                    "grad_norm": _gn,
                })
            self._grad_diag_stats["captures"] += len(ws_pairs)
            self._diag_merge_log("gradient_whitespace",
                            f"step={self._global_step} 白算 {len(ws_pairs)} 参数: "
                            + ", ".join(f"{n}({p.numel()})" for n, p in ws_pairs[:12])
                            + (" ..." if len(ws_pairs) > 12 else ""))
            logger.warning(
                "梯度白算诊断: 发现 %d 参数进 e2e loss 图但不在统一优化器(断点) "
                "@step=%d -> %s", len(ws_pairs), self._global_step,
                "自愈中" if self._grad_diag_auto_heal else "仅记录")
            if self._grad_diag_auto_heal:
                # 自愈：并入候选并置空缓存 → 下次重建统一/全脑优化器时纳入（断点闭合）
                _new = [p for _n, p in ws_pairs
                        if not any(q is p for q in self._whitespace_grad_params)]
                if _new:
                    self._whitespace_grad_params.extend(_new)
                    self._grad_diag_stats["heals"] += len(_new)
                    self._unified_optimizer = None
                    self._whole_brain_optimizer = None
                    # [2026-09-13 三优化器并图] 一并置空合并优化器 + 绑定调度器：
                    # 自愈参数在 _discover_e2e_param_sources 的自愈合并段被纳入 →
                    # 下一步 _ensure_merged_optimizer 重建时即含新白算参数（断点闭合）。
                    self._merged_optimizer = None
                    self._merged_scheduler = None
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("梯度白算诊断降级(L8): %s", e)
