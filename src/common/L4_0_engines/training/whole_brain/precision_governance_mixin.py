# -*- coding: utf-8 -*-
"""PrecisionGovernanceMixin — 逐叶子 fp16 cast 精度治理（P748 第3档，P168 Mixin 拆分）

创建背景：
    P748 探针（精度敏感度探针报告）结论「有条件 GO」：fp16 前向 rel L2≈2e-4、
    梯度差 0.047%、80 步 loss 贴合收敛。本 Mixin 落实「逐叶子 fp16 cast」机制，
    默认关（precision.enabled=false），重启后生产 N 步对照确认无回归才开。

机制语义（tmp 实证，torch 2.14.1+xpu，CPU）：
    1. cast 原地换数据不改对象：`p.data = p.data.half()` → Parameter 对象 id(p) 不变，
       P366 三条优化器参数收集路径的 id(p)/data_ptr 去重逻辑不破坏；
    2. `p.grad_dtype = torch.float32`（torch 官方混合精度杠杆）→ backward 产出 fp32 grad；
    3. 前向 upcast 包装：被 cast 的 Linear/Conv 模块 forward 内 .float() 升回 fp32 计算
       → 保持整张 fp32 计算图契约（实测裸 cast 会在第一个 matmul 崩：
       "mat1 and mat2 must have the same dtype"）；
    4. Adam state 预填 fp32：优化器 state 懒初始化（len(state)==0 才分配 zeros_like(p)，
       fp16 参数会分配 fp16 state）之前，显式预填 fp32 zeros → 首步 step 时 torch 见
       len(state)>0 跳过分配，exp_avg/exp_avg_sq 锁 fp32（训练动量不降级，硬约束）。

    实测反例（如实记录，规则 Q）：
      - p=fp16 + grad=fp16 + state=fp32 → step() 报错（"expected dtype float but got Half"）；
      - p=fp16 起步不设 grad_dtype → grad 跟随 fp16 → 同样报错；
      - 预建 fp32 grad 缓冲 → torch 拒绝（grad_dtype 必须匹配参数）；
      - 唯一可行组合 = 本 Mixin 四件套（cast + grad_dtype=fp32 + upcast forward + fp32 state）。

白名单护栏（探针要求）：
    - cast 目标仅限配置 cast_targets（Linear/Conv*）的 weight；
    - skip_whitelist：LayerNorm/GroupNorm/RMSNorm 仿射、`_state_param` 4D 状态张量、
      非浮点/不可降算子参数——一律不 cast；
    - component_skip：组件 id 级跳过名单（生产对照发现敏感组件时登记）。

防御边界（L6 不许静默）：
    - precision.enabled != true → 直接返回（零生效）；
    - 配置 component_skip 引用不存在的组件 id → ValueError 显式报错；
    - 优化器尚未构建时 cast → state 预填延迟到 build_unified_optimizer 收尾再调
      （幂等：_precision_weights_casted 标志）。

合规边界（P145）：
    - 不改 TrainableComponent 接口 / train_step 签名 / 优化器构建代码；
    - 装配层对已入表组件的 weight 做 dtype 治理，组件 forward 经实例级包装保持契约；
    - 不建独立模块/训练器/补丁脚本；tmp 单测用后删。

作者：豆包 Doubao · 子智能体 o_000E221SpjA
生成方式：AI 生成
生成模型：豆包（版本不可见，诚实约束）
生成日期：2026-10-16
工具来源：豆包
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Set

import torch
import torch.nn as nn
import torch.nn.functional as F

_logger = logging.getLogger("WholeBrainTrainingEngine")


class PrecisionGovernanceMixin:
    """逐叶子 fp16 cast 精度治理 Mixin：装配期按配置对 Linear/Conv 权重降 fp16，
    同时锁 grad_dtype/Adam state 为 fp32，前向 upcast 保持计算图契约。"""

    def _apply_precision_governance(self) -> None:
        """先建后连：组件全部入表后调用（优化器可能尚未构建→幂等两段式）。

        第一段（权重 cast）：只跑一次（_precision_weights_casted 标志）；
        第二段（Adam state fp32 预填）：每次调用都跑，优化器存在即补。
        [P985 联动] 本方法同时是「精度/硬件/算力三机制自适应闭环」的装配期入口：
        - 决策器（AdaptivityCoordinator）产出 AdaptivePlan 缓存到 self._adaptive_plan；
        - 算子后端按 plan.kernel_backend 对齐（sync_kernel_backend，auto→probe 判硬件）；
        - 精度档位双重门控：人工开关（enabled）+ 自适应许可（allows_fp16_weights），
          默认行为零变化（本机决策=fp32，enabled=false 时仍直接返回）。
        """
        # [P985] 自适应决策：缓存 plan + 算子分发对齐（纯决策，无副作用）
        try:
            from common.L2_0_tools.hardware.adaptivity import AdaptivityCoordinator
            _coord = AdaptivityCoordinator.get_instance()
            self._adaptive_plan = _coord.decide()
            _coord.sync_kernel_backend(self._adaptive_plan)
            _logger.info(
                "[P985] 自适应计划: precision=%s kernel=%s weight_load=%s",
                self._adaptive_plan.precision,
                self._adaptive_plan.kernel_backend,
                self._adaptive_plan.weight_load_dtype)
        except Exception as _ae:  # noqa: BLE001 — 决策不可用不阻断（零行为变化）
            _logger.debug("[P985] 自适应决策不可用（零行为变化）: %s", _ae)

        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config("precision_governance") or {}
        except Exception as _ce:  # noqa: BLE001
            _logger.warning("[P748-3] 配置路由不可用，精度治理跳过: %s", _ce)
            return

        pcfg = cfg.get("precision", {}) or {}
        if not bool(pcfg.get("enabled", False)):
            # 默认关：硬约束，零生效
            return

        # [P985] 双重门控：人工开关已开，还需自适应许可（能力/档位判定）
        try:
            from common.L2_0_tools.hardware.adaptivity import AdaptivityCoordinator
            if not AdaptivityCoordinator.get_instance().allows_fp16_weights():
                _logger.info(
                    "[P985] 精度治理 enabled 但自适应许可未通过（档位非 fp16_weights），跳过 cast")
                return
        except Exception as _ae2:  # noqa: BLE001 — 许可判定失败按原配置执行
            _logger.debug("[P985] 自适应许可判定失败，按原配置执行: %s", _ae2)

        if not getattr(self, "_precision_weights_casted", False):
            self._precision_cast_weights(pcfg)

        # 第二段：优化器已构建则补 fp32 state 预填（未构建则等 build_unified_optimizer 收尾再调）
        self._precision_governance_ensure_fp32_state()

    def _precision_cast_weights(self, pcfg: Dict[str, Any]) -> None:
        """第一段：遍历训练组件，对 cast_targets 模块 weight 做 fp16 cast。"""
        targets = {str(t) for t in (pcfg.get("cast_targets") or [])}
        skip_types = {str(s) for s in (pcfg.get("skip_whitelist") or [])}
        skip_comps = set(pcfg.get("component_skip") or [])

        comps: Dict[str, Any] = getattr(self, "_trainable_components", {}) or {}
        # 防御：component_skip 引用不存在的组件 id → 显式报错（L6）
        unknown = sorted(c for c in skip_comps if c not in comps)
        if unknown:
            raise ValueError(
                f"[P748-3] precision.component_skip 引用未装配组件: {unknown}"
                f"（治理配置不得指向未装配组件，L6 显式报错）")

        casted_ids: Set[int] = set()
        casted_mods = []
        for tid, comp in comps.items():
            if tid in skip_comps or comp is None:
                continue
            if not hasattr(comp, "named_modules"):
                continue
            for mod_name, mod in comp.named_modules():
                if type(mod).__name__ not in targets:
                    continue
                # 白名单：模块路径含 skip_types 段（_state_param/LN 名段）→ 跳过
                if any(seg and seg in mod_name for seg in skip_types):
                    continue
                w = getattr(mod, "weight", None)
                if w is None or not isinstance(w, torch.Tensor):
                    continue
                if w.dtype != torch.float32:
                    continue  # 非 fp32 不动
                # ① grad_dtype=fp32（官方杠杆）；② 原地换数据（id 不变）；③ upcast 包装
                w.grad_dtype = torch.float32
                w.data = w.data.half()
                casted_ids.add(id(w))
                self._wrap_module_upcast_forward(mod)
                casted_mods.append(f"{tid}.{mod_name}")

        self._precision_cast_param_ids = casted_ids
        self._precision_weights_casted = True
        _logger.info(
            "[P748-3] fp16 cast 完成: %d 个 Linear/Conv 模块, %d 个参数（enabled=%s）",
            len(casted_mods), len(casted_ids), pcfg.get("enabled"))

    def _precision_governance_ensure_fp32_state(self) -> None:
        """第二段：对已 cast 的 fp16 参数，在优化器 state 首次分配前预填 fp32。

        torch Adam 懒初始化：len(state)==0 时才分配 zeros_like(p)（跟随参数 dtype=fp16）；
        预填 fp32 后 len(state)>0 → 首步跳过分配，state 锁 fp32（硬约束：训练动量不降级）。
        """
        casted_ids: Set[int] = set(getattr(self, "_precision_cast_param_ids", set()) or set())
        # [P0-lm] 合并组件级 fp16 驻留出参（如 FourHeadLanguageModel.fp16_resident_weights）：
        # 组件在 __init__ 内 cast，全局 P985(enabled=false) 不跑 _precision_cast_weights，
        # 但其 casted 参数 id 仍须由本收尾统一预填 fp32 Adam state，否则首步落成 fp16 报错。
        try:
            for _comp in (getattr(self, "_trainable_components", {}) or {}).values():
                _getter = getattr(_comp, "get_fp16_cast_param_ids", None)
                if callable(_getter):
                    try:
                        casted_ids |= set(_getter() or set())
                    except Exception as e:  # noqa: BLE001 — 单组件取 id 失败不阻断预填
                        _logger.warning("_precision_governance_ensure_fp32_state 执行失败: %s", e)
        except Exception as e:  # noqa: BLE001
            _logger.warning("_precision_governance_ensure_fp32_state 执行失败: %s", e)
        if not casted_ids:
            return  # 权重未 cast（治理未启用且无组件级 fp16 驻留）→ 无事可做
        filled = 0
        for opt_name in ("optimizer", "_unified_optimizer"):
            opt = getattr(self, opt_name, None)
            if opt is None:
                continue
            for grp in opt.param_groups:
                for p in grp["params"]:
                    if id(p) not in casted_ids:
                        continue
                    st = opt.state[p]
                    if len(st) == 0:
                        st["step"] = torch.tensor(0.0)
                        st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                        filled += 1
        if filled:
            _logger.info("[P748-3] Adam state fp32 预填 %d 个参数组", filled)

    @staticmethod
    def _wrap_module_upcast_forward(mod: nn.Module) -> None:
        """给 Linear/Conv 模块装实例级 forward：计算时 weight .float() 升回 fp32。

        实测：裸 cast fp16 后 forward 在第一个 matmul 崩（输入 fp32 vs 权重 fp16）；
        upcast 包装保持 fp32 计算图契约（权重存储仍 fp16，resident 省内存不丢）。
        """
        if getattr(mod, "_precision_upcast_wrapped", False):
            return
        if isinstance(mod, nn.Linear):
            def forward(x, _m=mod):
                return F.linear(x, _m.weight.float(),
                                _m.bias.float() if _m.bias is not None else None)
        elif isinstance(mod, nn.Conv1d):
            def forward(x, _m=mod):
                return F.conv1d(x, _m.weight.float(),
                                _m.bias.float() if _m.bias is not None else None,
                                _m.stride, _m.padding, _m.dilation, _m.groups)
        elif isinstance(mod, nn.Conv2d):
            def forward(x, _m=mod):
                return F.conv2d(x, _m.weight.float(),
                                _m.bias.float() if _m.bias is not None else None,
                                _m.stride, _m.padding, _m.dilation, _m.groups)
        elif isinstance(mod, nn.Conv3d):
            def forward(x, _m=mod):
                return F.conv3d(x, _m.weight.float(),
                                _m.bias.float() if _m.bias is not None else None,
                                _m.stride, _m.padding, _m.dilation, _m.groups)
        else:
            return
        mod.forward = forward
        mod._precision_upcast_wrapped = True
