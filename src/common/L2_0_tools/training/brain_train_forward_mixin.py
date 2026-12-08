# -*- coding: utf-8 -*-
"""
BrainTrainChain 前向探测 Mixin — P168 代码长度治理提取

从 brain_train_chain.py 提取：
  - try_forward / _try_external / _reset_component_state
  - _train_method_of / _build_self_train_sensory / _drive_self_train / compute_batch_loss
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger("BrainTrainChain")


class BrainTrainForwardMixin:
    """脑区前向探测 Mixin：forward 尝试 + 自训练驱动 + batch loss"""

    def try_forward(self, name: str,
                    grad_enabled: bool = True) -> Tuple[Optional[Any], Optional[str]]:
        """驱动组件 forward：已缓存 recipe 则直接复用；否则探测（维度 × 形状 × 方法 × 输入形态）

        grad_enabled=False 用于训练前探测（no_grad，不建立 autograd 图，
        避免污染后续训练 backward 的 saved tensors 生命周期）。

        补丁 2026-08-19 接口适配：
          - 配置驱动 adapter 优先（清单 spec.adapter 声明多参数/特殊接口/不可训练）
          - 无 adapter 时走通用探测

        返回 (float 张量输出, None) 或 (None, 失败原因)
        """
        import torch
        inst = self._components.get(name)
        if inst is None:
            return None, "组件未激活"
        # ── 配置驱动 adapter（2026-08-19 接口适配）──
        adapter = self._specs.get(name, {}).get("adapter")
        if adapter:
            return self._apply_adapter(name, inst, adapter, grad_enabled)
        recipe = self._forward_recipe.get(name)
        if recipe is not None:
            try:
                t = self._apply_recipe(inst, recipe, grad_enabled)
                if t is not None and t.numel() > 0:
                    return t, None
            except Exception as e:  # noqa: BLE001 — recipe 失效，重新探测
                self._forward_recipe.pop(name, None)
                logger.debug("recipe 失效, 重新探测: %s — %s", name, e)
        # 探测：候选维度 × 候选形状/类型 × 候选方法 × 张量/dict 输入形态
        # [2026-08-19 维度自适应] 候选维度 = 参数推断维度（优先）+ 标准候选（兜底）
        last_err: Optional[str] = None
        probe_dims = list(dict.fromkeys(_infer_input_dims(inst) + _CANDIDATE_DIMS))
        ctx = torch.enable_grad() if grad_enabled else torch.no_grad()
        with ctx:
            for dim in probe_dims:
                for kind, x in _candidate_inputs(dim):
                    for method in _CALL_ORDERS:
                        fn = getattr(inst, method, None)
                        if fn is None:
                            continue
                        # 裸张量形态
                        try:
                            out = fn(x)
                            t = self._to_float_tensor(out)
                            if t is not None and t.numel() > 0:
                                self._forward_recipe[name] = (dim, method, None, kind)
                                return t, None
                        except Exception as e:  # noqa: BLE001 — 尝试下一候选
                            last_err = f"{type(e).__name__}: {e}"
                        # dict 形态（部分编码器接受 dict 输入）
                        for key in _DICT_KEYS:
                            try:
                                out = fn({key: x})
                                t = self._to_float_tensor(out)
                                if t is not None and t.numel() > 0:
                                    self._forward_recipe[name] = (dim, method, key, kind)
                                    return t, None
                            except Exception as e:  # noqa: BLE001
                                last_err = f"{type(e).__name__}: {e}"
        return None, last_err or "无匹配输入维度/接口"

    def _try_external(self, name: str, x: Any) -> Tuple[Optional[Any], Optional[str]]:
        """用外部真实输入驱动组件 forward（P0-2 身体数据路径）

        尝试 forward/encode/__call__ 方法，首次成功即返回。
        失败返回 (None, 原因) → 调用方回退 randn 模拟（不静默，报告标注）。
        """
        import torch
        inst = self._components.get(name)
        if inst is None:
            return None, "组件未激活"
        last_err: Optional[str] = None
        with torch.enable_grad():
            for method in _CALL_ORDERS:
                fn = getattr(inst, method, None)
                if fn is None:
                    continue
                try:
                    out = fn(x)
                    t = self._to_float_tensor(out)
                    if t is not None and t.numel() > 0:
                        return t, None
                except Exception as e:  # noqa: BLE001 — 尝试下一方法
                    last_err = f"{type(e).__name__}: {e}"
        return None, last_err or "外部输入无匹配方法"

    def _reset_component_state(self, name: str) -> None:
        """重置有状态组件（LIFNeuronArray/SpikingRNN 等）的内部状态

        必要性：有状态组件把上次 forward 的结果（如 hidden_state/membrane_potential，
        可能携带 grad_fn）作为下次 forward 输入 → 跨调用计算图连接，
        第二步 backward 会访问已释放的中间张量 → "backward through graph a second time"。
        每步 forward 前重置，保证每个 batch 独立建图。

        [P296] 增强：除 reset_state() 外，额外检测常见有状态属性名并 detach，
        覆盖未实现 reset_state() 的组件。
        """
        import torch as _torch_p296
        inst = self._components.get(name)
        if inst is None:
            return
        reset = getattr(inst, "reset_state", None)
        if callable(reset):
            try:
                reset()
            except Exception as e:  # noqa: BLE001 — 重置失败不阻断
                logger.debug("组件状态重置失败(忽略): %s — %s", name, e)
        # [P296] 通用有状态属性 detach：防止携带 grad_fn 的内部状态跨步连接计算图
        _state_attrs = (
            "hidden_state", "hidden", "h", "prev_hidden",
            "prev_output", "last_output", "prev_out",
            "state", "states", "cell_state", "c",
            "memory", "memories", "context",
            "membrane_potential", "v_mem", "v",
            "spikes", "spike_history", "prev_spikes",
            "recurrent_state", "rnn_state", "lstm_state",
        )
        for _attr in _state_attrs:
            _val = getattr(inst, _attr, None)
            if isinstance(_val, _torch_p296.Tensor) and _val.requires_grad:
                try:
                    _val.detach_()
                except Exception as e:
                    logger.warning("_reset_component_state 操作失败: %s", e)
            elif isinstance(_val, (list, tuple)):
                for _i, _item in enumerate(_val):
                    if isinstance(_item, _torch_p296.Tensor) and _item.requires_grad:
                        try:
                            _item.detach_()
                        except Exception as e:
                            logger.warning("_reset_component_state 操作失败: %s", e)

    # ── [2026-08-27 B 模式自训练] 组件内部 backward 的自训练 step 调度 ──

    def _train_method_of(self, name: str) -> Optional[str]:
        """读取组件声明的 B 模式自训练方法名（adapter.train_method），无则 None"""
        spec = self._specs.get(name, {}) or {}
        adapter = spec.get("adapter") or {}
        m = adapter.get("train_method")
        return str(m) if m else None

    def _build_self_train_sensory(self, adapter: Dict[str, Any],
                                  inst: Any) -> Optional[Any]:
        """为 B 模式构建 sensory 输入 torch 张量（train_sensory_step 首参，带 batch 维）。

        规则（适配 adapter.kind/dim，缺省 2d_float）：
          - dim 缺省/auto → 参数推断首个维度，兜底 64
          - kind 缺省 2d_float（(B,D) 实值张量，符合 _sensory_to_obs_np 契约）
            可被 np_hw3 等 numpy 形态覆盖（转 torch）
          - numpy → torch.from_numpy；1 维 → 补 batch 维
        """
        import torch
        dim = adapter.get("dim")
        if dim in (None, "auto", ""):
            inferred = _infer_input_dims(inst)
            dim = inferred[0] if inferred else 64
        dim = int(dim)
        kind = adapter.get("kind", "2d_float")
        inputs = {k: v for k, v in _candidate_inputs(dim)}
        x = inputs.get(kind)
        if x is None:  # 不能用 <tensor> or <tensor>（多元素 tensor 真值判断会抛 RuntimeError）
            x = inputs.get("2d_float")
        if x is None:
            return None
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(np.asarray(x, dtype=np.float32))
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float32)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return x.float()

    def _drive_self_train(self,
                          batch_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """[2026-08-27 B 模式自训练] 驱动组件内部 backward 的自训练 step。

        **契约（归档 §10.5 B 模式）**：
          - A 模式：组件 forward 返回 tensor loss → 系统统一 backward + step
          - B 模式：组件自负 backward（如 train_sensory_step 内部 backward() + clip_grad_norm_），
            返回 float metrics dict → 系统**只统一 optimizer.step()**（不重复 backward，避免双重 step）

        **时序约束**：必须在 optimizer.zero_grad() 之后、optimizer.step() 之前调用——
          零梯度清空后本方法触发组件内部 backward 填充 grad，随后统一 step 才会生效。
          若在 zero_grad 之前调用，grad 会被清空（本步自训练失效）。

        返回 {ok, fail, metrics, driven}；单组件失败跳过（L8），不阻断其余组件。
        """
        import torch
        targets = list(self._self_train_ok) if batch_names is None else batch_names
        ok: List[str] = []
        fail: Dict[str, str] = {}
        metrics: Dict[str, Dict[str, float]] = {}
        with torch.enable_grad():
            for name in targets:
                if name not in self._self_train_ok:
                    continue
                inst = self._components.get(name)
                if inst is None:
                    fail[name] = "组件未激活"
                    continue
                method = self._train_method_of(name) or "train_sensory_step"
                fn = getattr(inst, method, None)
                if fn is None:
                    fail[name] = f"train_method 方法不存在: {method}"
                    continue
                adapter = (self._specs.get(name, {}) or {}).get("adapter") or {}
                try:
                    sensory = self._build_self_train_sensory(adapter, inst)
                    if sensory is None:
                        fail[name] = "无法构造 sensory 输入"
                        continue
                    out = fn(sensory)  # 组件内部 forward→loss→backward→clip，返回 metrics
                    ok.append(name)
                    m: Dict[str, float] = {}
                    if isinstance(out, dict):
                        for k, v in out.items():
                            if isinstance(v, (int, float)):
                                m[str(k)] = float(v)
                    elif isinstance(out, (int, float)):
                        m["loss"] = float(out)
                    metrics[name] = m
                except Exception as e:  # noqa: BLE001 — L8 单组件失败跳过
                    fail[name] = f"{type(e).__name__}: {e}"
        self._last_self_train_metrics = metrics
        return {"ok": ok, "fail": fail, "metrics": metrics, "driven": len(ok)}

    # ── 批次 loss ──

    def compute_batch_loss(self, batch_names: List[str],
                           target: Optional[float] = None,
                           external_map: Optional[Dict[str, Tuple[str, Any]]] = None
                           ) -> Tuple[Optional[Any], Dict[str, Any]]:
        """计算一批组件的联合 loss（各组件独立 forward，MSE 对齐目标）

        external_map: 真实数据外部输入 {组件名: (kind, tensor)}（P0-2 身体数据路径），
                      有则优先用真实输入，失败回退 randn 模拟（不静默，报告标注）。

        [2026-08-19 系统论诊断①] 训练目标配置驱动（替代统一常数 0.5）：
          组件 spec（brain_trainable_components.yaml）可声明
            train_target: float        训练目标值（缺省 0.5 零回归）
            train_target_mode: str     constant（固定值，默认）| input_norm
                                       （跟随输入强度=sigmoid(输入均值)，感知保真——
                                       需外部真实输入，无则回退 constant）
          全局 target 参数为 None 时按 spec 解析（全链默认 0.5 不变）。

        返回 (loss 张量, 状态 dict)：
          - status["ok"]: List[str]  成功 forward 并计入 loss 的组件
          - status["fail"]: Dict[str, str]  forward 失败的组件及原因
        """
        import torch
        import torch.nn.functional as F
        total = torch.zeros((), dtype=torch.float32)
        ok: List[str] = []
        fail: Dict[str, str] = {}
        for name in batch_names:
            self._reset_component_state(name)  # 每步重置有状态组件（防跨步图泄漏）
            if name in self._not_trainable:  # 登记跳过（无 forward 实现），不计 fail
                continue
            if name in self._self_train_ok:  # [2026-08-27 B 模式] 组件内部 backward，由 _drive_self_train 驱动
                continue
            out, err = None, None
            x_in = None  # 外部输入（input_norm 模式的目标来源）
            # P0-2: 真实身体数据优先（有匹配输入时）
            if external_map and name in external_map:
                x_in = external_map[name][1]
                out, err = self._try_external(name, x_in)
                if out is None:
                    self._last_batch_meta.setdefault("external_fallback", []).append(name)
            if out is None:
                out, err = self.try_forward(name)
            if out is None:
                fail[name] = err or "forward 失败"
                self._forward_failed[name] = fail[name]
                continue
            # [系统论诊断①] 配置驱动训练目标（constant / input_norm / utility）
            spec = self._specs.get(name, {}) or {}
            t_mode = str(spec.get("train_target_mode") or "constant")
            # [P817] β·Utility 生产 kill switch：配置化把指定组件 train_target_mode 运行时
            #   强制为 "utility"（=UtilitySignal.recent_mean() 动态标量 target，走下方 L306-316
            #   既有分支）。默认 utility_target_enabled=false → 不干预，组件按自身 spec 解析（零回归）。
            #   配置缓存到 self（load_yaml_config 每次重读文件，热路径防重复 I/O）；L8 异常降级。
            try:
                if getattr(self, "_p817_cfg", None) is None:
                    from common.L3_0_base.config.config_router import (
                        load_yaml_config as _p817_lc)
                    self._p817_cfg = (
                        (_p817_lc("unified_training") or {}).get("p817", {}) or {})
                if bool(self._p817_cfg.get("utility_target_enabled", False)):
                    if name in set(
                            self._p817_cfg.get("utility_target_components", []) or []):
                        t_mode = "utility"
            except Exception as e:
                logger.warning("compute_batch_loss 操作失败: %s", e)
            if target is not None:
                t_val = float(target)
            else:
                t_val = float(spec.get("train_target") or 0.5)
            if t_mode == "utility":
                # [自然选择目标函数涌现专项] target = 环境效用均值（组件学"输出反映
                # 环境效用"→ 功能从共享效用压力自然分化；L8 信号池空回退常数）
                try:
                    from common.L4_0_engines.cognitive.utility_signal import (
                        UtilitySignal)
                    _u = UtilitySignal.get_instance().recent_mean()
                    if _u is not None:
                        t_val = float(_u)
                except Exception as e:
                    logger.warning("compute_batch_loss 操作失败: %s", e)
            elif t_mode == "action_outcome":
                # [2026-08-19 行动后果感知专项] target = 行动后果源均值
                # （物理引擎学"输出反映行动改变了环境多少"——"做了学得到结果"；
                # 定向取 action_outcome 源，不被其他效用源稀释；L8 空池回退常数）
                try:
                    from common.L4_0_engines.cognitive.utility_signal import (
                        UtilitySignal)
                    _a = UtilitySignal.get_instance().source_mean("action_outcome")
                    if _a is not None:
                        t_val = float(_a)
                except Exception as e:
                    logger.warning("compute_batch_loss 操作失败: %s", e)
            elif t_mode == "input_norm" and x_in is not None:
                try:
                    t_val = float(torch.sigmoid(
                        torch.as_tensor(x_in, dtype=torch.float32).abs().mean()).item())
                except Exception as e:
                    logger.warning("compute_batch_loss 操作失败: %s", e)
            target_t = torch.full_like(out, t_val)
            total = total + F.mse_loss(out, target_t)
            # [2026-08-21 想象语义锚] 组件可声明额外可微损失（如感知编码回环锚）
            # 并入同一张图（merge_loss_into_main）——主链与语义锚协同，不单独训练
            inst = self._components.get(name)
            extra_fn = getattr(inst, "get_extra_loss", None)
            if callable(extra_fn):
                try:
                    extra = extra_fn()
                    if extra is not None and getattr(extra, "requires_grad", False):
                        total = total + extra
                except Exception as e:
                    logger.warning("compute_batch_loss 操作失败: %s", e)
            ok.append(name)
            self._forward_ok.add(name)  # 参与训练（梯度覆盖目标）
        if not ok:
            return None, {"ok": ok, "fail": fail}
        return total, {"ok": ok, "fail": fail}
