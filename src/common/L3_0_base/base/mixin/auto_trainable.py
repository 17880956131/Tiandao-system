# -*- coding: utf-8 -*-
"""
auto_trainable.py — 可训练组件自动接入 Mixin（L3 基础层）

金字塔沉积：基类在上，具体在下。
  L3: AutoTrainableMixin（通用能力：自动发现/接线/收集参数/训练）
  L4: WholeBrainAutoTrainableMixin（特化：认知矩阵装配器层面的扫描和适配）

设计原则：
  - 通用逻辑在 L3，可被任何模块复用
  - 特化逻辑在 L4，针对具体宿主类扩展
  - 新增可训练组件只需声明 _tiandao_meta.trainable=True，零代码接入
"""

from __future__ import annotations

import logging
from typing import Dict, List, Any, Optional

import numpy as np

_logger = logging.getLogger("AutoTrainable")


class _WarmupCosineScheduler:
    """Warmup + CosineAnnealing 学习率调度器。

    前 warmup_steps 步线性升温 0 → base_lr，
    之后按余弦退火 base_lr → eta_min。
    """

    def __init__(self, optimizer, warmup_steps: int = 50,
                 total_steps: int = 1000, eta_min: float = 1e-6,
                 base_lr: float = 1e-3):
        self.optimizer = optimizer
        self.warmup_steps = max(1, warmup_steps)
        self.total_steps = max(warmup_steps + 1, total_steps)
        self.eta_min = eta_min
        self.base_lr = base_lr
        self._step = 0

    def step(self):
        import math
        self._step += 1

        if self._step <= self.warmup_steps:
            # 线性 warmup
            lr = self.base_lr * self._step / self.warmup_steps
        else:
            # cosine annealing
            progress = (self._step - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps)
            progress = min(1.0, progress)
            lr = self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (
                1 + math.cos(math.pi * progress))

        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def get_last_lr(self) -> float:
        if self.optimizer.param_groups:
            return self.optimizer.param_groups[0]["lr"]
        return 0.0


class AutoTrainableMixin:
    """可训练组件自动接入 Mixin（通用版，L3 基础层）。

    提供 5 个核心能力：
      1. _auto_collect_trainables() — 自动发现 trainable=True 的组件
      2. _auto_wire_components()     — 按 auto_wire 规则自动接线
      3. _auto_build_optimizer()     — 统一收集参数，构建 AdamW optimizer
      4. _auto_tick_trainables()     — 按 call_method/call_interval 自动调用 forward
      5. _auto_train_step()          — 按 train_method/train_interval 自动训练

    子类（L4）可重写：
      - _collect_extra_trainables() — 追加特定宿主的组件（如 _neurotransmitter/_brain_fluid）
      - _call_trainable()           — 针对特定组件的智能参数适配
      - _resolve_wire_target()      — 针对特定宿主的接线目标解析
    """

    def _auto_collect_trainables(self) -> Dict[str, Dict[str, Any]]:
        """自动扫描，收集所有可训练组件。

        扫描范围（通用）：
          1. self 上以 _ 开头的 nn.Module 子类属性
          2. 注册表（self._reg，如果有）中预加载的可训练组件
          3. 子类通过 _collect_extra_trainables() 追加的组件

        可训练性判断（优先级从高到低）：
          1. 显式声明 _tiandao_meta.trainable = True → 采用声明的配置
          2. 显式声明 _tiandao_meta.trainable = False → 跳过
          3. 未声明，但组件是 nn.Module 且有 requires_grad=True 的参数 → 自动推断

        Returns:
            {component_name: {"instance": obj, "meta": dict, "step_count": 0}}
        """
        collected: Dict[str, Dict[str, Any]] = {}

        def _infer_trainable_meta(instance: Any, default_name: str = "") -> Optional[Dict[str, Any]]:
            """推断组件是否可训练，返回 meta 字典；不可训练返回 None"""
            import torch.nn as nn

            meta = getattr(instance, "_tiandao_meta", {})

            if meta.get("trainable", False):
                return meta
            if meta.get("trainable", None) is False:
                return None

            if not isinstance(instance, nn.Module):
                return None

            has_trainable_params = any(
                p.requires_grad for p in instance.parameters()
            )
            if not has_trainable_params:
                return None

            call_method = ""
            train_method = ""
            for candidate in ("forward", "__call__", "tick", "encode", "process"):
                if hasattr(instance, candidate):
                    call_method = candidate
                    break
            for candidate in ("train_sensory_step", "train_step", "training_step"):
                if hasattr(instance, candidate):
                    train_method = candidate
                    break

            inferred = dict(meta) if meta else {}
            inferred.setdefault("name", default_name)
            inferred.setdefault("trainable", True)
            inferred.setdefault("call_method", call_method)
            inferred.setdefault("call_interval", 1)
            inferred.setdefault("train_method", train_method)
            inferred.setdefault("train_interval", 5)
            inferred.setdefault("_inferred", True)
            return inferred

        # 1. 通用扫描：self 上的 nn.Module 子类属性
        try:
            import torch.nn as nn
            for attr_name in dir(self):
                if attr_name.startswith("_") and not attr_name.startswith("__"):
                    try:
                        attr = getattr(self, attr_name, None)
                    except Exception:
                        continue
                    if isinstance(attr, nn.Module):
                        meta = _infer_trainable_meta(attr, default_name=attr_name.lstrip("_"))
                        if meta is not None:
                            collected[attr_name.lstrip("_")] = {
                                "instance": attr,
                                "meta": meta,
                                "step_count": 0,
                            }
        except Exception as e:
            _logger.debug("_auto_collect_trainables 操作失败: %s", e)

        # 2. 注册表预加载组件
        if hasattr(self, "_reg") and self._reg is not None:
            try:
                for comp_name, info in self._reg.list_all().items():
                    preloaded = self._reg.get_preloaded(comp_name)
                    if preloaded is None:
                        continue
                    meta = _infer_trainable_meta(preloaded, default_name=comp_name)
                    if meta is None:
                        continue
                    key = f"reg_{comp_name}"
                    if key not in collected:
                        collected[key] = {
                            "instance": preloaded,
                            "meta": meta,
                            "step_count": 0,
                        }
            except Exception as e:
                _logger.debug("_auto_collect_trainables 操作失败: %s", e)

        # 3. 子类追加（特化）
        extra = self._collect_extra_trainables()
        for k, v in extra.items():
            if k not in collected:
                collected[k] = v

        # 4. 写入实例状态（供 _auto_tick_trainables / _auto_train_step 使用）
        self._auto_trainables = collected

        # 5. 自动接线
        self._auto_wire_components(collected)

        # 6. 构建 optimizer
        self._auto_build_optimizer(collected)

        _logger.info("自动收集可训练组件: %d 个 — %s",
                     len(collected), list(collected.keys()))
        return collected

    def _collect_extra_trainables(self) -> Dict[str, Dict[str, Any]]:
        """子类重写：追加特定宿主的 trainable 组件。

        返回格式同 _auto_collect_trainables。
        """
        return {}

    def _auto_wire_components(self, collected: Dict[str, Dict[str, Any]]):
        """按 _tiandao_meta.auto_wire 规则自动调用 bind_xxx 方法。

        auto_wire 格式: ["bind_upper_matrix:target_name", "bind_lower_matrix:target_name"]
        """
        for name, entry in collected.items():
            instance = entry["instance"]
            meta = entry["meta"]
            wire_rules = meta.get("auto_wire", [])
            if not wire_rules:
                continue

            for rule in wire_rules:
                try:
                    if ":" in rule:
                        method_name, target_name = rule.split(":", 1)
                    else:
                        method_name = rule
                        target_name = None

                    method = getattr(instance, method_name, None)
                    if method is None:
                        continue

                    target = self._resolve_wire_target(target_name)
                    if target is not None:
                        method(target)
                        _logger.debug("自动接线: %s.%s(%s)", name, method_name, target_name)
                except Exception as e:
                    _logger.debug("自动接线失败 %s.%s: %s", name, rule, e)

    def _resolve_wire_target(self, target_name: Optional[str]) -> Any:
        """解析接线目标对象（通用版）。

        子类可重写以支持更多目标。
        """
        if target_name is None:
            return None

        # 1. 从 self 属性解析
        if hasattr(self, target_name):
            return getattr(self, target_name)

        # 2. 从注册表解析
        if hasattr(self, "_reg") and self._reg is not None:
            try:
                preloaded = self._reg.get_preloaded(target_name)
                if preloaded is not None:
                    return preloaded
            except Exception as e:
                _logger.debug("_resolve_wire_target 操作失败: %s", e)

        return None

    def _auto_build_optimizer(self, collected: Dict[str, Dict[str, Any]]):
        """从所有可训练组件收集参数，构建统一 AdamW optimizer + 学习率调度器。

        调度策略：Warmup（前 warmup_steps 步线性升温）→ CosineAnnealing。
        """
        import torch

        all_params = []
        seen_ids = set()

        for name, entry in collected.items():
            instance = entry["instance"]
            meta = entry.get("meta", {})
            train_method = meta.get("train_method", "")
            if not train_method:
                # [P0-B17 联动断点修复] 无训练入口（train_sensory_step/train_step/
                # training_step）的组件不入 optimizer——此前"收编但不训练"梯度恒
                # None，覆盖报告误导。如实记录为未接入训练。
                self._auto_stats.setdefault("no_train_method", 0)
                self._auto_stats["no_train_method"] += 1
                self._no_train_component_names = getattr(
                    self, "_no_train_component_names", set())
                self._no_train_component_names.add(name)
                continue
            if hasattr(instance, "parameters"):
                for p in instance.parameters():
                    if p.requires_grad and id(p) not in seen_ids:
                        seen_ids.add(id(p))
                        all_params.append(p)

        if all_params:
            # 训练超参数（可被子类通过属性覆盖）
            lr = getattr(self, "_train_lr", 1e-3)
            weight_decay = getattr(self, "_train_weight_decay", 1e-5)
            warmup_steps = getattr(self, "_train_warmup_steps", 50)
            total_steps = getattr(self, "_train_total_steps", 1000)
            eta_min = getattr(self, "_train_eta_min", 1e-6)

            self._auto_optimizer = torch.optim.AdamW(
                all_params, lr=lr, weight_decay=weight_decay,
            )

            # 构建Warmup + CosineAnnealing 调度器
            self._auto_scheduler = _WarmupCosineScheduler(
                optimizer=self._auto_optimizer,
                warmup_steps=warmup_steps,
                total_steps=total_steps,
                eta_min=eta_min,
                base_lr=lr,
            )

            _logger.info(
                "自动构建 optimizer: %d 个可训练参数, lr=%g, warmup=%d, total=%d",
                len(all_params), lr, warmup_steps, total_steps,
            )
        else:
            self._auto_optimizer = None
            self._auto_scheduler = None

        self._auto_train_step_count = 0

    def _auto_tick_trainables(self, stimulus_intensity: float,
                              state: Dict[str, Any]) -> Dict[str, Any]:
        """自动调用所有可训练组件的 forward/tick。

        根据 _tiandao_meta.call_method 和 call_interval 决定调用方式和频率。
        调用结果写入 state["auto_{name}"]。
        """
        if not hasattr(self, "_auto_trainables") or not self._auto_trainables:
            return {}

        results = {}

        for name, entry in self._auto_trainables.items():
            instance = entry["instance"]
            meta = entry["meta"]
            entry["step_count"] += 1
            step = entry["step_count"]

            interval = meta.get("call_interval", 1)
            if interval > 1 and step % interval != 0:
                continue

            call_method = meta.get("call_method", "forward")
            if call_method == "__call__":
                call_method = "forward"

            method = getattr(instance, call_method, None)
            if method is None:
                method = getattr(instance, "forward", None)
                if method is None:
                    continue

            try:
                result = self._call_trainable(
                    instance, method, meta, stimulus_intensity, state,
                )
                if result is not None:
                    results[name] = result
                    state[f"auto_{name}"] = result
            except Exception as e:
                _logger.debug("自动调用 %s.%s 失败: %s", name, call_method, e)

        return results

    def _call_trainable(self, instance: Any, method: Any, meta: Dict[str, Any],
                        stimulus_intensity: float,
                        state: Dict[str, Any]) -> Any:
        """调用组件的 forward/tick（通用版）。

        子类重写以支持更多组件的智能参数适配。
        默认尝试：sensory_tensor → emotion_vec → 无参调用。
        """
        import torch

        # P34-6: 训练时（梯度启用）使用可训练张量（不 detach）；推理时使用 numpy 版本
        ld = getattr(self, "_learnable_defaults", None)
        if ld is not None and torch.is_grad_enabled():
            sensory_tensor = ld.sensory.unsqueeze(0).float()
        else:
            if ld is not None:
                sensory_vec = ld.sensory.detach().cpu().numpy().astype(np.float32).copy()
            else:
                sensory_vec = np.zeros(64, dtype=np.float32)
            for k, v in state.items():
                if isinstance(v, np.ndarray) and v.size > 0:
                    flat = v.flatten()[:64]
                    sensory_vec[:len(flat)] = flat
                    break
            sensory_tensor = torch.from_numpy(sensory_vec).unsqueeze(0).float()
            sensory_tensor.requires_grad_(True)

        # 通用尝试：直接传 sensory_tensor
        try:
            return method(sensory_tensor)
        except Exception as e:
            _logger.debug("_call_trainable 操作失败: %s", e)

        # 回退：传 emotion_vec
        emotion_vec = state.get("emotion_vector")
        if emotion_vec is None:
            if ld is not None and torch.is_grad_enabled():
                # 训练路径：直接用张量保梯度
                emotion_vec = ld.emotion.clone()
            elif ld is not None:
                emotion_vec = ld.emotion.detach().cpu().numpy().astype(np.float32)
            else:
                emotion_vec = np.random.rand(8).astype(np.float32) * 0.3
        try:
            return method(emotion_vec)
        except Exception as e:
            _logger.debug("_call_trainable 操作失败: %s", e)

        # 回退：无参
        try:
            return method()
        except Exception:
            return None

    def _auto_train_step(self, state: Dict[str, Any]) -> Dict[str, float]:
        """统一训练步骤：自动调用训练方法 + 累积 loss + 意识正则项 + 单次 backward + optimizer.step。

        核心改进（Phase 4）：
          1. 单次 zero_grad + 累积所有 tensor loss → 单次 backward
             （修复旧版每个组件单独 zero_grad 导致只有最后梯度存活的 bug）
          2. 梯度裁剪：max_norm 可配置（默认 5.0）
          3. 学习率调度器步进
          4. 意识正则项（Phase 5）：最大化激活分散度与整合度，促进意识指标提升
        """
        import torch

        if not hasattr(self, "_auto_trainables") or not self._auto_trainables:
            return {}

        self._auto_train_step_count += 1
        losses = {}

        # P34-6: 训练路径使用可训练默认张量（不 detach，保证梯度可反传）
        ld_train = getattr(self, "_learnable_defaults", None)
        if ld_train is not None:
            sensory_tensor = ld_train.sensory.unsqueeze(0).float()
        else:
            sensory_vec = np.zeros(64, dtype=np.float32)
            for k, v in state.items():
                if isinstance(v, np.ndarray) and v.size > 0:
                    flat = v.flatten()[:64]
                    sensory_vec[:len(flat)] = flat
                    break
            sensory_tensor = torch.from_numpy(sensory_vec).unsqueeze(0).float()
            sensory_tensor.requires_grad_(True)

        # --- 单次 zero_grad ---
        if self._auto_optimizer is not None:
            self._auto_optimizer.zero_grad()

        # --- 收集所有 tensor loss ---
        tensor_losses = []
        float_losses = {}
        component_activations = []

        for name, entry in self._auto_trainables.items():
            instance = entry["instance"]
            meta = entry["meta"]

            train_interval = meta.get("train_interval", 1)
            if train_interval > 1 and self._auto_train_step_count % train_interval != 0:
                continue

            train_method_name = meta.get("train_method", "")
            if not train_method_name:
                if hasattr(instance, "train_sensory_step"):
                    train_method_name = "train_sensory_step"
                elif hasattr(instance, "train_step"):
                    train_method_name = "train_step"
                else:
                    continue

            train_method = getattr(instance, train_method_name, None)
            if train_method is None:
                continue

            try:
                # Phase 11: RL 组件优先尝试传入真实 reward 信号
                # reward 信号由宿主在 run_information_flow 中构造并写入 state["rl_reward_signal"]
                rl_reward = state.get("rl_reward_signal")
                reward_value = None
                if isinstance(rl_reward, dict):
                    reward_value = rl_reward.get("reward")

                result = None
                if reward_value is not None:
                    # 优先尝试 (sensory, reward) 形式 — RL 组件的 train_sensory_step 支持 reward 参数
                    try:
                        result = train_method(sensory_tensor, reward=reward_value)
                    except TypeError:
                        result = None

                if result is None:
                    try:
                        result = train_method(sensory_tensor)
                    except TypeError:
                        try:
                            result = train_method(sensory_vec)
                        except TypeError:
                            result = train_method()

                # 解析返回值
                loss_val = None
                if isinstance(result, dict):
                    loss_val = (result.get("loss") or result.get("total_loss")
                                or result.get("recon_loss")
                                or result.get("reward_loss")
                                or result.get("policy_loss")
                                or result.get("value_loss")
                                or result.get("actor_loss")
                                or result.get("critic_loss"))
                    # 收集激活用于意识正则
                    # 注意：不能用 or 操作符，因为多元素 tensor 的 bool() 会抛 RuntimeError
                    act = result.get("activation")
                    if act is None:
                        act = result.get("output")
                    if isinstance(act, torch.Tensor) and act.requires_grad:
                        component_activations.append(act.detach().flatten()[:16].clone())
                elif isinstance(result, torch.Tensor):
                    loss_val = result
                elif isinstance(result, (int, float)):
                    loss_val = float(result)

                if loss_val is None:
                    continue

                if isinstance(loss_val, torch.Tensor) and loss_val.requires_grad:
                    tensor_losses.append(loss_val)
                    float_losses[name] = float(loss_val.item())
                elif isinstance(loss_val, (int, float)):
                    float_losses[name] = float(loss_val)

            except Exception as e:
                _logger.debug("自动训练 %s.%s 失败: %s",
                              name, train_method_name, e)

        # --- 意识正则项（可微） ---
        # 思路：鼓励各组件激活的多样性 + 全局整合度
        # 对应意识指标的"激活比"与"整合信息Φ"
        consciousness_loss = self._compute_consciousness_regularization(
            component_activations, state)
        if consciousness_loss is not None:
            tensor_losses.append(consciousness_loss)
            float_losses["consciousness_reg"] = float(consciousness_loss.item())

        # P34-5: 代理损失注入钩子——子类可在 backward 前通过 state 注入额外 loss
        surrogate_list = state.get("_surrogate_tensor_losses")
        if surrogate_list and isinstance(surrogate_list, list):
            for sl in surrogate_list:
                if isinstance(sl, torch.Tensor) and sl.requires_grad:
                    tensor_losses.append(sl * 0.05)
            float_losses["surrogate_total"] = float(
                sum(s.item() for s in surrogate_list if isinstance(s, torch.Tensor))
            )

        # --- 单次 backward + step ---
        # has_backward: tensor loss 需要外部 backward，float loss 表示组件内部已 backward
        has_backward = len(tensor_losses) > 0 or len(float_losses) > 0

        if self._auto_optimizer is not None and has_backward:
            # tensor loss 需要外部统一 backward
            if tensor_losses:
                total_loss = torch.stack(tensor_losses).sum()
                total_loss.backward()

            # 梯度裁剪（可配置，多任务累积时适当放大阈值）
            # Phase 8: 降低默认阈值从 5.0 → 1.0，防止 simplified_world_model 等组件 loss 爆炸
            max_norm = getattr(self, "_train_grad_clip", 1.0)
            torch.nn.utils.clip_grad_norm_(
                [p for group in self._auto_optimizer.param_groups
                 for p in group["params"] if p.grad is not None],
                max_norm=max_norm,
            )

            self._auto_optimizer.step()

            # 学习率调度器步进
            if hasattr(self, "_auto_scheduler") and self._auto_scheduler is not None:
                self._auto_scheduler.step()

        losses.update(float_losses)
        return losses

    def _compute_consciousness_regularization(
        self,
        component_activations: list,
        state: Dict[str, Any],
    ) -> Optional[Any]:
        """计算可微的意识正则项。

        设计思路（GWT + IIT 近似，基于参数空间）：
          1. 功能分化 (diversity)：鼓励不同组件参数分布有差异
          2. 信息整合 (integration)：鼓励参数有共享的低维主成分
          3. 总目标：-weight * (diversity + integration)

        实现方式：从各组件的最后一层权重提取参数特征，计算：
          - 分化度：组件间权重向量的余弦距离均值
          - 整合度：第一主成分解释率（有共享结构说明整合度高）

        正则项权重：_consciousness_reg_weight (默认 0.0，禁用；设正值启用)
        """
        import torch

        weight = getattr(self, "_consciousness_reg_weight", 0.0)
        if weight <= 0:
            return None

        try:
            # 从各组件收集最后一层权重（或第一层权重）作为表征
            # Phase 7 修复：统一向量长度到 fixed_dim，避免 torch.stack 失败
            fixed_dim = 32
            param_vectors = []
            for name, entry in self._auto_trainables.items():
                inst = entry["instance"]
                if not hasattr(inst, "parameters"):
                    continue
                last_weight = None
                for p in inst.parameters():
                    if p.requires_grad and p.dim() >= 2:
                        last_weight = p
                if last_weight is not None:
                    flat = last_weight.flatten()
                    if flat.numel() < 8:
                        continue
                    # 统一长度：不足则循环填充，超出则截断
                    if flat.numel() >= fixed_dim:
                        vec = flat[:fixed_dim]
                    else:
                        repeats = (fixed_dim + flat.numel() - 1) // flat.numel()
                        vec = flat.repeat(repeats)[:fixed_dim]
                    param_vectors.append(vec)

            if len(param_vectors) < 3:
                return None

            # 堆叠 [n_components, vec_dim]
            params = torch.stack(param_vectors, dim=0)
            params = params - params.mean(dim=0, keepdim=True)

            # 1. 功能分化：两两余弦距离的均值（越大越好）
            norms = params.norm(dim=1, keepdim=True) + 1e-8
            normed = params / norms
            cos_sim = normed @ normed.T  # [n, n]
            cos_dist = 1.0 - cos_sim
            n = params.shape[0]
            # 取上三角（不含对角线）
            mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
            diversity = cos_dist[mask].mean()
            diversity = torch.tanh(diversity * 5.0)

            # 2. 信息整合：第一主成分解释率（越大越好）
            # 用 SVD 近似
            try:
                u, s, v = torch.linalg.svd(params, full_matrices=False)
                var_explained = (s ** 2) / (s ** 2).sum()
                integration = var_explained[0]  # 第一主成分解释率
            except Exception:
                integration = torch.tensor(0.3, dtype=params.dtype, device=params.device)

            # 意识正则 = -weight * (diversity + integration)
            # 最小化 loss = 最大化意识指标
            cons_reg = -weight * (0.6 * diversity + 0.4 * integration)

            return cons_reg
        except Exception:
            return None

    def _get_task_weight(self, name: str, loss_value: float) -> float:
        """基于 loss 指数移动平均的多任务权重自动平衡。

        维护每个组件的 loss EMA，权重 = 1 / (ema + eps)，
        使不同量级的 loss 贡献趋于均衡。
        """
        if not hasattr(self, "_task_loss_ema"):
            self._task_loss_ema = {}
            self._task_loss_alpha = 0.9

        ema = self._task_loss_ema.get(name, loss_value)
        ema = self._task_loss_alpha * ema + (1 - self._task_loss_alpha) * loss_value
        self._task_loss_ema[name] = ema

        # 权重 = 1 / (ema + eps)，限制在 [0.1, 10.0]
        weight = 1.0 / (ema + 1e-6)
        return max(0.1, min(10.0, weight))
