# -*- coding: utf-8 -*-
"""
auto_trainable.py — 认知矩阵装配器层面的自动训练接入（L4 薄壳）

金字塔沉积：
  L3: AutoTrainableMixin（通用能力，见 src/common/L3_0_base/base/mixin/auto_trainable.py）
  L4: WholeBrainAutoTrainableMixin（本文件，认知矩阵装配器特化）

特化内容：
  1. 追加扫描 _neurotransmitter 字典和 _brain_fluid
  2. 针对四大递质系统 + BrainFluid 的智能参数适配
  3. 支持 _hilbert_state 作为接线目标
  4. Phase 10: 基于 GWT 点火的激活级意识正则（参数正则 + 激活正则双模式）
"""

from __future__ import annotations

import logging
from typing import Dict, Any

import numpy as np

from common.L3_0_base.base.mixin.auto_trainable import AutoTrainableMixin

_logger = logging.getLogger("WholeBrainAutoTrainable")


class WholeBrainAutoTrainableMixin(AutoTrainableMixin):
    """认知矩阵装配器层面的自动训练接入（L4 特化版）。

    在 L3 通用 AutoTrainableMixin 基础上，追加：
      - 扫描 _neurotransmitter 字典中的递质系统
      - 扫描 _brain_fluid（液态神经网络编排器）
      - 针对血清素/谷氨酸/乙酰胆碱/去甲肾上腺素/tick 的智能参数适配
      - 支持 _hilbert_state 作为接线目标
      - Phase 10: 重写意识正则，加入基于 GWT 点火的激活正则
    """

    def _collect_extra_trainables(self) -> Dict[str, Dict[str, Any]]:
        """追加认知矩阵装配器特有的 trainable 组件。

        扫描范围:
          1. 神经递质系统字典（trainable=True）
          2. 液态神经网络编排器（trainable=True）
          3. 脑区组件中声明 trainable=True 的模块
          4. 脑区组件中有 requires_grad=True 参数的 nn.Module
        """
        import torch
        from torch import nn

        collected: Dict[str, Dict[str, Any]] = {}

        # 1. 神经递质系统字典
        if hasattr(self, "_neurotransmitter"):
            for name, instance in self._neurotransmitter.items():
                if instance is None:
                    continue
                meta = getattr(instance, "_tiandao_meta", {})
                if meta.get("trainable", False):
                    collected[f"nt_{name}"] = {
                        "instance": instance,
                        "meta": meta,
                        "step_count": 0,
                    }

        # 2. 液态神经网络编排器
        if hasattr(self, "_brain_fluid") and self._brain_fluid is not None:
            meta = getattr(self._brain_fluid, "_tiandao_meta", {})
            if meta.get("trainable", False):
                collected["brain_fluid"] = {
                    "instance": self._brain_fluid,
                    "meta": meta,
                    "step_count": 0,
                }

        # 3. 扫描脑区组件
        if hasattr(self, "_regions") and self._regions:
            for region_name, region in self._regions.items():
                for comp_name, comp in region.components.items():
                    if comp is None:
                        continue
                    meta = getattr(comp, "_tiandao_meta", {})
                    is_trainable = meta.get("trainable", False)

                    if not is_trainable:
                        if not isinstance(comp, nn.Module):
                            continue
                        has_grad = any(p.requires_grad for p in comp.parameters())
                        if not has_grad:
                            continue

                    inferred_meta = dict(meta) if meta else {}
                    inferred_meta.setdefault("name", comp_name)
                    inferred_meta.setdefault("trainable", True)

                    for candidate in ("forward", "__call__", "tick", "encode", "process"):
                        if hasattr(comp, candidate):
                            inferred_meta.setdefault("call_method", candidate)
                            break
                    for candidate in ("train_sensory_step", "train_step", "training_step"):
                        if hasattr(comp, candidate):
                            inferred_meta.setdefault("train_method", candidate)
                            break

                    key = f"{region_name}.{comp_name}"
                    if key not in collected:
                        collected[key] = {
                            "instance": comp,
                            "meta": inferred_meta,
                            "step_count": 0,
                        }

        # 4. 收集可训练默认值容器
        if hasattr(self, "_learnable_defaults") and self._learnable_defaults is not None:
            ld = self._learnable_defaults
            if isinstance(ld, nn.Module):
                key = "learnable_defaults"
                if key not in collected:
                    meta = getattr(ld, "_tiandao_meta", {})
                    inferred_meta = dict(meta) if meta else {}
                    inferred_meta.setdefault("name", key)
                    inferred_meta.setdefault("trainable", True)
                    collected[key] = {
                        "instance": ld,
                        "meta": inferred_meta,
                        "step_count": 0,
                    }

        return collected

    def _resolve_wire_target(self, target_name):
        """扩展接线目标解析：支持 cognitive_system → _hilbert_state。"""
        if target_name is None:
            return None

        # 优先走通用解析
        result = super()._resolve_wire_target(target_name)
        if result is not None:
            return result

        # 特化：cognitive_system → _hilbert_state
        if target_name == "cognitive_system" and hasattr(self, "_hilbert_state"):
            return self._hilbert_state

        return None

    # ── 统一训练桥接 ─────────────────────────────────────────────

    def sync_to_unified_orchestrator(self, orchestrator: Any = None) -> int:
        """将全脑装配器中的可训练组件同步到统一训练编排器。

        这是两条路径的核心桥接点：
          - 全脑装配器（路径B）→ 统一训练编排器（路径A）
          - 组件实例共享（同一批对象，不重复创建）
          - 硬件自动适配
          - 配置自动联动

        Args:
            orchestrator: UnifiedTrainingOrchestrator 实例，None 则自动创建

        Returns:
            新同步的组件数量
        """
        try:
            from common.L4_0_engines.training.unified_bridge import UnifiedTrainingBridge
        except ImportError as e:
            _logger.debug("sync_to_unified_orchestrator 执行失败: %s", e)
            _logger.debug("统一训练桥接模块不可用")
            return 0

        bridge = UnifiedTrainingBridge(assembler=self, orchestrator=orchestrator)

        # 硬件检测与优化
        bridge.detect_and_apply_hardware()

        # 同步组件到编排器
        count = bridge.sync_to_orchestrator()

        _logger.info("已同步 %d 个全脑组件到统一训练编排器", count)
        return count

    def get_unified_training_bridge(self, orchestrator: Any = None) -> Any:
        """获取统一训练桥接器实例，供外部调用。"""
        try:
            from common.L4_0_engines.training.unified_bridge import UnifiedTrainingBridge
        except ImportError as e:
            _logger.debug("get_unified_training_bridge 执行失败: %s", e)
            return None

        return UnifiedTrainingBridge(assembler=self, orchestrator=orchestrator)

    def _call_trainable(self, instance, method, meta, stimulus_intensity, state):
        """针对认知矩阵组件的智能参数适配。"""
        import torch

        method_name = method.__name__ if hasattr(method, "__name__") else ""

        # 通用信号准备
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

        emotion_vec = state.get("emotion_vector")
        if emotion_vec is None:
            if ld is not None and torch.is_grad_enabled():
                # 训练路径：直接用张量保梯度
                emotion_vec = ld.emotion.clone()
            elif ld is not None:
                emotion_vec = ld.emotion.detach().cpu().numpy().astype(np.float32)
            else:
                emotion_vec = np.random.rand(8).astype(np.float32) * 0.3

        # --- BrainFluidOrchestrator.tick ---
        if method_name == "tick":
            freq_dict = state.get("frequency_spectrum", {})
            if not freq_dict:
                freq_dict = {
                    "dominant_frequency": 10.0 + stimulus_intensity * 20.0,
                    "dominant_magnitude": 0.3 + stimulus_intensity * 0.5,
                    "energy_distribution": [0.2, 0.3, 0.25, 0.15, 0.1],
                }
            return method(freq_dict=freq_dict)

        # --- 血清素：stabilize / forward ---
        if method_name in ("stabilize", "forward") and meta.get("name", "").startswith("serotonin"):
            return instance.forward(emotion_vec)

        # --- 谷氨酸：transmit / forward ---
        if method_name in ("transmit", "forward") and meta.get("name", "").startswith("glutamate"):
            return instance.forward(
                x=sensory_tensor,
                pre_spike=sensory_tensor > 0.5,
                post_spike=sensory_tensor * (1.0 + stimulus_intensity * 0.5) > 0.5,
            )

        # --- 乙酰胆碱：modulate / forward ---
        if method_name in ("modulate", "forward") and meta.get("name", "").startswith("acetylcholine"):
            return instance.forward(
                signal=sensory_tensor,
                task_relevance=torch.tensor([[stimulus_intensity]], dtype=torch.float32),
            )

        # --- 去甲肾上腺素：alert / forward ---
        if method_name in ("alert", "forward") and meta.get("name", "").startswith("noradrenaline"):
            return instance.forward(
                signal=sensory_tensor,
                urgency=stimulus_intensity,
                stress=0.0,
            )

        # 回退到通用实现
        return super()._call_trainable(
            instance, method, meta, stimulus_intensity, state,
        )

    def _auto_build_optimizer(self, collected: Dict[str, Dict[str, Any]]):
        """扩展 optimizer 构建：追加 DynamicBrainAssembler 自身的可训练参数。

        除了各组件参数外，额外收集 self 自身的 nn.Parameter（如 _gwt_gate），
        确保激活正则等能够真正更新装配器级别的参数。
        """
        import torch
        from torch import nn

        # 先走通用实现
        super()._auto_build_optimizer(collected)

        # 追加 self 自身的可训练参数（如果不在 optimizer 中）
        opt = getattr(self, "_auto_optimizer", None)
        if opt is None:
            return

        existing_ids = set()
        for group in opt.param_groups:
            for p in group["params"]:
                existing_ids.add(id(p))

        extra_params = []
        for attr_name in dir(self):
            if attr_name.startswith("_") and not attr_name.startswith("__"):
                try:
                    attr = getattr(self, attr_name)
                except Exception as e:
                    _logger.warning("_auto_build_optimizer 执行失败: %s", e)
                    continue
                if isinstance(attr, nn.Parameter) and attr.requires_grad and id(attr) not in existing_ids:
                    extra_params.append(attr)
                    existing_ids.add(id(attr))
                elif isinstance(attr, nn.Module):
                    for p in attr.parameters():
                        if p.requires_grad and id(p) not in existing_ids:
                            extra_params.append(p)
                            existing_ids.add(id(p))

        if extra_params:
            opt.add_param_group({"params": extra_params})
            _logger.info("追加 %d 个装配器级参数到 optimizer", len(extra_params))

    def _compute_consciousness_regularization(
        self,
        component_activations: list,
        state: Dict[str, Any],
    ) -> Optional[Any]:
        """Phase 10: 重写意识正则，支持参数正则 + 激活正则双模式。

        L3 参数正则（继承）：基于权重向量的功能分化与信息整合
        L4 激活正则（新增）：基于 GWT 点火强度的激活级正则
          - 直接优化 GWT 点火强度，传导链路更短
          - 鼓励更高的全局工作空间激活
          - 同时约束门控稀疏性（赢家通吃，避免全激活）

        权重控制：
          - _consciousness_reg_weight: 参数正则权重（默认 0.01）
          - _consciousness_act_reg_weight: 激活正则权重（默认 0.0，设正值启用）
        """
        import torch

        param_reg = None
        act_reg = None

        # 1. 参数正则（调用 L3 父类实现）
        param_weight = getattr(self, "_consciousness_reg_weight", 0.0)
        if param_weight > 0:
            param_reg = super()._compute_consciousness_regularization(
                component_activations, state)

        # 2. 激活正则（L4 特有：基于 GWT 点火）
        act_weight = getattr(self, "_consciousness_act_reg_weight", 0.0)
        if act_weight > 0:
            try:
                gwt_ignition = None
                if hasattr(self, "_gwt_broadcast_differentiable"):
                    gwt_ignition = self._gwt_broadcast_differentiable()

                if gwt_ignition is not None and gwt_ignition.requires_grad:
                    # 目标 1: 最大化 GWT 点火强度（意识水平正相关）
                    ignition_loss = -gwt_ignition

                    # 目标 2: 门控稀疏性（softmax 熵越低越稀疏，越符合 WTA）
                    sparsity_loss = torch.tensor(0.0)
                    if hasattr(self, "_gwt_gate") and self._gwt_gate is not None:
                        gate_probs = torch.softmax(self._gwt_gate * 2.0, dim=0)
                        entropy = -(gate_probs * torch.log(gate_probs + 1e-8)).sum()
                        max_entropy = torch.log(torch.tensor(float(len(self._gwt_gate))))
                        sparsity_loss = entropy / max_entropy  # 归一化到 0-1

                    act_reg = act_weight * (ignition_loss + 0.3 * sparsity_loss)
            except Exception as e:
                import logging
                logging.getLogger("whole_brain.auto_trainable").debug("激活正则化计算失败: %s", e)

        # 合并
        parts = []
        if param_reg is not None:
            parts.append(param_reg)
        if act_reg is not None:
            parts.append(act_reg)

        if not parts:
            return None
        return torch.stack([p if isinstance(p, torch.Tensor)
                             else torch.tensor(p) for p in parts]).sum()

    def _auto_train_step(self, state: Dict[str, Any]) -> Dict[str, float]:
        """P34-5: 重写训练步骤——为静默组件添加代理损失。

        核心改进：
          1. 收集静默组件（有 train 方法但不返回 loss）的 forward 输出
          2. 构造代理损失：输出方差跟踪 stimulus_intensity
          3. 通过 state["_surrogate_tensor_losses"] 注入到父类的 backward 前
        """
        import torch

        # 1. 为静默组件构造代理损失 tensors，注入 state
        stimulus_intensity = float(state.get("stimulus_intensity", 0.0))
        surrogate_list = []

        for name, entry in self._auto_trainables.items():
            instance = entry["instance"]
            meta = entry["meta"]

            train_method_name = meta.get("train_method", "")
            if not train_method_name:
                if hasattr(instance, "train_sensory_step"):
                    train_method_name = "train_sensory_step"
                elif hasattr(instance, "train_step"):
                    train_method_name = "train_step"
                else:
                    continue

            auto_output = state.get(f"auto_{name}")
            if auto_output is None:
                continue

            try:
                # 从 dict 中提取 tensor/array
                output_tensor = None
                if isinstance(auto_output, dict):
                    output_tensor = (auto_output.get("output") or auto_output.get("embedding")
                                     or auto_output.get("hidden_state") or auto_output.get("logits")
                                     or auto_output.get("encoded"))
                elif isinstance(auto_output, (torch.Tensor, np.ndarray)):
                    output_tensor = auto_output

                if output_tensor is None:
                    continue

                # 确保是 tensor 且可微
                if isinstance(output_tensor, np.ndarray):
                    if output_tensor.size <= 1:
                        continue
                    output_tensor = torch.from_numpy(output_tensor.astype(np.float32))
                if not isinstance(output_tensor, torch.Tensor) or output_tensor.numel() <= 1:
                    continue

                # 代理损失：输出 L2 范数应跟踪刺激强度
                flat = output_tensor.float().flatten()
                if flat.requires_grad:
                    norm = flat.norm()
                    target = torch.tensor(stimulus_intensity * 5.0, dtype=torch.float32)
                    surrogate_loss = ((norm - target) ** 2) / max(1.0, norm.item() + 1e-8)
                    surrogate_list.append(surrogate_loss)
            except Exception as e:
                import logging
                logging.getLogger("whole_brain.auto_trainable").debug("代理损失计算失败: %s", e)

        if surrogate_list:
            state["_surrogate_tensor_losses"] = surrogate_list

        # 2. 调用父类标准训练（在 backward 钩子中消费代理损失）
        losses = super()._auto_train_step(state)

        # 3. [P358] 在线稀疏化：每步执行掩码，每 interval 步重建
        try:
            _sp = getattr(self, '_online_sparsity', None)
            if _sp is None:
                # 延迟初始化
                from common.L4_0_engines.plugins.weight.online_sparsity import OnlineSparsity
                _sp = OnlineSparsity({})
                self._online_sparsity = _sp
            if _sp.enabled:
                _params = []
                for _name, _entry in self._auto_trainables.items():
                    _inst = _entry.get("instance")
                    if _inst is not None:
                        try:
                            if hasattr(_inst, 'get_trainable_params'):
                                _params.extend(list(_inst.get_trainable_params()))
                            elif hasattr(_inst, 'parameters'):
                                _params.extend(list(_inst.parameters()))
                        except Exception as e:
                            _logger.error("_auto_train_step 执行失败: %s", e)
                if _params:
                    _step = state.get("step", self._online_learning_step_count)
                    _sp.tick(_step, _params)
        except Exception as _sp_err:
            import logging
            logging.getLogger("whole_brain.auto_trainable").debug(
                "[P358] sparsity error: %s", _sp_err)

        # 4. 清理注入的临时状态
        state.pop("_surrogate_tensor_losses", None)

        return losses
