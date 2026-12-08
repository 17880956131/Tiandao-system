# -*- coding: utf-8 -*-
"""
P371 组合组件基类（ComposedComponent）

通过配置把现有组件"接线"成新组件，不用写新 Python 文件。

用法：
    1. 在 configs/model/module_registry/composed/ 里写配置
    2. 配置里声明子组件列表 + 融合方式
    3. 系统自动加载子组件，组合成新组件

配置示例：
    - module_id: vision+language+action:vla
      class: ComposedComponent
      provides: ["vla"]
      status: active

    vla_composition:
      sub_components:
        - vision_encoder
        - language_model
        - motor_cortex
      fusion: concat          # concat / attention / gated
      output_dim: 128
      loss_type: consistency   # consistency / sum / weighted_sum
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from common.L1_0_definitions.trainer_types import TrainStepResult
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent

_logger = logging.getLogger("composed_component")


class ComposedComponent(BaseTrainableComponent):
    """
    组合组件基类——通过配置组合现有子组件。

    不需要为每个新组合写一个新类，只要写配置就行。
    """

    def __init__(
        self,
        component_name: str = "composed_component",
        sub_components: Optional[List[str]] = None,
        fusion: str = "concat",
        output_dim: int = 128,
        loss_type: str = "sum",
        loss_weights: Optional[Dict[str, float]] = None,
        strict_input_check: bool = False,
        **kwargs,
    ):
        super().__init__()
        self._component_name = component_name
        self._sub_component_ids = sub_components or []
        self._fusion = fusion
        self._output_dim = output_dim
        self._loss_type = loss_type
        self._loss_weights = loss_weights or {}
        self._sub_components: Dict[str, nn.Module] = {}
        # [P586] 非预期输入治理开关：False（默认）= 显式 WARNING 记录并优雅返回零张量
        #        （不崩训练路径）；True = 抛错，强制暴露输入路由/维度问题（调试用）。
        self._strict_input_check = bool(strict_input_check)

        # 融合层（根据配置创建）
        self._fusion_layer = None
        self._build_fusion_layer()

    def _build_fusion_layer(self):
        """根据融合方式创建融合层"""
        if self._fusion == "concat":
            # 拼接后投影到 output_dim
            self._fusion_proj = nn.LazyLinear(self._output_dim)
        elif self._fusion == "attention":
            # 简单的注意力融合
            self._attention = nn.LazyLinear(1)
            self._fusion_proj = nn.LazyLinear(self._output_dim)
        elif self._fusion == "gated":
            # 门控融合
            self._gate = nn.LazyLinear(1)
            self._fusion_proj = nn.LazyLinear(self._output_dim)

    def register_sub_component(self, name: str, component: nn.Module):
        """注册子组件"""
        self._sub_components[name] = component
        self.add_module(name, component)
        _logger.info("[P371] ComposedComponent %s: 注册子组件 %s", self._component_name, name)

    def get_component_name(self) -> str:
        return self._component_name

    @staticmethod
    def _sub_expected_input_dim(comp: nn.Module) -> Optional[int]:
        """[P586] 探测子组件第一层 concrete Linear 期望输入维（跳过 lazy in_features<=0）。

        仅用于告警信息，帮助定位"维度不匹配被静默吞掉"问题；不参与前向计算。
        """
        try:
            for m in comp.modules():
                if isinstance(m, nn.Linear):
                    inf = getattr(m, "in_features", 0)
                    if inf and inf > 0:
                        return int(inf)
        except Exception as e:
            _logger.debug("_sub_expected_input_dim 操作失败: %s", e)
        return None

    def get_trainable_params(self) -> List[nn.Parameter]:
        """获取所有子组件的可训练参数"""
        params = []
        for comp in self._sub_components.values():
            if hasattr(comp, 'get_trainable_params'):
                params.extend(comp.get_trainable_params())
            else:
                params.extend(p for p in comp.parameters() if p.requires_grad)
        # 加上融合层参数
        params.extend(p for p in self.parameters() if p.requires_grad and p not in params)
        return params

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        """前向传播：调用所有子组件，融合输出

        [P573] 统一输入提取：batch 可能是 dict（标准键名 brain_state/visual_features/x，
        P0-2 规范）或直接张量；提取张量后传给子组件 forward——
        修复"子组件接口约定缺失"（此前把整个 dict 传给子组件导致全部静默跳过）。
        """
        if torch.is_tensor(batch):
            x = batch
        elif isinstance(batch, dict):
            x = batch.get("brain_state")
            if x is None:
                x = batch.get("visual_features")
            if x is None:
                x = batch.get("x")
        else:
            x = None

        if x is None:
            # [P586] 非预期输入（非 tensor 非 dict，如 ndarray）从"静默返回 zeros"改为显式告警。
            #   此前 ComposedComponent.forward(ndarray) 直接 x=None → zeros(1,output_dim)，
            #   子组件从未被调用、却报 ok:True（P575 假通过根因）。
            desc = type(batch).__name__
            if hasattr(batch, "shape"):
                desc += f" shape={tuple(batch.shape)}"
            _logger.warning(
                "[P586] ComposedComponent[%s] 收到非预期输入(%s)，无法提取张量 → 返回零张量。"
                "请检查输入路由层是否漏做 tensor 化/维度对齐。",
                self._component_name, desc)
            if self._strict_input_check:
                raise RuntimeError(
                    f"[P586] {self._component_name} strict 模式：非预期输入 {desc}")
            return torch.zeros(1, self._output_dim)

        outputs = {}
        for name, comp in self._sub_components.items():
            try:
                if hasattr(comp, 'forward'):
                    out = comp(x)
                    if isinstance(out, torch.Tensor):
                        outputs[name] = out
            except Exception as e:
                # [P586] 子组件 forward 失败从 debug 升级为 warning，带上输入 shape 与期望输入维，
                #   便于暴露"维度不匹配被 try/except 静默吞掉"这类问题（P583 §4.4）。
                exp_dim = self._sub_expected_input_dim(comp)
                _logger.warning(
                    "[P586] ComposedComponent[%s] 子组件 %s forward 失败: %s | "
                    "输入shape=%s 期望input_dim=%s",
                    self._component_name, name, str(e)[:120],
                    tuple(x.shape) if hasattr(x, "shape") else "?", exp_dim)
                if self._strict_input_check:
                    raise

        if not outputs:
            _logger.warning(
                "[P586] ComposedComponent[%s] 全部子组件无有效输出 → 返回零张量"
                "（输入shape=%s）。", self._component_name,
                tuple(x.shape) if hasattr(x, "shape") else "?")
            if self._strict_input_check:
                raise RuntimeError(f"[P586] {self._component_name} strict：无子组件输出")
            # 没有子组件输出，返回零张量
            return torch.zeros(1, self._output_dim)

        # 融合
        tensors = list(outputs.values())
        if self._fusion == "concat":
            combined = torch.cat([t.flatten(1) for t in tensors], dim=-1)
            return self._fusion_proj(combined)
        elif self._fusion == "attention":
            stacked = torch.stack(tensors, dim=1)  # [B, N, D]
            weights = torch.softmax(self._attention(stacked), dim=1)  # [B, N, 1]
            combined = (stacked * weights).sum(dim=1)  # [B, D]
            return self._fusion_proj(combined)
        else:
            # 默认拼接
            combined = torch.cat([t.flatten(1) for t in tensors], dim=-1)
            return self._fusion_proj(combined)

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """
        训练步骤：调用所有子组件的 train_step，汇总 loss
        """
        total_loss = None
        metrics = {}
        sub_losses = {}

        for name, comp in self._sub_components.items():
            if hasattr(comp, 'train_step'):
                try:
                    result = comp.train_step(batch, global_step)
                    loss = result.total_loss() if hasattr(result, 'total_loss') else result
                    if isinstance(loss, torch.Tensor) and loss.requires_grad:
                        weight = self._loss_weights.get(name, 1.0)
                        weighted_loss = loss * weight
                        sub_losses[name] = float(loss.item())
                        if total_loss is None:
                            total_loss = weighted_loss
                        else:
                            total_loss = total_loss + weighted_loss
                except Exception as e:
                    _logger.debug("[P371] 子组件 %s train_step 失败: %s", name, str(e)[:80])

        if total_loss is None:
            total_loss = torch.tensor(0.0, requires_grad=True)

        # 加上融合层的前向计算（确保融合层也参与计算图）
        fused = self.forward(batch)
        fusion_loss = fused.mean() * 0.001  # 小的融合损失
        total_loss = total_loss + fusion_loss

        metrics.update({f"sub_{k}": v for k, v in sub_losses.items()})
        metrics["fused_dim"] = self._output_dim

        return TrainStepResult(
            loss=total_loss,
            metrics=metrics,
            auxiliary_losses={},
        )
