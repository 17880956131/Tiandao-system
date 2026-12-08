# -*- coding: utf-8 -*-
# [P427 2026-09-30] 已消除训练孤岛：train_step 改为标准签名
# (batch, global_step) -> TrainStepResult，移除自 backward / optimizer.step，
# 由 WholeBrainTrainingEngine 统一计算图调度。详见 docs/validation/P427_*。
"""
液态神经元系统
主入口文件
"""
import torch
import torch.nn as nn
from typing import Optional, Dict, Any

from .pca import IncrementalPCA
from .horizontal import HorizontalLiquidNeurons
from .vertical import VerticalLiquidNeurons
from .coordination import LiquidCoordinationEngine

from common.L3_0_base import BaseModule
from common.L1_0_definitions.trainer_types import TrainStepResult

from common.L4_1_models.liquid.ternary_constraint_mixin import (
    TernaryConstraintMixin)


class LiquidNeuronSystem(nn.Module, BaseModule, TernaryConstraintMixin):
    """液态神经元主系统
    
    整合水平和垂直液态神经元
    提供统一的处理接口和训练接口
    [P438 2026-10-01] 挂载 TernaryConstraintMixin：可选三进制约束层
    （三态权重 STE + 死区三态判决，配置驱动 liquid.yaml params.constraint_cfg）
    """
    
    def __init__(self, input_dim: int = 128, hidden_dim: int = 64,
                 n_components: int = 10, constraint_cfg: Optional[dict] = None):
        nn.Module.__init__(self)
        BaseModule.__init__(self)
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_components = n_components
        
        self.horizontal_neurons = HorizontalLiquidNeurons(
            input_dim=input_dim, n_components=n_components)
        self.vertical_neurons = VerticalLiquidNeurons(
            hidden_dim=hidden_dim, input_dim=input_dim)
        self.coordination_engine = LiquidCoordinationEngine()
        
        self._fusion_proj = nn.Linear(hidden_dim + hidden_dim, hidden_dim)
        self._output_norm = nn.LayerNorm(hidden_dim)
        
        self.pca = IncrementalPCA(n_components=n_components)
        self._pred_head: Optional[nn.Linear] = None  # [P427] 预测编码头（惰性）
        self._init_ternary_constraint(constraint_cfg or {})  # [P438] 三进制约束层

    def get_component_name(self) -> str:
        """[P427] TrainableComponent 协议：组件名"""
        return "liquid_neuron_system"

    def is_trainable(self) -> bool:
        """[P373] TrainableComponent 协议：是否参与统一训练"""
        return True

    def get_train_config(self):
        """[P373] TrainableComponent 协议：训练配置（默认值对齐 brain_regions/liquid.yaml training）"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(),
            enabled=True,
            learning_rate=1e-4,
            weight_decay=1e-5,
            freeze=False,
            grad_clip=1.0,
            loss_weight=1.0,
        )

    def get_trainable_params(self):
        """[P373] TrainableComponent 协议：可训练参数（nn.Module.parameters）"""
        return [p for p in self.parameters() if p.requires_grad]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """PyTorch 前向传播: 水平+垂直液态融合处理"""
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        h_out = self.horizontal_neurons(x)
        v_out = self.vertical_neurons(x)
        
        if h_out.size(-1) != self.hidden_dim:
            if h_out.size(-1) > self.hidden_dim:
                h_out = h_out[..., :self.hidden_dim]
            else:
                h_out = torch.nn.functional.pad(
                    h_out, (0, self.hidden_dim - h_out.size(-1)))
        
        if v_out.size(-1) != self.hidden_dim:
            if v_out.size(-1) > self.hidden_dim:
                v_out = v_out[..., :self.hidden_dim]
            else:
                v_out = torch.nn.functional.pad(
                    v_out, (0, self.hidden_dim - v_out.size(-1)))
        
        fused = torch.cat([h_out, v_out], dim=-1)
        fused = self._fusion_proj(fused)
        output = self._output_norm(fused)
        # [P438] 三进制约束层：训练 soft / 推理 hard 死区三态判决（配置驱动）
        output = self._apply_ternary_constraint(output)
        
        return output
    
    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """[P427] 统一训练单步（预测编码自监督，无自 backward/optimizer）

        输入键名（标准）：brain_state / multi_source_inputs / latent_state / state，
        取第一个 2D 张量 (B,F) 作为液态输入；无有效输入时返回零 loss（安全降级）。
        目标 = 输入最后一帧/自身，经预测编码头重建 → MSE（有 grad_fn）。
        [P360/P145] 不在此处 backward / optimizer.step，由 WholeBrainTrainingEngine 统一调度。
        """
        seq = None
        for key in ("brain_state", "multi_source_inputs", "latent_state", "state"):
            v = batch.get(key)
            if v is not None and hasattr(v, "dim") and v.dim() == 2:
                seq = v
                break
        if seq is None:
            # 该步无液态输入：零 loss（引擎正常调度，不参与梯度）
            dev = next(self.parameters()).device
            zero = torch.zeros(1, 1, device=dev).sum() * 0
            return TrainStepResult(loss=zero, metrics={"loss": 0.0, "skipped": 1},
                                   auxiliary_losses={})
        # [P714] 维度对齐：批次脑态向量维（如 5）≠ horizontal 输入维（128）时动态投影
        # （此前 1x5 直撞 cross_modal_projection 128x128 层）
        _h_in = getattr(self.horizontal_neurons, 'input_dim', None)
        if _h_in and seq.shape[-1] != _h_in:
            if not hasattr(self, '_liquid_in_proj') or self._liquid_in_proj.in_features != seq.shape[-1]:
                self._liquid_in_proj = nn.Linear(seq.shape[-1], _h_in).to(seq.device)
            seq = self._liquid_in_proj(seq)
        out = self.forward(seq)                      # (B, F)
        out_f = out.size(-1)
        if self._pred_head is None or self._pred_head.in_features != out_f:
            self._pred_head = nn.Linear(out_f, out_f).to(seq.device)
        pred = self._pred_head(out)                  # (B, F) 重建
        target = seq.float()                          # (B, F)
        if target.size(-1) != out_f:
            target = target[..., :out_f]
        loss = nn.functional.mse_loss(pred, target)
        # [P438] 三态化正则（O7 软约束）：push 权重向三态点，可微、经统一引擎反向
        loss = loss + self._tc_reg_lambda * self._ternary_weight_reg()
        return TrainStepResult(
            loss=loss,
            metrics={
                "loss": float(loss.item()),
                "horizontal_params": sum(p.numel() for p in self.horizontal_neurons.parameters()),
                "vertical_params": sum(p.numel() for p in self.vertical_neurons.parameters()),
            },
            auxiliary_losses={},
        )
    
    def process(self, data):
        """处理数据
        
        Args:
            data: 多模态数据字典
            
        Returns:
            协调后的处理结果
        """
        horizontally_processed = self.horizontal_neurons.process(data)
        vertically_processed = self.vertical_neurons.process(data)
        coordinated = self.coordination_engine.coordinate(
            horizontally_processed, vertically_processed)
        return coordinated
    
    def reset(self):
        """重置系统状态"""
        self.horizontal_neurons.neurons = []
        self.horizontal_neurons.connections = {}
        self.horizontal_neurons.pca = IncrementalPCA(n_components=self.n_components)
        self.pca = IncrementalPCA(n_components=self.n_components)
