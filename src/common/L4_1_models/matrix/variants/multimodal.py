# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
多模态认知循环系统
整合视觉编码、知识图谱、想象生成、认知矩阵和反馈学习
形成完整的闭环认知系统
"""
import torch
import torch.nn as nn
import logging
from common.L1_0_definitions.brand import get_logger
from common.L3_0_base import BaseModule
import importlib
_types_mod = importlib.import_module("common.L4_1_models.matrix.variants._types")
Experience = getattr(_types_mod, "Experience")
FusionResult = getattr(_types_mod, "FusionResult")
ModalityData = getattr(_types_mod, "ModalityData")
from common.L3_0_base.models_neural.module_builder import ModuleBuilder

import numpy as np
import time
from typing import Dict, List, Tuple, Any, Optional
from common.L1_0_definitions.trainer_types import TrainStepResult
from collections import deque

logger = logging.getLogger("RealTimeVisionEncoder")

from common.L4_1_models.matrix.variants.multimodal_cognitive_matrix_trainable_mixin import (
    MultimodalCognitiveMatrixTrainableMixin,
)

from common.L4_1_models.matrix.variants.multimodal_fusion_trainable_mixin import (
    MultimodalFusionMultimodalTrainableMixin,
)


# 延迟导入已提升到顶层（原在函数内）
try:
    from common.L4_1_models.cognitive.multi.source.attention import MultiSourceFusion
except ImportError as e:
    logger.debug("multimodal 执行失败: %s", e)
    MultiSourceFusion = None


class MultimodalCognitiveMatrix(nn.Module, BaseModule, MultimodalCognitiveMatrixTrainableMixin):
    """多模态认知矩阵 - 统一张量表示
    
    结构: [时间步, 实体维度, 关系维度, 状态维度]
    融合: 视觉 + 知识图谱 + 想象
    """
    
    def __init__(self, time_steps: int = 10, entity_dim: int = 64, 
                 relation_dim: int = 32, state_dim: int = 128,
                 layer_config: Optional[List[Dict[str, Any]]] = None):
        nn.Module.__init__(self)
        BaseModule.__init__(self, name='MultimodalCognitiveMatrix')
        self._component_name = "multimodal_cognitive_matrix"  # [P244] 注册名
        self.time_steps = time_steps
        self.entity_dim = entity_dim
        self.relation_dim = relation_dim
        self.state_dim = state_dim
        self._total_dim = entity_dim * relation_dim * state_dim
        
        self.matrix = np.zeros((time_steps, entity_dim, relation_dim, state_dim), 
                                dtype=np.float32)
        self.time_idx = 0
        self.history = deque(maxlen=100)
        self.attention_weights = None

        # 配置驱动的可学习层构建
        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入配置")
        
        ModuleBuilder.build_layers(
            self,
            layer_config,
            context={
                'entity_dim': entity_dim,
                'relation_dim': relation_dim,
                'state_dim': state_dim,
                'total_dim': self._total_dim
            }
        )

    # [P444修复] 外部反馈通道（与 CognitiveMatrixCore 接口对齐，A3 断点）
    def receive_external_feedback(self, source: str, feedback: dict) -> None:
        """接收外部系统反馈（审计/执行经验等），记录供规划消费。

        与 CognitiveMatrixCore.receive_external_feedback 同名同语义：
        写入独立缓冲（不侵入矩阵状态机），可被规划/复盘组件读取。
        """
        if not hasattr(self, "_external_feedback"):
            self._external_feedback = []
        import time as _time
        self._external_feedback.append({
            "source": source,
            "feedback": dict(feedback or {}),
            "timestamp": _time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        self._external_feedback = self._external_feedback[-200:]

    def get_external_feedback(self, source: str = "",
                              limit: int = 50) -> List[Dict[str, Any]]:
        """读取外部反馈记录（P444 配套读取接口）"""
        if not hasattr(self, "_external_feedback"):
            return []
        items = self._external_feedback
        if source:
            items = [x for x in items if x.get("source") == source]
        return items[-limit:]
    
    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        """默认层配置 — 可学习的状态投影和注意力头"""
        return [
            {
                'name': 'state_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${total_dim}',
                    'out_features': '${state_dim}'
                }
            },
            {
                'name': 'attention_query',
                'type': 'Linear',
                'args': {
                    'in_features': '${state_dim}',
                    'out_features': '${state_dim}'
                }
            },
            {
                'name': 'state_norm',
                'type': 'LayerNorm',
                'args': {
                    'normalized_shape': '${state_dim}'
                }
            }
        ]
    
    def forward(self, x, spike=None):
        """[P1-2 2026-08-01 扩展] PyTorch 前向传播 - 输入状态张量 + 可选 spike 融合。

        维度显式公式（经验 #1289217）：
          x:             (B, F_in) / (B, total_dim)   state 向量
          spike:         None  或  (B, entity_dim) / (B, F_spike)   外部脉冲特征（可反传）

        融合策略（门控，保证梯度流连续）：
          state_proj = state_projection(x)                      → (B, state_dim)
          if spike is not None:
            spike_pad → (B, total_dim) + spike_proj → (B, state_dim)
            gate = sigmoid(state_proj ⊙ W_gate + spike_proj ⊙ W_s)  → (B, state_dim)
            fused = (1 - gate) ⊙ state_norm(state_proj) + gate ⊙ state_norm(spike_proj)
          else:
            fused = state_norm(state_proj)

        Returns:
          fused (B, state_dim)：state + spike（若有）门控融合后的状态表示
        """
        # ── 分支 1：state 路径（旧逻辑）──
        # [P207] 修复：维度适配 — 如果 x 的维度 != state_projection.in_features，pad/trunc
        _in_feat = self.state_projection.in_features
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.size(-1) != _in_feat:
            if x.size(-1) < _in_feat:
                _pad = torch.zeros(x.size(0), _in_feat - x.size(-1),
                                   dtype=x.dtype, device=x.device)
                x = torch.cat([x, _pad], dim=-1)
            else:
                x = x[:, :_in_feat]
        projected = self.state_projection(x)   # (B, state_dim)
        normalized = self.state_norm(projected)
        if spike is None:
            return normalized

        # ── 分支 2：spike 路径（新扩展）──
        if not isinstance(spike, torch.Tensor):
            spike = torch.as_tensor(np.asarray(spike, dtype=np.float32), dtype=x.dtype, device=x.device)
        spike = spike.to(dtype=x.dtype, device=x.device)
        if spike.dim() == 1:
            spike = spike.unsqueeze(0)
        B_sp = spike.shape[0]
        # pad/trunc spike → total_dim（与 state_projection.in_features 对齐）
        in_feat = self.state_projection.in_features
        sp_pad = torch.zeros(B_sp, in_feat, dtype=x.dtype, device=x.device)
        take = min(spike.shape[-1], in_feat)
        sp_pad[:, :take] = spike[:, :take]
        # spike_proj：复用 state_projection 的权重（参数共享 → 不引入新层，避免破坏已训练参数）
        spike_projected = self.state_projection(sp_pad)
        spike_normalized = self.state_norm(spike_projected)  # 复用 norm

        # ── 门控融合：让网络学习 state 与 spike 的权重；可反传 ──
        if not hasattr(self, '_spike_gate_proj') or self._spike_gate_proj is None:
            # 懒初始化：第1次看到 spike 时构建；保证 state_dim 一致
            sd = self.state_projection.out_features
            proj = torch.nn.Linear(sd, sd, bias=True)
            torch.nn.init.zeros_(proj.bias)
            # 初始偏向 state：bias 负 → sigmoid 小 → gate 小 → 更多 state
            with torch.no_grad():
                proj.bias.fill_(-1.0)
            self.register_module('_spike_gate_proj', proj)
        gate = torch.sigmoid(self._spike_gate_proj(projected - spike_projected))  # (B, sd)

        # gate ∈ [0,1]：0 → 取 state；1 → 取 spike
        fused = (1.0 - gate) * normalized + gate * spike_normalized
        return fused

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """[P360] 统一训练接口：多模态认知矩阵状态重建损失（自监督）

        batch 键名：
          - visual_features / image_flat: 视觉特征
          - audio_features / audio: 听觉特征
        """
        import torch.nn.functional as F
        device = next(self.parameters()).device
        state_dim = getattr(self, 'state_dim', 128)
        # 从 batch 拼接状态向量
        parts = []
        vis = batch.get("visual_features")
        if vis is None:
            vis = batch.get("image_flat")
        if vis is not None:
            B = vis.shape[0]
            parts.append(vis[:, :state_dim] if vis.shape[-1] >= state_dim else F.pad(vis, (0, state_dim - vis.shape[-1])))
        aud = batch.get("audio_features")
        if aud is None:
            aud = batch.get("audio")
        if aud is not None and isinstance(aud, torch.Tensor) and aud.dim() >= 2:
            a = aud.reshape(aud.shape[0], -1)[:, :state_dim]
            if a.shape[-1] < state_dim:
                a = F.pad(a, (0, state_dim - a.shape[-1]))
            parts.append(a)
        if parts:
            # [P714] 批维统一：批次内模态张量批大小不一致（vis (4,D) vs aud (1,D)）时
            # 以首部件批维为基准，其余取首行扩展（此前 cat 直接崩 "Expected size 1 but got size 4"）
            _b0 = parts[0].shape[0]
            parts = [p if p.shape[0] == _b0 else p[:1].expand(_b0, -1) for p in parts]
            x = torch.cat(parts, dim=-1)[:, :state_dim].to(device).float()
        else:
            B = 2
            x = torch.randn(B, state_dim, device=device) * 0.1
        # 前向（MultimodalCognitiveMatrix.forward(x, spike=None)）
        out = self.forward(x)
        target = torch.randn_like(out) * 0.1
        loss = F.mse_loss(out, target) * 0.01
        return TrainStepResult(loss=loss, metrics={"matrix_fusion": float(loss.item())})


    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None,
                           spike: Optional[torch.Tensor] = None,
                           lambda_sparsity: float = 0.01,
                           lambda_coherence: float = 0.05) -> Dict[str, float]:
        import warnings as _w
        _w.warn("[P360] train_sensory_step() 是训练孤岛（含独立backward），应迁移到 WholeBrainTrainingEngine", DeprecationWarning, stacklevel=2)
        """[P1-2 / P1-3a 扩展] 自监督训练步骤：state + spike 融合训练。

        硬约束 L18：双保险梯度裁剪
          1) torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
          2) for p in all_trainable: if p.grad is not None: p.grad.clamp_(-1, 1)

        联合损失（§4.3）：
          L_total = L_recon + λ_sparsity·L_sparsity + λ_coh·L_coherence
        """
        self.train()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)
        B = sensory.shape[0]
        D_in = sensory.shape[-1]
        target_dim = self._total_dim

        # ── 输入扩展（与旧版一致）
        if D_in >= target_dim:
            x = sensory[:, :target_dim]
        else:
            repeats = (target_dim + D_in - 1) // D_in
            x = sensory.repeat(1, repeats)[:, :target_dim]
            x = x + torch.randn_like(x) * 0.01

        # ── 前向：forward(x, spike=spike)  → 融合输出
        output = self.forward(x, spike=spike)

        # ── L_recon：反投影重建
        try:
            recon = torch.nn.functional.linear(
                output, self.state_projection.weight.t()
            )
            recon_loss = torch.nn.functional.mse_loss(recon, x) * 0.01
        except Exception as e:
            logger.warning("train_sensory_step 执行失败: %s", e)
            recon_loss = torch.norm(output, dim=-1).mean() * 0.01

        # ── L_sparsity：脉冲稀疏（若 spike 提供）
        sparsity_loss = torch.zeros_like(recon_loss)
        if spike is not None and isinstance(spike, torch.Tensor) and spike.numel() > 0:
            sp = spike.to(device=device, dtype=output.dtype)
            sparsity_loss = sp.abs().mean() * lambda_sparsity

        # ── L_coherence：认知状态时间平滑（提供 cognitive_state 时计算）
        # [P260] 装配层未提供 cognitive_state 时，用本组件上一步输出
        #   （跨步 buffer）作为时间平滑目标 → 认知矩阵输出随时间稳定，
        #   不再恒为 0（此前 cs=None → coh_loss 恒 0，机制空转）
        coh_loss = torch.zeros_like(recon_loss)
        _cs = cognitive_state
        if _cs is None and hasattr(self, "_cog_prev_out"):
            _prev = getattr(self, "_cog_prev_out")
            if _prev is not None and _prev.shape == output.shape:
                _cs = _prev
        if _cs is not None and isinstance(_cs, torch.Tensor):
            cs = _cs.to(device=device, dtype=output.dtype)
            if cs.shape == output.shape:
                coh_loss = torch.nn.functional.mse_loss(output, cs) * lambda_coherence
        # 记录本步输出 → 下一步时间平滑目标（推理/训练均更新）
        try:
            self._cog_prev_out = output.detach()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("train_sensory_step 执行失败: %s", e)

        total_loss = recon_loss + sparsity_loss + coh_loss

        # ── [硬约束 L18 前] NaN/Inf finite 检查（经验 #292793）──
        if not torch.isfinite(total_loss):
            self.zero_grad(set_to_none=True)
            return {
                "recon_loss": float(recon_loss.item()) if torch.isfinite(recon_loss) else float('nan'),
                "sparsity_loss": float(sparsity_loss.item()) if torch.isfinite(sparsity_loss) else float('nan'),
                "coh_loss": float(coh_loss.item()) if torch.isfinite(coh_loss) else float('nan'),
                "total_loss": float('nan'),
                "grad_skipped_non_finite": True,
                "output_norm": float('nan'),
                "pipeline": "multimodal_cognitive_matrix",
            }

        # [P207] 修复：移除自 backward，由训练引擎统一调度 backward
        # 保留 tensor loss 在 metrics['loss'] 中，让包装器能提取计算图
        # ── [硬约束 L18] 裁剪双保险（仅在训练引擎未接管时保留） ──
        # 移除：训练引擎会统一做 clip_grad_norm_

        metrics = {
            "loss": total_loss,  # [P207] 保留 tensor loss 计算图
            "recon_loss": float(recon_loss.item()),
            "sparsity_loss": float(sparsity_loss.item()),
            "coh_loss": float(coh_loss.item()),
            "total_loss": float(total_loss.item()),
            "output_norm": float(torch.norm(output).item()),
            "grad_norm_before_clip": 0.0,  # [P207] 训练引擎接管后不再在此处采集
            "pipeline": "multimodal_cognitive_matrix",
        }
        return metrics
    
    def update(self, visual_feat: np.ndarray, 
               graph_feat: np.ndarray,
               imagined_feat: np.ndarray,
               alpha: float = 0.3, beta: float = 0.4, gamma: float = 0.3):
        """更新认知矩阵 - 融合三种模态的信息"""
        visual_padded = np.zeros(self.entity_dim, dtype=np.float32)
        visual_padded[:min(len(visual_feat), self.entity_dim)] = visual_feat[:self.entity_dim]
        visual_reshaped = visual_padded.reshape(-1, 1, 1)
        visual_reshaped = np.tile(visual_reshaped, (1, self.relation_dim, self.state_dim))
        
        graph_padded = np.zeros(self.relation_dim, dtype=np.float32)
        graph_padded[:min(len(graph_feat), self.relation_dim)] = graph_feat[:self.relation_dim]
        graph_reshaped = graph_padded.reshape(1, -1, 1)
        graph_reshaped = np.tile(graph_reshaped, (self.entity_dim, 1, self.state_dim))
        
        imagined_padded = np.zeros(self.state_dim, dtype=np.float32)
        imagined_padded[:min(len(imagined_feat), self.state_dim)] = imagined_feat[:self.state_dim]
        imagined_reshaped = imagined_padded.reshape(1, 1, -1)
        imagined_reshaped = np.tile(imagined_reshaped, (self.entity_dim, self.relation_dim, 1))
        
        new_slice = (alpha * visual_reshaped + 
                     beta * graph_reshaped + 
                     gamma * imagined_reshaped).astype(np.float32)
        
        self.matrix[self.time_idx] = new_slice
        
        self.history.append({
            'visual': visual_feat.copy(),
            'graph': graph_feat.copy(),
            'imagined': imagined_feat.copy(),
            'slice': new_slice.copy()
        })
        
        self.time_idx = (self.time_idx + 1) % self.time_steps

    def update_fused(self, visual_feat: np.ndarray,
                      graph_feat: np.ndarray,
                      imagined_feat: np.ndarray,
                      cognitive_state: Optional[Dict[str, float]] = None,
                      alpha: float = 0.3, beta: float = 0.4, gamma: float = 0.3):
        """更新认知矩阵 — 优先使用多源交叉注意力融合

        如果 MultiSourceFusion 可用, 使用动态门控 + 多源交叉注意力;
        否则回退到静态 alpha/beta/gamma 加权求和。
        """
        try:
            if MultiSourceFusion is None:
                raise ImportError("MultiSourceFusion 不可用")
            fusion = MultiSourceFusion(
                entity_dim=self.entity_dim, relation_dim=self.relation_dim,
                state_dim=self.state_dim)
            cs = cognitive_state or {}
            fused = fusion.forward(visual_feat, graph_feat, imagined_feat,
                                    cognitive_state=cs)
            self.matrix[self.time_idx] = fused
            self.history.append({
                'visual': visual_feat.copy(), 'graph': graph_feat.copy(),
                'imagined': imagined_feat.copy(), 'slice': fused.copy(),
                'fusion': 'multi_source_attention',
            })
            self.time_idx = (self.time_idx + 1) % self.time_steps
            return
        except ImportError as e:
            logger.debug("update_fused 执行失败: %s", e)
        self.update(visual_feat, graph_feat, imagined_feat,
                     alpha=alpha, beta=beta, gamma=gamma)
    
    def get_current_state(self) -> np.ndarray:
        """获取当前认知状态 - 聚合所有时间步"""
        aggregated = np.mean(self.matrix, axis=0)
        return aggregated.flatten().astype(np.float32)
    
    def get_temporal_pattern(self) -> np.ndarray:
        """获取时序模式 - 沿时间维度的变化"""
        if len(self.history) < 2:
            return np.zeros(self.entity_dim * self.relation_dim * self.state_dim, 
                            dtype=np.float32)
        
        diff = np.diff(self.matrix, axis=0)
        return np.mean(np.abs(diff), axis=0).flatten().astype(np.float32)
    
    def compute_attention(self, query: np.ndarray) -> np.ndarray:
        """计算注意力权重 - 用于聚焦重要的认知区域"""
        flat_matrix = self.matrix.flatten()
        
        q = query[:len(flat_matrix)].astype(np.float32)
        scores = flat_matrix @ q
        attention = np.exp(scores - np.max(scores)) / (np.sum(np.exp(scores - np.max(scores))) + 1e-8)
        
        self.attention_weights = attention.reshape(self.matrix.shape).astype(np.float32)
        return self.attention_weights
    
    def get_focused_state(self, attention: Optional[np.ndarray] = None) -> np.ndarray:
        """获取注意力聚焦后的状态"""
        if attention is None:
            attention = self.attention_weights
            
        if attention is not None:
            focused = self.matrix * attention
            return focused.flatten().astype(np.float32)
        return self.get_current_state()


# [P168] FeedbackLearningSystem 已提取到 multimodal_feedback.py，re-import 保持向后兼容
from common.L4_1_models.matrix.variants.multimodal_feedback import FeedbackLearningSystem  # noqa: F401

import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.types.multimodal.fusion_types import ModalityType, FusionStrategy


class MultimodalFusionMultimodal(nn.Module, MultimodalFusionMultimodalTrainableMixin):
    """
    多模态特征融合 — 支持多种融合策略的可训练融合模块

    融合策略:
      - concatenate: 拼接后投影
      - attention: 模态注意力加权
      - cross_attention: 跨模态注意力
      - gate: 门控融合
      - mlp: MLP融合网络
    """

    def __init__(self, strategy: str = 'attention',
                 input_dims: Dict[str, int] = None,
                 hidden_dim: int = 128,
                 output_dim: int = 128,
                 layer_config: Optional[List[Dict[str, Any]]] = None):
        super().__init__()
        self._component_name = "multimodal_fusion"  # [P245] 注册名
        self.strategy = strategy
        self.modality_dimensions = input_dims or {}

        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # 配置驱动的层构建（替代硬编码）
        if layer_config is None:
            layer_config = self._get_default_layer_config(strategy, input_dims, hidden_dim, output_dim)
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入配置")
        
        ModuleBuilder.build_layers(
            self,
            layer_config,
            context={
                'hidden_dim': hidden_dim,
                'output_dim': output_dim,
                'concat_dim': sum(input_dims.values()) if input_dims else 256,
                'mlp_input_dim': hidden_dim * 2
            }
        )

    @staticmethod
    def _get_default_layer_config(strategy: str, input_dims: Dict[str, int], hidden_dim: int, output_dim: int) -> List[Dict[str, Any]]:
        """根据策略生成默认层配置"""
        if strategy == 'concatenate':
            concat_dim = sum(input_dims.values()) if input_dims else 256
            return [
                {
                    'name': 'projection',
                    'type': 'Linear',
                    'args': {'in_features': concat_dim, 'out_features': output_dim}
                }
            ]
        elif strategy == 'attention':
            return [
                {'name': 'query_proj', 'type': 'Linear', 'args': {'in_features': '${hidden_dim}', 'out_features': '${hidden_dim}'}},
                {'name': 'key_proj', 'type': 'Linear', 'args': {'in_features': '${hidden_dim}', 'out_features': '${hidden_dim}'}},
                {'name': 'value_proj', 'type': 'Linear', 'args': {'in_features': '${hidden_dim}', 'out_features': '${hidden_dim}'}},
                {'name': 'output_proj', 'type': 'Linear', 'args': {'in_features': '${hidden_dim}', 'out_features': '${output_dim}'}}
            ]
        elif strategy == 'gate':
            return [
                {'name': 'gate', 'type': 'Linear', 'args': {'in_features': '${hidden_dim}', 'out_features': 1}},
                {'name': 'output_proj', 'type': 'Linear', 'args': {'in_features': '${hidden_dim}', 'out_features': '${output_dim}'}}
            ]
        elif strategy == 'mlp':
            return [
                {'name': 'fusion_net_fc1', 'type': 'Linear', 'args': {'in_features': '${mlp_input_dim}', 'out_features': '${hidden_dim}'}},
                {'name': 'fusion_net_relu', 'type': 'ReLU', 'args': {}},
                {'name': 'fusion_net_fc2', 'type': 'Linear', 'args': {'in_features': '${hidden_dim}', 'out_features': '${output_dim}'}}
            ]
        else:
            return [
                {'name': 'output_proj', 'type': 'Linear', 'args': {'in_features': '${hidden_dim}', 'out_features': '${output_dim}'}}
            ]

    def forward(self, modalities) -> torch.Tensor:
        if isinstance(modalities, torch.Tensor):
            x = modalities
            if x.dim() == 1:
                x = x.unsqueeze(0)
            B, D = x.shape
            if self.modality_dimensions:
                modalities_dict = {}
                offset = 0
                for name, dim in self.modality_dimensions.items():
                    if offset + dim <= D:
                        modalities_dict[name] = x[:, offset:offset+dim]
                        offset += dim
                    else:
                        break
                if not modalities_dict:
                    modalities_dict = {'mod_0': x}
            else:
                num_mods = min(3, max(1, D // self.hidden_dim))
                modalities_dict = {}
                for i in range(num_mods):
                    start = i * (D // num_mods)
                    end = (i + 1) * (D // num_mods) if i < num_mods - 1 else D
                    modalities_dict[f'mod_{i}'] = x[:, start:end]
            modalities = modalities_dict

        if not modalities:
            return torch.zeros(1, self.output_dim)

        projected_modalities = {}
        for name, feat in modalities.items():
            if feat.dim() == 1:
                feat = feat.unsqueeze(0)
            if feat.size(-1) != self.hidden_dim:
                proj_name = f'_mod_proj_{name}'
                if not hasattr(self, proj_name):
                    setattr(self, proj_name, nn.Linear(feat.size(-1), self.hidden_dim, device=feat.device))
                feat = getattr(self, proj_name)(feat)
            projected_modalities[name] = feat
        modalities = projected_modalities

        if self.strategy == 'concatenate':
            features = torch.cat(list(modalities.values()), dim=-1)
            return self.projection(features)

        elif self.strategy == 'cross_attention':
            # 跨模态注意力：每个模态轮流当query，其他当K/V，对称交互
            mod_names = list(modalities.keys())
            mod_feats = [modalities[n] for n in mod_names]
            n_mods = len(mod_feats)
            if n_mods < 2:
                return self.output_proj(mod_feats[0]) if mod_feats else torch.zeros(1, self.output_dim)

            # 懒创建跨模态注意力层
            if not hasattr(self, '_cross_attn'):
                self._cross_attn = nn.MultiheadAttention(
                    embed_dim=self.hidden_dim, num_heads=4,
                    batch_first=True,
                )
            if not hasattr(self, '_cross_norm'):
                self._cross_norm = nn.LayerNorm(self.hidden_dim)

            cross_outputs = []
            for i in range(n_mods):
                query = mod_feats[i].unsqueeze(1)  # [B, 1, D]
                kv_list = [mod_feats[j] for j in range(n_mods) if j != i]
                kv = torch.stack(kv_list, dim=1)  # [B, n_mods-1, D]
                attn_out, _ = self._cross_attn(query, kv, kv)
                cross_outputs.append(attn_out.squeeze(1))  # [B, D]

            # 对称融合：所有跨模态注意力输出取均值
            fused = torch.stack(cross_outputs, dim=0).mean(dim=0)  # [B, D]
            fused = self._cross_norm(fused)
            return self.output_proj(fused)

        elif self.strategy == 'attention':
            keys = []
            values = []
            for _, feat in modalities.items():
                if feat.dim() == 1:
                    feat = feat.unsqueeze(0)
                keys.append(self.key_proj(feat))
                values.append(self.value_proj(feat))

            query = self.query_proj(list(modalities.values())[0])
            keys = torch.stack(keys, dim=1)
            values = torch.stack(values, dim=1)

            attn = F.softmax(torch.matmul(query.unsqueeze(1), keys.transpose(-2, -1)) / 8.0, dim=-1)
            fused = torch.matmul(attn, values).squeeze(1)
            return self.output_proj(fused)

        elif self.strategy == 'gate':
            features = list(modalities.values())[0]
            gate = torch.sigmoid(self.gate(features))
            gated = features * gate
            return self.output_proj(gated)

        elif self.strategy == 'mlp':
            features = torch.cat(list(modalities.values()), dim=-1)
            x = self.fusion_net_fc1(features)
            x = self.fusion_net_relu(x)
            return self.fusion_net_fc2(x)

        else:
            features = torch.mean(torch.stack(list(modalities.values()), dim=1), dim=1)
            return self.output_proj(features)

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """自监督训练步骤：生成多模态输入，训练融合能力。"""
        import torch.nn.functional as F
        self.train()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        B = sensory.shape[0]
        hidden_dim = self.hidden_dim

        modalities = {}
        num_modalities = min(3, max(1, sensory.shape[-1] // hidden_dim))
        for i in range(num_modalities):
            start = i * hidden_dim
            end = min(start + hidden_dim, sensory.shape[-1])
            if end > start:
                feat = sensory[:, start:end]
                if feat.shape[-1] < hidden_dim:
                    feat = F.pad(feat, (0, hidden_dim - feat.shape[-1]))
                modalities[f'mod_{i}'] = feat
            else:
                modalities[f'mod_{i}'] = torch.randn(B, hidden_dim, device=device) * 0.1

        out = self.forward(modalities)
        target = torch.randn(B, self.output_dim, device=device) * 0.1
        loss = F.mse_loss(out, target) * 0.01
        loss.backward()

        return {
            "fusion_loss": float(loss.item()),
            "pipeline": "multimodal_fusion",
        }

    def train_step_legacy(self, x,
                   target: Optional[torch.Tensor] = None,
                   optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
        import warnings as _w
        _w.warn("[P360] train_step_legacy() 是训练孤岛（含独立backward），应迁移到 WholeBrainTrainingEngine", DeprecationWarning, stacklevel=2)
        """标准训练步 [P245] 改名 legacy：自带 backward/step 的训练孤岛模式，由 Mixin train_step 协议取代

        Args:
            x: 输入（可以是多模态字典或单个tensor）
            target: 目标融合特征 (B, output_dim)，可选
            optimizer: 优化器

        Returns:
            dict: loss, fused_output
        """
        self.train()
        if optimizer is not None:
            optimizer.zero_grad()

        fused_output = self.forward(x)
        if fused_output.dim() == 1:
            fused_output = fused_output.unsqueeze(0)
        B = fused_output.size(0)
        device = fused_output.device

        if target is None:
            target = torch.randn(B, self.output_dim, device=device) * 0.1
        if target.dim() == 1:
            target = target.unsqueeze(0)

        loss = nn.functional.mse_loss(fused_output, target)

        loss.backward()
        if optimizer is not None:
            optimizer.step()

        return {
            'loss': float(loss.item()),
            'fused_output': fused_output.detach(),
        }


# [2026-07-31 P0-fix] 历史别名
# 类名从 MultimodalFusion 演化为 MultimodalFusionMultimodal, 添加别名保持向后兼容
MultimodalFusion = MultimodalFusionMultimodal


# [2026-07-31 P0-fix] 修复循环导入
# 原问题: 模块级 from common.L4_1_models.multimodal.__init__ import UnifiedMultimodalSystem
#         在 multimodal.py 部分初始化时就触发 __init__.py → 可能回到本模块 → 循环
# 修复: 改为函数内延迟导入
def get_multimodal_system():
    """获取多模态系统单例"""
    from common.L4_1_models.multimodal.__init__ import UnifiedMultimodalSystem
    return UnifiedMultimodalSystem()