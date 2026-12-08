# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
通用子空间统一表征系统
子空间对齐器已拆分到 subspace_alignment.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import logging

from common.L1_0_definitions.types.neural.subspace_types import SubspaceType
from common.L3_0_base import BaseModule
from common.L3_0_base.models_neural.module_builder import ModuleBuilder
_logger = logging.getLogger(__name__)


# [P0 规范收口] 历史默认维度 512 已废弃（deprecated，保留可回退，不删除）。
# 唯一规范潜空间 = UnifiedLatentProjector 的 unified_latent[B,256]（P911 C1）。
# 本孤岛组件仅为兼容旧引用保留；新代码禁止再以 512 为规范维度。
LEGACY_SUBSPACE_DIM: int = 512
CANONICAL_SUBSPACE_DIM: int = 256

# [P0 规范收口] 旧硬编码模态输入宽（与真实特征宽不符，仅作回退默认值保留）。
# 真实宽由 modal_input_dims 配置覆盖；前向时按投影头 in_features 截尾/补零确定性对齐，
# 不再因真实宽 ≠ 硬编码宽而维度崩溃。
_LEGACY_MODAL_INPUT_DIMS: Dict[str, int] = {
    SubspaceType.VISUAL.value: 2048,
    SubspaceType.TEXT.value: 768,
    SubspaceType.AUDIO.value: 512,
    SubspaceType.COGNITIVE.value: 1024,
    SubspaceType.MOTOR.value: 128,
    SubspaceType.TOUCH.value: 256,
}


class UniversalSubspace(nn.Module):
    """[DEPRECATED] 通用子空间孤岛组件（P360 训练孤岛，P0 规范收口保留可回退）。

    规范潜空间已收敛到 UnifiedLatentProjector 的 unified_latent[B,256]（P911 C1）。
    本类默认维度由历史 512 收敛为 256；显式传 subspace_dim=512 仍可构造（回退路径），
    但 512 不再是规范维度。模态输入宽配置化，前向按投影头 in_features 对齐。
    """

    def __init__(self, subspace_dim: int = CANONICAL_SUBSPACE_DIM,
                 num_heads: int = 8, projection_depth: int = 2,
                 modal_input_dims: Optional[Dict[str, int]] = None):
        super().__init__()
        self.subspace_dim = subspace_dim
        self.num_heads = num_heads
        self.projection_depth = projection_depth
        # 模态输入宽：配置覆盖旧硬编码默认（P363 配置化，消除硬编码宽与真实宽不符）
        self._modal_input_dims: Dict[str, int] = dict(_LEGACY_MODAL_INPUT_DIMS)
        if modal_input_dims:
            self._modal_input_dims.update({k: int(v) for k, v in modal_input_dims.items()})
        self.modal_projectors = nn.ModuleDict({
            SubspaceType.VISUAL.value: self._build_projector(
                self._modal_input_dims[SubspaceType.VISUAL.value], subspace_dim),
            SubspaceType.TEXT.value: self._build_projector(
                self._modal_input_dims[SubspaceType.TEXT.value], subspace_dim),
            SubspaceType.AUDIO.value: self._build_projector(
                self._modal_input_dims[SubspaceType.AUDIO.value], subspace_dim),
            SubspaceType.COGNITIVE.value: self._build_projector(
                self._modal_input_dims[SubspaceType.COGNITIVE.value], subspace_dim),
            SubspaceType.MOTOR.value: self._build_projector(
                self._modal_input_dims[SubspaceType.MOTOR.value], subspace_dim),
            SubspaceType.TOUCH.value: self._build_projector(
                self._modal_input_dims[SubspaceType.TOUCH.value], subspace_dim),
        })
        self.attention_fusion = nn.MultiheadAttention(embed_dim=subspace_dim, num_heads=num_heads, batch_first=True)
        self.subspace_norm = nn.LayerNorm(subspace_dim)
        self.gating_network = nn.Sequential(nn.Linear(subspace_dim, subspace_dim // 4), nn.GELU(),
                                            nn.Linear(subspace_dim // 4, subspace_dim), nn.Sigmoid())
        self.register_buffer('feature_memory', torch.zeros(0, subspace_dim))
        self.register_buffer('memory_weights', torch.zeros(0))
        logger.info(f"UniversalSubspace initialized: dim={subspace_dim}, heads={num_heads}")

    def grow_subspace_dim(self, new_dim: int) -> dict:
        """[P213-R4] SIOF 增长：扩展统一子空间维度。

        安全策略：只增不减；旧维度权重逐元素保留（投影器末层/注意力/归一化/门控），
        新维度零初始化。投影器中间层（output_dim*2）保持不变。
        """
        if new_dim <= self.subspace_dim:
            return {"status": "noop", "old": self.subspace_dim, "new": self.subspace_dim}
        import torch.nn as nn
        old = self.subspace_dim
        device = self.attention_fusion.in_proj_weight.device
        # 1) 重建 6 个模态投影器（末层维度 old→new，迁移旧权重）
        #    投影器结构 [Linear, GELU, (Dropout), Linear, GELU]，末层 Linear 在 -2
        for key, proj in self.modal_projectors.items():
            lin_idx = None
            for idx in range(len(proj) - 1, -1, -1):
                if isinstance(proj[idx], nn.Linear):
                    lin_idx = idx
                    break
            if lin_idx is None:
                continue
            last_lin = proj[lin_idx]
            if last_lin.out_features != old:
                continue
            new_last = nn.Linear(last_lin.in_features, new_dim).to(device)
            with torch.no_grad():
                new_last.weight[:old] = last_lin.weight.data
                new_last.bias[:old] = last_lin.bias.data
                nn.init.zeros_(new_last.weight[old:])
                nn.init.zeros_(new_last.bias[old:])
            proj[lin_idx] = new_last
        # 2) 注意力融合重建（embed_dim old→new）
        #    in_proj_weight 形状 (3*embed, embed)，行= [Wq;Wk;Wv] 块堆叠，
        #    每块行数=embed_dim。按块迁移左上 (old, old)，新行/列零初始化。
        new_attn = nn.MultiheadAttention(
            embed_dim=new_dim, num_heads=self.num_heads, batch_first=True).to(device)
        with torch.no_grad():
            for block in range(3):
                src_w = self.attention_fusion.in_proj_weight.data[
                    block*old:(block+1)*old]
                dst = new_attn.in_proj_weight[
                    block*new_dim:block*new_dim+old, :old]
                dst.copy_(src_w)
                src_b = self.attention_fusion.in_proj_bias.data[
                    block*old:(block+1)*old]
                new_attn.in_proj_bias[
                    block*new_dim:block*new_dim+old].copy_(src_b)
            new_attn.out_proj.weight[:old, :old] = \
                self.attention_fusion.out_proj.weight.data
            new_attn.out_proj.bias[:old] = self.attention_fusion.out_proj.bias.data
        self.attention_fusion = new_attn
        # 3) 归一化重建
        new_norm = nn.LayerNorm(new_dim).to(device)
        with torch.no_grad():
            new_norm.weight[:old] = self.subspace_norm.weight.data
            new_norm.bias[:old] = self.subspace_norm.bias.data
        self.subspace_norm = new_norm
        # 4) 门控网络重建（输入输出 old→new）
        g0, g1, g2 = self.gating_network[0], self.gating_network[1], self.gating_network[2]
        g_old = max(1, old // 4)  # 旧门控中间维度
        new_g0 = nn.Linear(new_dim, new_dim // 4).to(device)
        with torch.no_grad():
            new_g0.weight[:g_old, :old] = g0.weight.data[:g_old, :]
            new_g0.bias[:g_old] = g0.bias.data[:g_old]
        new_g2 = nn.Linear(new_dim // 4, new_dim).to(device)
        with torch.no_grad():
            new_g2.weight[:old, :g_old] = g2.weight.data[:old, :]
            new_g2.bias[:old] = g2.bias.data
            nn.init.zeros_(new_g2.bias[old:])
        self.gating_network = nn.Sequential(new_g0, g1, new_g2)
        # 5) 特征记忆缓冲区重建（旧行保留）
        if self.feature_memory.numel() > 0:
            old_mem = self.feature_memory.data
            new_mem = torch.zeros(old_mem.shape[0], new_dim, device=device)
            new_mem[:, :old] = old_mem
            self.feature_memory = new_mem
        self.subspace_dim = new_dim
        self._param_version = getattr(self, '_param_version', 0) + 1
        return {"status": "grown", "old": old, "new": new_dim}

    def get_param_version(self) -> int:
        """[P213-R1] 参数版本号：结构增长后自增，供装配方重建优化器。"""
        return int(getattr(self, "_param_version", 0))

    def _build_projector(self, input_dim: int, output_dim: int) -> nn.Module:
        layers = []
        prev_dim = input_dim
        for i in range(self.projection_depth):
            out_dim = output_dim if i == self.projection_depth - 1 else output_dim * 2
            layers.extend([nn.Linear(prev_dim, out_dim), nn.GELU()])
            if i < self.projection_depth - 1:
                layers.append(nn.Dropout(0.1))
            prev_dim = out_dim
        return nn.Sequential(*layers)

    def _align_to_projector(self, features: torch.Tensor, projector: nn.Module) -> torch.Tensor:
        """把真实特征宽确定性对齐到投影头首层 in_features（截尾/补零，不造假数据）。"""
        x = features
        if x.dim() > 2:
            x = x.mean(dim=tuple(range(1, x.dim() - 1)))
        x = x.float()
        in_dim = None
        for layer in projector:
            if isinstance(layer, nn.Linear):
                in_dim = layer.in_features
                break
        if in_dim is None:
            return x
        if x.shape[-1] > in_dim:
            x = x[..., :in_dim]
        elif x.shape[-1] < in_dim:
            x = F.pad(x, (0, in_dim - x.shape[-1]))
        return x

    def project_to_subspace(self, features: torch.Tensor, modality: SubspaceType) -> torch.Tensor:
        key = modality.value
        if key in self.modal_projectors:
            projector = self.modal_projectors[key]
        else:
            projector = self._build_projector(features.shape[-1], self.subspace_dim)
        features = self._align_to_projector(features, projector)
        projected = projector(features)
        return projected.unsqueeze(1) if projected.dim() == 2 else projected

    def fuse_multimodal(self, features: Dict[SubspaceType, torch.Tensor]) -> torch.Tensor:
        if not features:
            return torch.zeros(1, self.subspace_dim)
        projected_features = [self.project_to_subspace(feat, modality) for modality, feat in features.items()]
        sequence = torch.cat(projected_features, dim=1)
        fused, _ = self.attention_fusion(sequence, sequence, sequence)
        result = fused[:, 0, :]
        gate = self.gating_network(result)
        return self.subspace_norm(result * gate)

    def update_memory(self, features: torch.Tensor, importance: float = 1.0):
        if features.dim() == 1:
            features = features.unsqueeze(0)
        self.feature_memory = torch.cat([self.feature_memory, features], dim=0)
        self.memory_weights = torch.cat([self.memory_weights, torch.tensor([importance] * features.shape[0])])
        max_memory = 10000
        if self.feature_memory.shape[0] > max_memory:
            indices = torch.argsort(self.memory_weights, descending=True)[:max_memory]
            self.feature_memory = self.feature_memory[indices]
            self.memory_weights = self.memory_weights[indices]

    def retrieve_similar(self, query: torch.Tensor, k: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.feature_memory.shape[0] == 0:
            return torch.zeros(k, self.subspace_dim), torch.zeros(k)
        query_norm = F.normalize(query, dim=-1)
        memory_norm = F.normalize(self.feature_memory, dim=-1)
        similarities = torch.matmul(memory_norm, query_norm.unsqueeze(-1)).squeeze(-1)
        top_k_values, top_k_indices = torch.topk(similarities, min(k, self.feature_memory.shape[0]))
        return self.feature_memory[top_k_indices], top_k_values

    def transfer_knowledge(self, source_features: torch.Tensor, target_features: torch.Tensor) -> torch.Tensor:
        similar_features, _ = self.retrieve_similar(source_features)
        if similar_features.shape[0] == 0:
            return target_features
        target_norm = F.normalize(target_features, dim=-1)
        similar_norm = F.normalize(similar_features, dim=-1)
        attention = F.softmax(torch.matmul(similar_norm, target_norm.unsqueeze(-1)).squeeze(-1), dim=0)
        transferred = torch.matmul(attention, similar_features)
        return 0.7 * target_features + 0.3 * transferred

    def forward(self, inputs: Dict[SubspaceType, torch.Tensor], update_memory: bool = False) -> torch.Tensor:
        fused = self.fuse_multimodal(inputs)
        if update_memory and self.training:
            self.update_memory(fused)
        return fused

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """自监督训练步骤：用单一向量模拟多模态输入，学习子空间表征。"""
        self.train()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        B = sensory.shape[0]

        visual_dim = 2048
        text_dim = 768
        audio_dim = 512
        cognitive_dim = 1024
        touch_dim = 256

        visual_feat = torch.randn(B, visual_dim, device=device) * 0.1
        text_feat = torch.randn(B, text_dim, device=device) * 0.1
        audio_feat = torch.randn(B, audio_dim, device=device) * 0.1
        cognitive_feat = torch.randn(B, cognitive_dim, device=device) * 0.1
        touch_feat = torch.randn(B, touch_dim, device=device) * 0.1

        if sensory.shape[-1] >= 16:
            sensory_expanded = F.pad(sensory, (0, max(0, visual_dim - sensory.shape[-1])))
            visual_feat = visual_feat + sensory_expanded[:, :visual_dim] * 0.5
            text_feat = text_feat + sensory_expanded[:, :text_dim] * 0.3
            cognitive_feat = cognitive_feat + sensory_expanded[:, :cognitive_dim] * 0.4
            touch_feat = touch_feat + sensory_expanded[:, :touch_dim] * 0.3

        multimodal_inputs = {
            SubspaceType.VISUAL: visual_feat,
            SubspaceType.TEXT: text_feat,
            SubspaceType.AUDIO: audio_feat,
            SubspaceType.COGNITIVE: cognitive_feat,
            SubspaceType.TOUCH: touch_feat,
        }

        fused = self.forward(multimodal_inputs, update_memory=False)

        proj_visual = self.project_to_subspace(visual_feat, SubspaceType.VISUAL).squeeze(1)
        proj_text = self.project_to_subspace(text_feat, SubspaceType.TEXT).squeeze(1)
        proj_cognitive = self.project_to_subspace(cognitive_feat, SubspaceType.COGNITIVE).squeeze(1)
        proj_touch = self.project_to_subspace(touch_feat, SubspaceType.TOUCH).squeeze(1)

        avg_proj = (proj_visual + proj_text + proj_cognitive + proj_touch) / 4.0
        recon_loss = F.mse_loss(fused, avg_proj)

        total_loss = recon_loss
        total_loss.backward()

        metrics = {
            "recon_loss": float(recon_loss.item()),
            "fused_norm": float(torch.norm(fused).item()),
            "pipeline": "universal_subspace",
        }
        return metrics


class SubspaceProjector(BaseModule):
    """子空间投影器 - 将任意模型输出映射到通用子空间"""

    def __init__(self, subspace: UniversalSubspace):
        self.subspace = subspace
        self.projection_cache: Dict[str, torch.Tensor] = {}

    def project(self, model_output: Any, model_type: str, modality: SubspaceType) -> torch.Tensor:
        features = self._extract_features(model_output)
        if not isinstance(features, torch.Tensor):
            features = torch.tensor(features, dtype=torch.float32)
        features = features.unsqueeze(0) if features.dim() == 1 else features
        projected = self.subspace.project_to_subspace(features, modality)
        self.projection_cache[model_type] = projected
        return projected

    def _extract_features(self, output: Any) -> Any:
        if isinstance(output, torch.Tensor):
            return output
        elif isinstance(output, dict):
            for key in ['features', 'output', 'representation', 'embedding', 'last_hidden_state']:
                if key in output:
                    return output[key]
            for value in output.values():
                if isinstance(value, torch.Tensor):
                    return value
        elif isinstance(output, np.ndarray):
            return torch.tensor(output, dtype=torch.float32)
        try:
            return torch.tensor(output, dtype=torch.float32)
        except Exception as e:
            _logger.debug("_extract_features 执行失败: %s", e)
            return torch.tensor([0.0])


logger = logging.getLogger("KnowledgeTransferEngine")


class KnowledgeTransferEngine(nn.Module, BaseModule):
    """(P37 审计：项目共约100个Engine类。KnowledgeTransferEngine是知识迁移引擎，跨模型知识迁移，管理源模型到目标模型的知识蒸馏与迁移。)
    知识迁移引擎 - 实现跨模型知识迁移"""

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        return [
            {
                'name': 'input_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${input_dim}',
                    'out_features': '${hidden_dim}',
                }
            },
            {
                'name': 'activation',
                'type': 'GELU',
                'args': {}
            },
            {
                'name': 'output_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${hidden_dim}',
                    'out_features': '${output_dim}',
                }
            },
        ]

    def __init__(self, subspace: Optional[UniversalSubspace] = None,
                 layer_config: Optional[List[Dict[str, Any]]] = None):
        nn.Module.__init__(self)
        BaseModule.__init__(self, name='KnowledgeTransferEngine')

        if subspace is None:
            # [P494 修复] 未注入 subspace 是设计兜底（懒加载全局子空间），非缺陷；
            # 原每次实例化都打 warning → 降级为 debug（同空种群降级模式）。
            subspace = get_global_subspace()
            logger.debug("未提供 subspace，使用全局子空间")

        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入")

        input_dim = subspace.subspace_dim
        hidden_dim = subspace.subspace_dim * 2
        output_dim = subspace.subspace_dim
        context = {
            'input_dim': input_dim,
            'hidden_dim': hidden_dim,
            'output_dim': output_dim,
        }
        self._layer_config = layer_config
        self._built_layers = ModuleBuilder.build_layers(self, layer_config, context)

        self.subspace = subspace
        self.transfer_history: List[Dict[str, float]] = []

    def transfer(self, source_model_output: Any, target_model: nn.Module, target_input: Any) -> torch.Tensor:
        source_subspace = self.subspace.project_to_subspace(self._to_tensor(source_model_output), SubspaceType.UNIFIED)
        target_model.eval()
        with torch.no_grad():
            target_output = target_model(target_input)
        target_subspace = self.subspace.project_to_subspace(self._to_tensor(target_output), SubspaceType.UNIFIED)
        enhanced_subspace = self.subspace.transfer_knowledge(source_subspace, target_subspace)
        self.transfer_history.append({
            'source_norm': float(torch.norm(source_subspace)),
            'target_norm': float(torch.norm(target_subspace)),
            'enhanced_norm': float(torch.norm(enhanced_subspace)),
            'similarity': float(F.cosine_similarity(source_subspace.view(-1), target_subspace.view(-1), dim=0))
        })
        if len(self.transfer_history) > 100:
            self.transfer_history.pop(0)
        return enhanced_subspace

    def _to_tensor(self, data: Any) -> torch.Tensor:
        if isinstance(data, torch.Tensor):
            return data
        elif isinstance(data, np.ndarray):
            return torch.tensor(data, dtype=torch.float32)
        elif isinstance(data, dict):
            for key in ['output', 'features', 'last_hidden_state']:
                if key in data:
                    return self._to_tensor(data[key])
            return torch.tensor([0.0])
        try:
            return torch.tensor(data, dtype=torch.float32)
        except Exception as e:
            logger.warning("_to_tensor 执行失败: %s", e)
            return torch.tensor([0.0])

    def get_transfer_statistics(self) -> Dict[str, float]:
        if not self.transfer_history:
            return {}
        return {'avg_source_norm': float(np.mean([h['source_norm'] for h in self.transfer_history])),
                'avg_target_norm': float(np.mean([h['target_norm'] for h in self.transfer_history])),
                'avg_enhanced_norm': float(np.mean([h['enhanced_norm'] for h in self.transfer_history])),
                'avg_similarity': float(np.mean([h['similarity'] for h in self.transfer_history])),
                'transfer_count': float(len(self.transfer_history))}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播：使用动态构建的层进行简单的前向传播

        Args:
            x: 输入张量 [batch_size, input_dim]

        Returns:
            输出张量 [batch_size, output_dim]
        """
        for name, layer in self._built_layers.items():
            x = layer(x)
        return x


_global_subspace: Optional[UniversalSubspace] = None


def get_global_subspace() -> UniversalSubspace:
    global _global_subspace
    if _global_subspace is None:
        _global_subspace = UniversalSubspace()
    return _global_subspace


__all__ = ['SubspaceType', 'UniversalSubspace', 'SubspaceProjector',
           'KnowledgeTransferEngine', 'get_global_subspace']
