# -*- coding: utf-8 -*-
"""
知识扩散引擎 — 把语言区域的预训练知识扩散到全脑其他脑区

解决问题：
    加载了第三方语言模型权重之后，知识只在语言区域
    视觉、听觉、世界模型这些脑区还是随机初始化的
    怎么把语言区域的知识"分享"给其他脑区？

实现方式：
    1. 跨脑区注意力扩散 — 其他脑区通过交叉注意力从语言区提取知识
    2. 对齐损失扩散 — 训练时加损失，让其他脑区的表示和语言表示对齐
    3. 分层扩散 — 低层先对齐，高层再对齐

创建时间：2026-09-16
关联事故：P310 第三方权重对齐与语言模型树缺失事故
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, List


class CrossBrainKnowledgeDiffusion(nn.Module):
    """
    跨脑区知识扩散器

    功能：
        把语言区域的表示，通过交叉注意力扩散到其他脑区

    用法：
        diffuser = CrossBrainKnowledgeDiffusion(
            language_dim=896,
            target_dim=512,
            target_name="vision",
        )
        diffused = diffuser(
            language_representation=lang_feat,  # [batch, seq_len, 896]
            target_representation=vision_feat,  # [batch, seq_len, 512]
        )
    """

    def __init__(
        self,
        language_dim: int,
        target_dim: int,
        target_name: str = "unknown",
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.target_name = target_name
        self.language_dim = language_dim
        self.target_dim = target_dim

        # 如果维度不一样，先投影对齐
        self.language_proj = nn.Linear(language_dim, target_dim) if language_dim != target_dim else nn.Identity()

        # 交叉注意力：其他脑区 attend to 语言区域
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=target_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        # LayerNorm
        self.norm1 = nn.LayerNorm(target_dim)
        self.norm2 = nn.LayerNorm(target_dim)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(target_dim, target_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(target_dim * 4, target_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        target_representation: torch.Tensor,
        language_representation: torch.Tensor,
        target_mask: Optional[torch.Tensor] = None,
        language_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        前向计算：把语言知识扩散到目标脑区

        参数：
            target_representation: 目标脑区的表示 [batch, seq_len, target_dim]
            language_representation: 语言区域的表示 [batch, seq_len, language_dim]

        返回：
            扩散后的目标脑区表示 [batch, seq_len, target_dim]
        """
        # 投影语言维度到目标维度
        lang_proj = self.language_proj(language_representation)

        # 残差连接 + 交叉注意力
        residual = target_representation
        attn_out, _ = self.cross_attn(
            query=target_representation,
            key=lang_proj,
            value=lang_proj,
            key_padding_mask=language_mask,
        )
        x = self.norm1(residual + attn_out)

        # FFN + 残差
        residual = x
        ffn_out = self.ffn(x)
        x = self.norm2(residual + ffn_out)

        return x


class KnowledgeDiffusionEngine:
    """
    全脑知识扩散引擎 — 管理所有脑区的知识扩散

    功能：
        1. 管理所有脑区到语言区的扩散器
        2. 计算扩散损失（对齐损失）
        3. 训练时自动把语言知识扩散到全脑

    用法：
        engine = KnowledgeDiffusionEngine(
            language_dim=896,
            brain_dims={
                "vision": 512,
                "auditory": 256,
                "world_model": 384,
            }
        )
        # 前向：扩散知识
        updated_reprs = engine.diffuse_all(
            language_repr=lang_feat,
            brain_reprs={
                "vision": vision_feat,
                "auditory": audio_feat,
                ...
            }
        )
        # 计算对齐损失
        loss = engine.compute_alignment_loss(updated_reprs)
    """

    def __init__(
        self,
        language_dim: int,
        brain_dims: Dict[str, int],
        alignment_loss_weight: float = 0.1,
        common_dim: int = 128,
    ):
        self.language_dim = language_dim
        self.brain_dims = brain_dims
        self.alignment_loss_weight = alignment_loss_weight
        self.common_dim = common_dim

        # 为每个脑区创建扩散器
        self.diffusers = nn.ModuleDict()
        for brain_name, dim in brain_dims.items():
            self.diffusers[brain_name] = CrossBrainKnowledgeDiffusion(
                language_dim=language_dim,
                target_dim=dim,
                target_name=brain_name,
            )

        # 对齐投影层：把不同维度都投影到公共维度
        self.alignment_proj_lang = nn.Linear(language_dim, common_dim)
        self.alignment_proj_brain = nn.ModuleDict()
        for brain_name, dim in brain_dims.items():
            self.alignment_proj_brain[brain_name] = nn.Linear(dim, common_dim)

    def diffuse_all(
        self,
        language_representation: torch.Tensor,
        brain_representations: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        把语言知识扩散到所有脑区

        返回：更新后的所有脑区表示
        """
        updated = {}
        for brain_name, repr_tensor in brain_representations.items():
            if brain_name in self.diffusers:
                # 用扩散器更新这个脑区的表示
                updated[brain_name] = self.diffusers[brain_name](
                    target_representation=repr_tensor,
                    language_representation=language_representation,
                )
            else:
                # 没有扩散器的脑区，保持原样
                updated[brain_name] = repr_tensor
        return updated

    def compute_alignment_loss(
        self,
        language_representation: torch.Tensor,
        brain_representations: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        计算对齐损失 — 让其他脑区的表示和语言表示在同一个空间里对齐

        原理：
            1. 先对两个表示做均值池化，得到全局语义向量
            2. 再投影到公共维度空间
            3. 计算余弦距离损失
        """
        total_loss = torch.tensor(0.0, device=language_representation.device)

        # 语言表示投影到公共维度
        lang_mean = language_representation.mean(dim=1)  # [batch, lang_dim]
        lang_common = self.alignment_proj_lang(lang_mean)  # [batch, common_dim]
        lang_common_norm = F.normalize(lang_common, p=2, dim=-1)

        for brain_name, repr_tensor in brain_representations.items():
            if brain_name not in self.alignment_proj_brain:
                continue

            # 脑区表示投影到公共维度
            brain_mean = repr_tensor.mean(dim=1)  # [batch, brain_dim]
            brain_common = self.alignment_proj_brain[brain_name](brain_mean)  # [batch, common_dim]
            brain_common_norm = F.normalize(brain_common, p=2, dim=-1)

            # 余弦距离损失
            loss = 1 - F.cosine_similarity(brain_common_norm, lang_common_norm, dim=-1).mean()
            total_loss = total_loss + loss

        # 加权
        return total_loss * self.alignment_loss_weight

    def get_diffusion_summary(self) -> Dict[str, any]:
        """获取扩散引擎摘要"""
        return {
            "language_dim": self.language_dim,
            "brain_count": len(self.diffusers),
            "diffused_brains": list(self.diffusers.keys()),
            "alignment_loss_weight": self.alignment_loss_weight,
        }


class IncrementalKnowledgeDiffusion:
    """
    渐进式知识扩散 — 不是一下子全扩散，而是慢慢扩散

    原理：
        就像人脑一样，不是一下子就把语言知识扩散到所有脑区
        而是先扩散到低层（感知层），再扩散到高层（认知层）
        先扩散通用知识，再扩散专门知识

    阶段：
        Phase 1: 低层对齐（感知层）— 视觉/听觉的表示和语言表示对齐
        Phase 2: 中层对齐（表征层）— 世界模型、记忆层对齐
        Phase 3: 高层对齐（认知层）— 认知矩阵、决策层对齐
    """

    def __init__(
        self,
        n_phases: int = 3,
        diffusion_ratio_per_phase: float = 0.33,
    ):
        self.n_phases = n_phases
        self.diffusion_ratio_per_phase = diffusion_ratio_per_phase
        self.current_phase = 1  # 从第一阶段开始

    def get_active_brains(self) -> List[str]:
        """
        获取当前阶段应该扩散的脑区

        Phase 1: 视觉、听觉（感知层）
        Phase 2: + 世界模型、记忆（表征层）
        Phase 3: + 认知矩阵、决策（认知层）
        """
        all_brains = {
            1: ["vision", "auditory"],
            2: ["vision", "auditory", "world_model", "memory"],
            3: ["vision", "auditory", "world_model", "memory", "cognitive_matrix", "decision"],
        }
        return all_brains.get(self.current_phase, all_brains[3])

    def advance_phase(self):
        """进入下一阶段"""
        if self.current_phase < self.n_phases:
            self.current_phase += 1
            print(f"知识扩散进入第 {self.current_phase} 阶段")

    def get_diffusion_weight(self) -> float:
        """获取当前阶段的扩散权重"""
        return self.diffusion_ratio_per_phase * self.current_phase
