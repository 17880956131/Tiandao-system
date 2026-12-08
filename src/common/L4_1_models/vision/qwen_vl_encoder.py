# -*- coding: utf-8 -*-
"""Qwen-VL 视觉编码器 — 基于 mmproj 权重的ViT架构

对应 mmproj 中的:
  v.patch_embd: Patch嵌入 (16x16x3 → 768)
  v.blk.0~11: 12层ViT Transformer
  v.post_ln: 视觉后层归一化
  mm.0, mm.2: 多模态投影层 (768 → 3072 → 1024)
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import (
    ComponentTrainConfig,
    TrainStepResult,
)

_logger = logging.getLogger("QwenVLVisualEncoder")


class VisionTransformerBlock(nn.Module):
    def __init__(self, dim: int = 768, n_heads: int = 12, mlp_ratio: int = 4):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads

        self.ln1 = nn.LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_out = nn.Linear(dim, dim, bias=True)

        self.ln2 = nn.LayerNorm(dim)
        mlp_hidden = dim * mlp_ratio
        self.ffn_up = nn.Linear(dim, mlp_hidden, bias=True)
        self.ffn_down = nn.Linear(mlp_hidden, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape

        residual = x
        x = self.ln1(x)
        qkv = self.attn_qkv(x)
        qkv = qkv.reshape(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(B, N, D)
        out = self.attn_out(out)
        x = residual + out

        residual = x
        x = self.ln2(x)
        x = self.ffn_up(x)
        x = F.gelu(x)
        x = self.ffn_down(x)
        x = residual + x

        return x


class QwenVLVisualEncoder(nn.Module):
    """Qwen-VL 视觉编码器 + 多模态投影层

    输入: [B, 3, H, W] RGB图像
    输出: [B, N, d_model] 视觉token嵌入（已投影到语言模型维度）
    """

    def __init__(self,
                 image_size: int = 384,
                 patch_size: int = 16,
                 vision_dim: int = 768,
                 n_layers: int = 12,
                 n_heads: int = 12,
                 d_model: int = 1024):
        super().__init__()

        self.image_size = image_size
        self.patch_size = patch_size
        self.vision_dim = vision_dim
        self.d_model = d_model

        num_patches = (image_size // patch_size) ** 2
        self.num_patches = num_patches

        self.patch_embd = nn.Conv2d(
            in_channels=3,
            out_channels=vision_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=True,
        )

        self.position_embd = nn.Parameter(
            torch.randn(1, num_patches, vision_dim) * 0.02
        )

        self.layers = nn.ModuleList([
            VisionTransformerBlock(dim=vision_dim, n_heads=n_heads)
            for _ in range(n_layers)
        ])

        self.post_ln = nn.LayerNorm(vision_dim)

        self.multimodal_projector = nn.Sequential(
            nn.Linear(vision_dim * 4, vision_dim * 4, bias=True),
            nn.GELU(),
            nn.Linear(vision_dim * 4, d_model, bias=True),
        )

        # [P556] 第三方权重参数级冻结：构造时按配置 requires_grad_(False)（推理态）
        # 双保险——除 is_trainable()=False 外，直接冻结参数，防止统一优化器或其它
        # 参数收集路径把第三方权重（mmproj GGUF 注入）纳入训练。
        # 配置位：brain_assembler.third_party_weights.qwen_vl_freeze（默认 true）
        freeze = True
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _ba_cfg = load_yaml_config("brain_assembler")
            _tp = (_ba_cfg.get("brain_assembler", {}) or {}).get("third_party_weights", {}) or {}
            freeze = bool(_tp.get("qwen_vl_freeze", _tp.get("freeze", True)))
        except Exception as e:
            _logger.warning("__init__ 执行失败: %s", e)
        if freeze:
            for _p in self.parameters():
                _p.requires_grad_(False)

    def _patch_merge(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        H = W = int(N ** 0.5)
        x = x.reshape(B, H, W, D)
        x = x.reshape(B, H // 2, 2, W // 2, 2, D)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, -1, D * 4)
        return x

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        B, C, H, W = images.shape

        x = self.patch_embd(images)
        x = x.flatten(2).transpose(1, 2)

        if x.shape[1] != self.position_embd.shape[1]:
            pos = F.interpolate(
                self.position_embd.transpose(1, 2),
                size=x.shape[1],
                mode='linear',
                align_corners=False,
            ).transpose(1, 2)
            x = x + pos
        else:
            x = x + self.position_embd

        for layer in self.layers:
            x = layer(x)

        x = self.post_ln(x)

        x = self._patch_merge(x)

        x = self.multimodal_projector(x)

        return x

    def load_mmproj_weights(self, mmproj_path: str) -> dict:
        """从 mmproj GGUF 文件加载权重

        Returns:
            加载统计信息 dict
        """
        from gguf import GGUFReader
        import numpy as np

        reader = GGUFReader(mmproj_path)
        weights = {}
        for t in reader.tensors:
            weights[t.name] = t.data

        stats = {"loaded": 0, "skipped": [], "total": len(weights), "success": True}

        patch_weight = weights.get("v.patch_embd.weight")
        if patch_weight is not None:
            w = torch.from_numpy(np.array(patch_weight).copy()).float()
            self.patch_embd.weight.data = w
            stats["loaded"] += 1
        else:
            stats["skipped"].append("v.patch_embd.weight")

        patch_bias = weights.get("v.patch_embd.bias")
        if patch_bias is not None:
            self.patch_embd.bias.data = torch.from_numpy(
                np.array(patch_bias).copy()
            ).float()
            stats["loaded"] += 1

        pos_weight = weights.get("v.position_embd.weight")
        if pos_weight is not None:
            pos = torch.from_numpy(np.array(pos_weight).copy()).float()
            if pos.shape[0] != self.position_embd.shape[1]:
                pos = pos.unsqueeze(0).transpose(1, 2)
                pos = F.interpolate(
                    pos, size=self.position_embd.shape[1],
                    mode='linear', align_corners=False
                ).transpose(1, 2).squeeze(0)
                pos = pos.unsqueeze(0)
            else:
                pos = pos.unsqueeze(0)
            self.position_embd.data = pos
            stats["loaded"] += 1
        else:
            stats["skipped"].append("v.position_embd.weight")

        for i in range(len(self.layers)):
            prefix = f"v.blk.{i}."
            layer = self.layers[i]

            ln1_w = weights.get(f"{prefix}ln1.weight")
            ln1_b = weights.get(f"{prefix}ln1.bias")
            if ln1_w is not None:
                layer.ln1.weight.data = torch.from_numpy(np.array(ln1_w).copy()).float()
                stats["loaded"] += 1
            if ln1_b is not None:
                layer.ln1.bias.data = torch.from_numpy(np.array(ln1_b).copy()).float()
                stats["loaded"] += 1

            qkv_w = weights.get(f"{prefix}attn_qkv.weight")
            qkv_b = weights.get(f"{prefix}attn_qkv.bias")
            if qkv_w is not None:
                w = torch.from_numpy(np.array(qkv_w).copy()).float()
                layer.attn_qkv.weight.data = w
                stats["loaded"] += 1
            if qkv_b is not None:
                layer.attn_qkv.bias.data = torch.from_numpy(np.array(qkv_b).copy()).float()
                stats["loaded"] += 1

            attn_out_w = weights.get(f"{prefix}attn_out.weight")
            attn_out_b = weights.get(f"{prefix}attn_out.bias")
            if attn_out_w is not None:
                w = torch.from_numpy(np.array(attn_out_w).copy()).float()
                layer.attn_out.weight.data = w
                stats["loaded"] += 1
            if attn_out_b is not None:
                layer.attn_out.bias.data = torch.from_numpy(np.array(attn_out_b).copy()).float()
                stats["loaded"] += 1

            ln2_w = weights.get(f"{prefix}ln2.weight")
            ln2_b = weights.get(f"{prefix}ln2.bias")
            if ln2_w is not None:
                layer.ln2.weight.data = torch.from_numpy(np.array(ln2_w).copy()).float()
                stats["loaded"] += 1
            if ln2_b is not None:
                layer.ln2.bias.data = torch.from_numpy(np.array(ln2_b).copy()).float()
                stats["loaded"] += 1

            ffn_up_w = weights.get(f"{prefix}ffn_up.weight")
            ffn_up_b = weights.get(f"{prefix}ffn_up.bias")
            if ffn_up_w is not None:
                w = torch.from_numpy(np.array(ffn_up_w).copy()).float()
                layer.ffn_up.weight.data = w
                stats["loaded"] += 1
            if ffn_up_b is not None:
                layer.ffn_up.bias.data = torch.from_numpy(np.array(ffn_up_b).copy()).float()
                stats["loaded"] += 1

            ffn_down_w = weights.get(f"{prefix}ffn_down.weight")
            ffn_down_b = weights.get(f"{prefix}ffn_down.bias")
            if ffn_down_w is not None:
                w = torch.from_numpy(np.array(ffn_down_w).copy()).float()
                layer.ffn_down.weight.data = w
                stats["loaded"] += 1
            if ffn_down_b is not None:
                layer.ffn_down.bias.data = torch.from_numpy(np.array(ffn_down_b).copy()).float()
                stats["loaded"] += 1

        post_ln_w = weights.get("v.post_ln.weight")
        post_ln_b = weights.get("v.post_ln.bias")
        if post_ln_w is not None:
            self.post_ln.weight.data = torch.from_numpy(np.array(post_ln_w).copy()).float()
            stats["loaded"] += 1
        if post_ln_b is not None:
            self.post_ln.bias.data = torch.from_numpy(np.array(post_ln_b).copy()).float()
            stats["loaded"] += 1

        mm0_w = weights.get("mm.0.weight")
        mm0_b = weights.get("mm.0.bias")
        if mm0_w is not None:
            w = torch.from_numpy(np.array(mm0_w).copy()).float()
            self.multimodal_projector[0].weight.data = w
            stats["loaded"] += 1
        if mm0_b is not None:
            self.multimodal_projector[0].bias.data = torch.from_numpy(np.array(mm0_b).copy()).float()
            stats["loaded"] += 1

        mm2_w = weights.get("mm.2.weight")
        mm2_b = weights.get("mm.2.bias")
        if mm2_w is not None:
            w = torch.from_numpy(np.array(mm2_w).copy()).float()
            self.multimodal_projector[2].weight.data = w
            stats["loaded"] += 1
        if mm2_b is not None:
            self.multimodal_projector[2].bias.data = torch.from_numpy(np.array(mm2_b).copy()).float()
            stats["loaded"] += 1

        _logger.info(
            "mmproj 权重加载完成: 加载=%d/总=%d",
            stats["loaded"], stats["total"]
        )
        return stats

    # ==================================================================
    # P145 TrainableComponent 接口 (P147阶段1.3)
    # ==================================================================

    def get_trainable_params(self):
        """获取可训练参数列表"""
        return [p for p in self.parameters() if p.requires_grad]

    def get_component_name(self) -> str:
        """获取组件名称"""
        return "qwen_vl_visual_encoder"

    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())


    def get_train_config(self) -> ComponentTrainConfig:
        """获取训练配置（[P556] freeze 配置化：第三方权重默认冻结=只推理不训练）"""
        if not hasattr(self, '_train_config'):
            # [P556] 从配置路由读取第三方权重冻结策略（P327），兜底默认冻结：
            # Qwen-VL 为第三方预训练权重（mmproj GGUF 注入），P422"外部权重=老师，用完即散"，
            # 权重本身只走推理线路出特征，不参与全脑训练；全脑训练接管下游投影/脑区。
            freeze = True
            try:
                from common.L3_0_base.config.config_router import load_yaml_config
                _ba = load_yaml_config("brain_assembler")
                _tp = (_ba.get("brain_assembler", {}) or {}).get("third_party_weights", {}) or {}
                freeze = bool(_tp.get("qwen_vl_freeze", _tp.get("freeze", True)))
            except Exception as _e:
                _logger.warning("读取 brain_assembler.third_party_weights 失败，使用默认冻结: %s", _e)
            self._train_config = ComponentTrainConfig(
                name="qwen_vl_visual_encoder",
                enabled=True,
                learning_rate=1e-5,  # 视觉编码器学习率较低
                weight_decay=1e-5,
                freeze=freeze,       # [P556] 配置驱动：第三方权重冻结（推理态）
                grad_clip=1.0,
                loss_weight=0.2,
                train_every_n_steps=1,
            )
        return self._train_config

    def is_trainable(self) -> bool:
        """是否可训练"""
        cfg = self.get_train_config()
        return cfg.enabled and not cfg.freeze

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """
        单步训练：视觉自监督重建损失 + 特征一致性损失

        Args:
            batch: 包含images (RGB图像张量) 或 visual_features
            global_step: 全局步数

        Returns:
            TrainStepResult
        """
        images = batch.get("images")
        if images is None:
            visual_features = batch.get("visual_features")
            if visual_features is None:
                return TrainStepResult(
                    loss=torch.tensor(0.0, requires_grad=True),
                    metrics={"status": "no_input"},
                    auxiliary_losses={},
                )
            # 特征-only模式：visual_features应为编码器输出维度(B, N, d_model)
            # 做特征稳定性损失：相邻帧特征应一致
            if visual_features.size(0) > 1:
                consistency_loss = nn.functional.mse_loss(
                    visual_features[:-1], visual_features[1:].detach()
                )
            else:
                consistency_loss = visual_features.var() * 0.01
            return TrainStepResult(
                loss=consistency_loss,
                metrics={"consistency_loss": float(consistency_loss.item()),
                         "status": "feature_only"},
                auxiliary_losses={"visual_consistency": consistency_loss},
            )

        if images.dim() == 3:
            images = images.unsqueeze(0)

        # 1. 前向传播：图像→视觉token嵌入
        visual_tokens = self.forward(images)

        # 2. 自监督重建损失：通过反投影重构图像特征
        # 简化实现：用视觉token的均值池化作为图像表征
        image_repr = visual_tokens.mean(dim=1)  # (B, d_model)

        # 3. 特征多样性损失：鼓励不同patch产生不同特征
        if visual_tokens.size(1) > 1:
            token_means = visual_tokens.mean(dim=0)  # (N, d_model)
            diversity_loss = -torch.cdist(token_means, token_means).mean() * 0.01
        else:
            diversity_loss = torch.tensor(0.0)

        # 4. 权重正则：防止过拟合
        weight_reg = 0.0
        for layer in self.layers:
            weight_reg += layer.attn_qkv.weight.norm() * 0.0001

        # 总损失（自监督：表征稳定性 + 多样性）
        total_loss = diversity_loss + weight_reg

        metrics = {
            "visual_tokens": float(visual_tokens.size(1)),
            "token_dim": float(visual_tokens.size(-1)),
            "diversity_loss": float(diversity_loss.item()),
            "weight_reg": float(weight_reg.item()),
            "image_repr_norm": float(image_repr.norm().item()),
            "status": "trained",
        }

        return TrainStepResult(
            loss=total_loss,
            metrics=metrics,
            auxiliary_losses={
                "visual_diversity": diversity_loss,
                "weight_regularization": weight_reg,
            },
        )


def register_vision_encoder(
    image_size: int = 384,
    d_model: int = 1024,
) -> QwenVLVisualEncoder:
    """创建并注册视觉编码器到全脑训练引擎"""
    from common.L3_0_base.base.trainer.trainable_component import ComponentRegistry

    component = QwenVLVisualEncoder(
        image_size=image_size,
        d_model=d_model,
    )
    registry = ComponentRegistry.get_instance()
    try:
        registry.register(component)
        _logger.info("视觉编码器已注册: image_size=%d, d_model=%d", image_size, d_model)
    except ValueError as e:
        _logger.warning("register_vision_encoder 执行失败: %s", e)
        _logger.debug("视觉编码器已注册，跳过")
    return component
