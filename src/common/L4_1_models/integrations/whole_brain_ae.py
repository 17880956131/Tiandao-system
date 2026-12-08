# -*- coding: utf-8 -*-
"""P760 世界级全脑自编码（WholeBrainAE）——Tadpole 三柱·柱1

背景（三能力审计定论）：
  重建/预测/生成三能力"有零件缺共享潜在训练机制"。组件级重建各做各的：
    R1 VisionEncoderL425（enable_decoder 时图像重建）
    R2 GenerativeVisionEncoder（z=64，自监督 MSE+edge）
    R3 VAE（视觉区流匹配生成）
  unified_latent_space yaml enabled:true 指向 UnifiedMultimodalEncoder——实查该类存在，
  但其训练目标是**模态间对比对齐**（align_vision_text 等），**不是重建**；
  全脑级"共享潜在 → 各模态解码头 MSE 重建"不存在。

柱1定位（Tadpole 设计）：
  先学重建（世界长什么样）→ 共享潜在空间；为柱2 TSN（时间演化）+ 柱3 潜在生成铺路。
  本次只做柱1——柱2/柱3 待柱1 冻结后立项。

结构（复用源格式实查后定）：
  x_v: R^64    R2 GenerativeVisionEncoder.latent_dim=64（bootstrap_adapter:580 默认64）
  x_t: R^512   P735 LanguageUnderstandingHub.forward().cls_embed（hidden_size=512，transformer.py:299）
  x_m: R^256   matrix Core._get_compact_state() = cat(mean,std) = 2*state_dim；arch_dims 实解 state_dim=128 → 256（[P765] 修正 P760 原假设 state_dim=256→512）
      │
      ├─ enc_v: Linear(64 → 128)   ─┐
      ├─ enc_t: Linear(512 → 128)  ├─→ z_shared ∈ R^128（共享潜在）
      ├─ enc_m: Linear(512 → 128)  ─┘   共享 LayerNorm(128) 归一化
      │
      ├─ dec_v: Linear(128 → 64)   → x̂_v ≈ x_v
      ├─ dec_t: Linear(128 → 512)  → x̂_t ≈ x_t
      └─ dec_m: Linear(128 → 512)  → x̂_m ≈ x_m

  Loss = w_v·MSE(x̂_v,x_v) + w_t·MSE(x̂_t,x_t) + w_m·MSE(x̂_m,x_m)
  与组件级重建**叠加不替换**——本组件是新增的全脑级共享重建层。

P145 合规红线（最重要）：
  - 继承 BaseTrainableComponent，只实现 train_step → TrainStepResult
  - 不建独立 Trainer / 独立 optimizer / 独立 backward
  - 由 WholeBrainTrainingEngine.train_component_step 统一 backward + optimizer.step
  - 注册进 trainable_components.yaml（enabled 默认 false），复用同一条统一优化器链

冻结准备（柱2 TSN 接口）：
  frozen_encoders 配置键（默认 [] 不冻结）；收敛后可列 ["visual","text","matrix"]
  冻结对应入口编码器（enc_v/enc_t/enc_m requires_grad=False），
  使共享潜在归一化+解码头稳定，供柱2 在冻结潜在上学时间演化。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult, ComponentTrainConfig

logger = logging.getLogger("P760.WholeBrainAE")


class WholeBrainAE(BaseTrainableComponent):
    """全脑自编码器——共享 128 维潜在 + 各模态解码头 MSE 重建（P145 组件）。

    与组件级重建叠加不替换；只学"把各模态已有编码压进同一 128 维潜在并重建出来"。
    """

    def __init__(
        self,
        vision_dim: int = 64,
        text_dim: int = 512,
        matrix_dim: int = 256,  # [P765] 真实 compact=2*state_dim=2*128=256（arch_dims 实解）
        system_dim: int = 8,    # [P783] P780 system_z=(B,8) float32 硬件/运行时状态张量（第4模态）
        system_bottleneck_dim: int = 16,  # [P798] 治理①：system 头收紧 8→16→8 独立瓶颈（原 8→128→8 投共享层无压缩，P798 判装饰性；16 维独立通道降低自由度）
        latent_dim: int = 128,
        loss_weight_vision: float = 1.0,
        loss_weight_text: float = 1.0,
        loss_weight_matrix: float = 1.0,
        loss_weight_system: float = 0.3,  # [P783] 系统状态重建权重（小权重：8D低SNR，核数/步号近常数，不压三真模态）
        frozen_encoders: Optional[List[str]] = None,
        real_text_source: str = "randn",  # [P766] 文本喂数开关：randn=缺失 text_cls 时组件回退随机自监督（当前生产行为）；
                                          #   hub_consciousness=期望喂数端（training_step_mixin）提供真实 text_cls(512)
                                          #   （LanguageUnderstandingHub.hidden=768 → consciousness_proj→512 真实通路，探针实证重建
                                          #    recon_text 0.78→0.0004 vs randn 基线停滞 0.27；生产热循环接线留后续 P）。
        system_enabled: bool = True,  # [P783] system_z 第4模态总开关（false=不喂 system_z，三真模态重建不受影响）
        enabled: bool = True,
        **_ignored: Any,
    ):
        super().__init__()
        self.vision_dim = int(vision_dim)
        self.text_dim = int(text_dim)
        self.matrix_dim = int(matrix_dim)
        self.system_dim = int(system_dim)  # [P783]
        self.system_bottleneck_dim = int(system_bottleneck_dim)  # [P798]
        self.real_text_source = str(real_text_source)
        self.system_enabled = bool(system_enabled)  # [P783]
        self.latent_dim = int(latent_dim)
        self.loss_w = {
            "vision": float(loss_weight_vision),
            "text": float(loss_weight_text),
            "matrix": float(loss_weight_matrix),
            "system": float(loss_weight_system),  # [P783]
        }

        # ── 各模态入口编码器：模态编码 → 共享潜在 ──
        self.enc_v = nn.Sequential(
            nn.Linear(self.vision_dim, self.latent_dim),
            nn.GELU(),
        )
        self.enc_t = nn.Sequential(
            nn.Linear(self.text_dim, self.latent_dim),
            nn.GELU(),
        )
        self.enc_m = nn.Sequential(
            nn.Linear(self.matrix_dim, self.latent_dim),
            nn.GELU(),
        )
        # [P783][P798] 第4模态：系统状态 system_z(8D) → 独立 16 维小瓶颈 → 重建回 8D。
        # P798 判原实现（8→128→8 投共享层）装饰性（batch 打乱比值=1.00000009=头忽略输入具体值，
        #   8→128 无压缩+共享层藏平凡解）；治理①=收紧独立瓶颈 8→16→8（脱离共享 128 层，降自由度）。
        # 诚实边界：16>8 仍非信息瓶颈（升维），若打乱比值仍≈1.0 需升级 ②时序预测目标 或 ③kill switch。
        self.enc_s = nn.Sequential(
            nn.Linear(self.system_dim, self.system_bottleneck_dim),
            nn.GELU(),
        )

        # ── 共享潜在归一化（三层共享同一 LayerNorm → 128 空间真正共享）──
        self.latent_norm = nn.LayerNorm(self.latent_dim)

        # ── 各模态解码头：共享潜在 → 重建模态编码 ──
        self.dec_v = nn.Linear(self.latent_dim, self.vision_dim)
        self.dec_t = nn.Linear(self.latent_dim, self.text_dim)
        self.dec_m = nn.Linear(self.latent_dim, self.matrix_dim)
        self.dec_s = nn.Linear(self.system_bottleneck_dim, self.system_dim)  # [P783][P798] 16→8 解码头

        # ── 冻结入口编码器（柱2 TSN 准备；默认不冻结）──
        self.frozen_encoders = list(frozen_encoders or [])
        self._apply_frozen_encoders()

        self._enabled = bool(enabled)
        logger.info(
            "WholeBrainAE 初始化: vision=%d text=%d matrix=%d → shared=%d | frozen=%s | real_text_source=%s",
            self.vision_dim, self.text_dim, self.matrix_dim, self.latent_dim,
            self.frozen_encoders or "[]", self.real_text_source,
        )

    # ── 冻结配置落地（柱2 接口）────────────────────────────
    def _apply_frozen_encoders(self) -> None:
        """按 frozen_encoders 冻结对应入口编码器（requires_grad=False）。"""
        enc_map = {
            "visual": self.enc_v,
            "vision": self.enc_v,
            "text": self.enc_t,
            "matrix": self.enc_m,
            "system": self.enc_s,  # [P783]
        }
        for key in self.frozen_encoders:
            enc = enc_map.get(key)
            if enc is None:
                continue
            for p in enc.parameters():
                p.requires_grad = False
            logger.info("WholeBrainAE 入口编码器已冻结: %s", key)

    # ── TrainableComponent 接口 ────────────────────────────
    def get_component_name(self) -> str:
        return "whole_brain_ae"

    def get_default_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name=self.get_component_name(),
            enabled=self._enabled,
            learning_rate=1e-3,
            weight_decay=0.0,
            freeze=False,
            grad_clip=1.0,
            loss_weight=1.0,
        )

    # ── 前向：编码 → 共享潜在 → 重建 ────────────────────────
    def _encode_to_shared(self, x: torch.Tensor, enc: nn.Module) -> torch.Tensor:
        z = enc(x)
        return self.latent_norm(z)

    def forward(self, batch: Dict[str, torch.Tensor]):
        """单步前向：返回 (重建dict, 共享潜在dict, 各模态MSE)。

        batch 期望键（任一缺失则内部不产生该模态损失——由 train_step 决定是否补随机数据）：
          vision_z:(B,vision_dim)  text_cls:(B,text_dim)  matrix_compact:(B,matrix_dim)
        """
        out: Dict[str, torch.Tensor] = {}
        zs: Dict[str, torch.Tensor] = {}
        mse: Dict[str, torch.Tensor] = {}

        x_v = batch.get("vision_z")
        if x_v is not None:
            x_v = x_v.float()
            z_v = self._encode_to_shared(x_v, self.enc_v)
            xhat_v = self.dec_v(z_v)
            out["vision"] = xhat_v
            zs["vision"] = z_v
            mse["vision"] = F.mse_loss(xhat_v, x_v)

        x_t = batch.get("text_cls")
        if x_t is not None and x_t.dim() == 2 and x_t.shape[-1] == self.text_dim:
            x_t = x_t.float()
            z_t = self._encode_to_shared(x_t, self.enc_t)
            xhat_t = self.dec_t(z_t)
            out["text"] = xhat_t
            zs["text"] = z_t
            mse["text"] = F.mse_loss(xhat_t, x_t)
        elif x_t is not None:
            # [P799] 止血守卫：上游 P770 real_hub 生产曾塞入非 (B,512) text_cls（如 32768 展平），
            #   形状不匹配会让 enc_t 抛 RuntimeError 炸掉整个组件训练。守卫=跳过 text 分支（不产生该模态
            #   loss，与缺失同语义），正常形状路径不变；根因修复在 training_step_mixin P770 生产适配。
            import logging as _lg
            _lg.getLogger("WholeBrainAE").debug(
                "[P799] text_cls 形状异常跳过: %s", tuple(x_t.shape))

        x_m = batch.get("matrix_compact")
        if x_m is not None:
            x_m = x_m.float()
            z_m = self._encode_to_shared(x_m, self.enc_m)
            xhat_m = self.dec_m(z_m)
            out["matrix"] = xhat_m
            zs["matrix"] = z_m
            mse["matrix"] = F.mse_loss(xhat_m, x_m)

        # [P783] 第4模态：system_z(8D) 重建——P780 生产的硬件/运行时状态张量。
        # [P798] 走独立瓶颈路径（enc_s→dec_s 8→16→8），不经共享 latent_norm(128)——治理①脱离共享层藏平凡解。
        # 诚实边界：缺失时不产生该模态 loss（不做 randn 幻觉——与前三模态缺失时 randn 回退不同，
        #   因为 system_z 是真实运行时信号，缺失=采集节流/异常，不应让 AE 学重建随机噪声）。
        x_s = batch.get("system_z")
        if x_s is not None:
            x_s = x_s.float()
            z_s = self.enc_s(x_s)  # [P798] 独立 16 维瓶颈（无 latent_norm）
            xhat_s = self.dec_s(z_s)
            out["system"] = xhat_s
            zs["system"] = z_s
            mse["system"] = F.mse_loss(xhat_s, x_s)

        return out, zs, mse

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """P145 标准训练步：返回带 grad_fn 的 loss，由引擎统一 backward。

        batch 缺模态时生成随机自监督数据（与 UnifiedMultimodalEncoder 同范式），
        保证任何批次都有可学信号，不硬依赖上游喂数。
        """
        device = next(self.parameters()).device
        B = int(batch.get("batch_size", 4))

        # 组装模态输入（前三模态缺则随机自监督；system_z 缺则不喂——P783 诚实不幻觉）
        feed: Dict[str, torch.Tensor] = {}
        for key, dim in (("vision_z", self.vision_dim),
                         ("text_cls", self.text_dim),
                         ("matrix_compact", self.matrix_dim)):
            v = batch.get(key)
            if v is None:
                feed[key] = torch.randn(B, dim, device=device)
            else:
                t = v if isinstance(v, torch.Tensor) else torch.as_tensor(v)
                feed[key] = t.float().to(device)
                if feed[key].dim() == 1:
                    feed[key] = feed[key].unsqueeze(0)

        # [P783] system_z：仅在真实存在且 system_enabled 时喂入（不 randn 回退——真实运行时信号不幻觉）
        if self.system_enabled:
            x_s_raw = batch.get("system_z")
            if x_s_raw is not None:
                t = x_s_raw if isinstance(x_s_raw, torch.Tensor) else torch.as_tensor(x_s_raw)
                feed["system_z"] = t.float().to(device)
                if feed["system_z"].dim() == 1:
                    feed["system_z"] = feed["system_z"].unsqueeze(0)
                # 对齐 batch_size（P780 生产已 expand 到 B；防御性裁切）
                if feed["system_z"].shape[0] != B:
                    feed["system_z"] = feed["system_z"][:B]

        _out, zs, mse = self.forward(feed)

        # 加权重建损失
        loss = None
        metrics: Dict[str, float] = {}
        for name, m in mse.items():
            w = self.loss_w.get(name, 1.0)
            loss = m * w if loss is None else loss + m * w
            metrics[f"recon_{name}"] = float(m.item())

        if loss is None:
            # 理论不可达（forward 至少随机生成三模态）；兜底保 grad_fn
            loss = sum(p.pow(2).mean() for p in self.parameters()) * 1e-8

        metrics["recon_total"] = float(loss.item())
        # 共享潜在形状证据（供探针/日志核对同空间）
        for name, z in zs.items():
            metrics[f"z_{name}_dim"] = float(z.shape[-1])

        return TrainStepResult(loss=loss, metrics=metrics)
