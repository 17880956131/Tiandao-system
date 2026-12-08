# -*- coding: utf-8 -*-
"""统一表征投影组件（P911 §2 C1-C5 裁决落地）

作者：天道系统治理线（P911 实施线）
生成日期：2026-10-29
生成模型：模型版本不可见（规则 U 诚实约束，禁止编造模型名）

设计裁决（P911 §2）：
  C1 canonical 维度 = 256（[B,256]）——与 ULS 256D / matrix compact 256D 天然对齐
  C2 契约键 = unified_latent [B,256]（P910 §9 键名表扩展，stage4 fusion 产出）
  C3 投影载体 = 本组件（配置驱动 P363，不改造 UniversalSubspace G6 孤岛）
  C4 类型冲突 = semantic_features(Dict) 暂不张量化，本组件只读张量键
  C5 矩阵承载 = unified_latent 经小型写/读投影矩阵耦合，读回重建闭环

P145 合规：继承 BaseTrainableComponent，train_step 返回 TrainStepResult，
  无独立优化器/backward——loss 由全脑统一引擎反传。
P0-2 合规：train_step 签名不变，loss 带 grad_fn，batch 键用 canonical 名。
P363 合规：输入键/维度/权重全配置声明，代码零硬编码（除读配置键名）。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult

logger = logging.getLogger("P911.UnifiedLatentProjector")


def _pick_tensor(batch: dict, keys) -> Optional[torch.Tensor]:
    """按候选键顺序取第一个存在且为 Tensor 的真实特征，取不到返回 None。"""
    for k in keys:
        v = batch.get(k)
        if isinstance(v, torch.Tensor) and v.numel() > 0:
            return v
    return None


def _pool_to_2d(x: torch.Tensor) -> torch.Tensor:
    """[B,T,D] 序列 → 均值池化为 [B,D]；[B,D] 直返；[B,C,H,W] 展平。"""
    if x.dim() == 4:
        return x.reshape(x.shape[0], -1).float()
    if x.dim() > 2:
        return x.mean(dim=tuple(range(1, x.dim() - 1))).float()
    return x.float()


class UnifiedLatentProjector(BaseTrainableComponent):
    """多模态统一表征投影器：各模态特征 → unified_latent[B,256] → 写回 batch。

    复合 loss（权重配置化）：
      L = w_contra * L_contrastive + w_recon * L_recon + w_matrix * L_matrix_roundtrip
    """

    def __init__(
        self,
        # ── 维度（P363 配置化）──
        latent_dim: int = 256,           # C1 canonical 维度
        hidden_dim: int = 256,           # 投影 MLP 瓶颈维
        visual_dim: int = 128,           # visual_features [B,128]
        audio_dim: int = 128,            # audio_features [B,128]
        spk_dim: int = 32,               # spk_seq [B,T,32] → pool over T → [B,32]
        matrix_dim: int = 256,           # matrix_compact [B,256]（whole_brain_ae 同源）
        # ── 输入键（P363 配置化，bus canonical 键）──
        visual_keys: Optional[List[str]] = None,
        audio_keys: Optional[List[str]] = None,
        spk_keys: Optional[List[str]] = None,
        # ── loss 权重（P363 配置化，参考 P911 §7 实验定标）──
        w_contrastive: float = 0.5,
        w_recon: float = 0.5,
        w_matrix: float = 0.3,
        # ── 分量归一化分母（P912 梯度淹没修复，P363 配置化）──
        # effective 权重 = w / ref；默认 1.0 即不改变 P911 原行为（向后兼容）。
        # P911 §10.4 实测：重建 MSE(~30) 压过对齐 InfoNCE(~1.4) 约 20 倍，
        # 三分量直接求和时对齐梯度被淹没；按首步实测量级设 ref 使三分量同量级。
        ref_contrastive: float = 1.0,
        ref_recon: float = 1.0,
        ref_matrix: float = 1.0,
        temperature: float = 0.07,
        learning_rate: float = 1e-3,   # [P911 R3] 配置化 lr（P363），默认 1e-3 向后兼容
        enabled: bool = True,
        # [P0 规范收口] 声明式通用适配层（扩展本组件，不新建类/模块）。
        # 每条: {name, keys:[bus 候选键], input_dim, output_dim(默认 latent_dim 256)}。
        # 结构 = Linear(input_dim, hidden=256) → GELU → Linear(256, output_dim) → LayerNorm，
        # 即"任意入维 → 256 规范瓶颈 → 所需出维"，把零散手写 Linear/专用 Adapter 收口为配置项。
        adapters: Optional[List[Dict[str, Any]]] = None,
        **_ignored: Any,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.visual_dim = int(visual_dim)
        self.audio_dim = int(audio_dim)
        self.spk_dim = int(spk_dim)
        self.matrix_dim = int(matrix_dim)

        self.visual_keys = list(visual_keys or ["visual_features", "visual_embedding"])
        self.audio_keys = list(audio_keys or ["audio_features", "audio_embedding"])
        self.spk_keys = list(spk_keys or ["spk_seq", "spike_output"])

        self.w_contra = float(w_contrastive)
        self.w_recon = float(w_recon)
        self.w_matrix = float(w_matrix)
        # P912 分量归一化分母（effective = w/ref），默认 1.0 向后兼容
        self.ref_contra = max(float(ref_contrastive), 1e-8)
        self.ref_recon = max(float(ref_recon), 1e-8)
        self.ref_matrix = max(float(ref_matrix), 1e-8)
        self.temperature = float(temperature)
        self._lr = float(learning_rate)   # [P911 R3] 配置化 lr
        self._enabled = bool(enabled)

        # ── 各模态投影头：模态特征 → [B,256] ──
        self.proj_visual = nn.Sequential(
            nn.Linear(self.visual_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
        )
        self.proj_audio = nn.Sequential(
            nn.Linear(self.audio_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
        )
        self.proj_spk = nn.Sequential(
            nn.Linear(self.spk_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
        )

        # ── 统一 latent 融合层：各投影均值 → 统一空间 ──
        self.fuse_norm = nn.LayerNorm(self.latent_dim)

        # ── 各模态解码头：unified_latent → 重建回模态输入 ──
        self.dec_visual = nn.Linear(self.latent_dim, self.visual_dim)
        self.dec_audio = nn.Linear(self.latent_dim, self.audio_dim)
        self.dec_spk = nn.Linear(self.latent_dim, self.spk_dim)

        # ── 矩阵耦合：unified_latent ↔ matrix_compact 双向线性映射 ──
        # C5：unified_latent 写入矩阵空间 → 读回重建（与 whole_brain_ae matrix 重建同源 256D）
        self.matrix_write = nn.Linear(self.latent_dim, self.matrix_dim)
        self.matrix_read = nn.Linear(self.matrix_dim, self.latent_dim)

        # ── [P0] 声明式通用适配层：任意入维 → 256 瓶颈 → 配置出维 ──
        self.extra_adapters = nn.ModuleDict()
        self._adapter_meta: Dict[str, Dict[str, Any]] = {}
        for entry in (adapters or []):
            try:
                name = str(entry["name"])
                keys = list(entry.get("keys") or [])
                in_dim = int(entry["input_dim"])
                out_dim = int(entry.get("output_dim", self.latent_dim))
                self.extra_adapters[name] = self._build_adapter(in_dim, out_dim)
                self._adapter_meta[name] = {"keys": keys, "in_dim": in_dim, "out_dim": out_dim}
            except Exception as e:
                logger.warning("[P0] 适配层条目解析失败（跳过，不阻断）: %s", str(e)[:160])

        self._steps = 0
        logger.info(
            "UnifiedLatentProjector 初始化: visual=%d audio=%d spk=%d → unified=%d | "
            "w_contra=%.2f w_recon=%.2f w_matrix=%.2f | "
            "ref_contra=%.2f ref_recon=%.2f ref_matrix=%.2f (P912 eff=w/ref)",
            self.visual_dim, self.audio_dim, self.spk_dim,
            self.latent_dim, self.w_contra, self.w_recon, self.w_matrix,
            self.ref_contra, self.ref_recon, self.ref_matrix,
        )

    # ── TrainableComponent 接口 ────────────────────────────
    def get_component_name(self) -> str:
        return "unified_latent_projector"

    def get_default_train_config(self):
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(),
            enabled=self._enabled,
            learning_rate=self._lr,   # [P911 R3] 从配置段读取
            weight_decay=1e-5,
            freeze=False,
            grad_clip=1.0,
            loss_weight=1.0,
        )

    # ── [P0] 通用适配层注册/调用 ───────────────────────────
    def _build_adapter(self, in_dim: int, out_dim: int) -> nn.Module:
        """统一适配头工厂：任意入维 → 256 规范瓶颈 → 配置出维。"""
        return nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    @staticmethod
    def _align_dim(x: torch.Tensor, dim: int) -> torch.Tensor:
        if x.shape[-1] > dim:
            return x[..., :dim]
        if x.shape[-1] < dim:
            return F.pad(x, (0, dim - x.shape[-1]))
        return x

    def list_adapters(self) -> List[str]:
        return list(self._adapter_meta.keys())

    def adapt(self, name: str, batch: Dict[str, Any]) -> Optional[torch.Tensor]:
        """按声明式条目对 batch 真实张量做适配；无真实张量返回 None（不造假）。"""
        meta = self._adapter_meta.get(name)
        if meta is None:
            return None
        raw = _pick_tensor(batch, meta["keys"])
        if raw is None:
            return None
        device = next(self.parameters()).device
        x = _pool_to_2d(raw).to(device)
        x = self._align_dim(x, meta["in_dim"])
        return self.extra_adapters[name](x)

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """P145 标准训练步：返回带 grad_fn 的 loss，由引擎统一 backward。

        batch 期望 canonical 键（任一缺失则该模态不参与 loss，不 randn 造假）：
          visual_features [B,128]  audio_features [B,128]  spk_seq [B,T,32]
          matrix_compact [B,256]（可选，矩阵耦合 loss）
        """
        device = next(self.parameters()).device
        metrics: Dict[str, float] = {}

        # ── 1. 采集各模态真实特征（不 randn 造假）──
        feats: Dict[str, torch.Tensor] = {}
        proj_map: Dict[str, nn.Module] = {
            "visual": self.proj_visual,
            "audio": self.proj_audio,
            "spk": self.proj_spk,
        }
        keys_map = {
            "visual": self.visual_keys,
            "audio": self.audio_keys,
            "spk": self.spk_keys,
        }
        dec_map = {
            "visual": self.dec_visual,
            "audio": self.dec_audio,
            "spk": self.dec_spk,
        }

        for name in ("visual", "audio", "spk"):
            raw = _pick_tensor(batch, keys_map[name])
            if raw is None:
                continue
            x = _pool_to_2d(raw).to(device)
            # 维度对齐（配置声明 vs 真实形状，截尾/补零确定性）
            target_dim = {"visual": self.visual_dim,
                          "audio": self.audio_dim,
                          "spk": self.spk_dim}[name]
            if x.shape[-1] > target_dim:
                x = x[..., :target_dim]
            elif x.shape[-1] < target_dim:
                x = F.pad(x, (0, target_dim - x.shape[-1]))
            feats[name] = x

        # ── 1b. [P0] 声明式适配层出维（独立于对比/重建 loss，供下游按键消费）──
        # 适配头输出维度可 ≠256，故不并入 256 融合均值；结果原样写回 batch 供下游真实读取。
        n_adapters_active = 0
        for ad_name in self._adapter_meta:
            ad_out = self.adapt(ad_name, batch)
            if ad_out is not None:
                batch[f"adapter_{ad_name}"] = ad_out
                n_adapters_active += 1
        metrics["adapters_active"] = float(n_adapters_active)
        metrics["adapters_total"] = float(len(self._adapter_meta))

        # ── 2. 不足 2 模态 → 诚实零损失降级（对比 loss 需 ≥2 模态）──
        if len(feats) < 2:
            zero = 0.0 * sum(p.pow(2).sum() for p in self.parameters())
            metrics["paired"] = False
            metrics["active_modalities"] = float(len(feats))
            metrics["skip_reason"] = "insufficient_modalities"
            return TrainStepResult(loss=zero, metrics=metrics, auxiliary_losses={})

        B = list(feats.values())[0].shape[0]
        if B < 2:
            zero = 0.0 * sum(p.pow(2).sum() for p in self.parameters())
            metrics["paired"] = False
            metrics["skip_reason"] = "batch_size_single"
            return TrainStepResult(loss=zero, metrics=metrics, auxiliary_losses={})

        # ── 3. 前向：各模态投影 → unified_latent ──
        projected: Dict[str, torch.Tensor] = {}
        for name, x in feats.items():
            projected[name] = proj_map[name](x)

        # unified_latent = 各投影均值 → LayerNorm 收敛维度 256
        u = torch.stack(list(projected.values()), dim=0).mean(dim=0)  # [B,256]
        unified_latent = self.fuse_norm(u)                              # [B,256]

        # 写回 batch（bus 契约键，下游 stage5+ 消费）
        # [P911 实测] 2026-11-12 验证：去掉 .detach() 后下游 loss（如 wave_to_unified_head
        # 对 unified_latent 做 cosine 对齐）可正常反传梯度回本组件；detach 在场时下游梯度
        # 被完全切断（requires_grad=False，所有参数组 grad=None）。回滚方式：把下一行改回
        # `batch["unified_latent"] = unified_latent.detach()`。
        batch["unified_latent"] = unified_latent

        # ── 4. 复合 loss ──
        total_loss = None
        metrics["paired"] = True
        metrics["active_modalities"] = float(len(feats))
        metrics["unified_dim"] = float(unified_latent.shape[-1])

        # 4a. 对比 loss：跨模态 InfoNCE（投影特征 L2 归一后余弦相似度）
        if len(projected) >= 2 and self.w_contra > 0:
            normed = {k: F.normalize(v, dim=-1) for k, v in projected.items()}
            contra_loss = torch.tensor(0.0, device=device, requires_grad=True)
            pairs = list(normed.keys())
            n_pairs = 0
            for i in range(len(pairs)):
                for j in range(i + 1, len(pairs)):
                    sim = normed[pairs[i]] @ normed[pairs[j]].t() / self.temperature
                    labels = torch.arange(B, device=device)
                    ce_ij = F.cross_entropy(sim, labels)
                    ce_ji = F.cross_entropy(sim.t(), labels)
                    contra_loss = contra_loss + (ce_ij + ce_ji) / 2.0
                    n_pairs += 1
            if n_pairs > 0:
                contra_loss = contra_loss / n_pairs
            # P912 梯度淹没修复：effective = w/ref（ref 默认 1.0 不改变原行为）
            _eff_c = self.w_contra / self.ref_contra
            total_loss = _eff_c * contra_loss if total_loss is None \
                else total_loss + _eff_c * contra_loss
            metrics["loss_contrastive"] = float(contra_loss.item())
            metrics["eff_w_contrastive"] = float(_eff_c)

        # 4b. 重建 loss：unified_latent 解码回各模态输入 MSE
        if self.w_recon > 0:
            recon_loss = torch.tensor(0.0, device=device, requires_grad=True)
            n_recon = 0
            for name, x in feats.items():
                xhat = dec_map[name](unified_latent)
                recon_loss = recon_loss + F.mse_loss(xhat, x.detach())
                n_recon += 1
            if n_recon > 0:
                recon_loss = recon_loss / n_recon
            # P912：recon 量级 ~30，ref_recon 按实测量级压回 ~1
            _eff_r = self.w_recon / self.ref_recon
            total_loss = _eff_r * recon_loss if total_loss is None \
                else total_loss + _eff_r * recon_loss
            metrics["loss_recon"] = float(recon_loss.item())
            metrics["eff_w_recon"] = float(_eff_r)

        # 4c. 矩阵耦合 loss：unified_latent ↔ matrix_compact 读回重建
        # C5：若 batch 有 matrix_compact（whole_brain_ae 同源 256D），对齐统一空间；
        # 若无则自洽闭环（write→read 重建 unified_latent）
        if self.w_matrix > 0:
            mc = batch.get("matrix_compact")
            if mc is not None and isinstance(mc, torch.Tensor) and mc.shape[-1] == self.matrix_dim:
                mc = mc.float().to(device)
                if mc.dim() == 1:
                    mc = mc.unsqueeze(0)
                # write: unified_latent → matrix 空间；read: matrix → unified 空间
                u_to_mat = self.matrix_write(unified_latent)
                # 耦合：unified_latent 写入矩阵空间后应贴近真实 matrix_compact
                matrix_loss = F.mse_loss(u_to_mat, mc)
            else:
                # 自洽闭环：write → read 重建 unified_latent
                u_to_mat = self.matrix_write(unified_latent)
                u_read = self.matrix_read(u_to_mat)
                matrix_loss = F.mse_loss(u_read, unified_latent.detach())
            # P912：matrix 量级 ~1.1，ref_matrix 压回 ~1
            _eff_m = self.w_matrix / self.ref_matrix
            total_loss = _eff_m * matrix_loss if total_loss is None \
                else total_loss + _eff_m * matrix_loss
            metrics["loss_matrix"] = float(matrix_loss.item())
            metrics["eff_w_matrix"] = float(_eff_m)

        # 兜底：理论不可达，保 grad_fn
        if total_loss is None:
            total_loss = sum(p.pow(2).mean() for p in self.parameters()) * 1e-8

        self._steps += 1
        metrics["loss"] = float(total_loss.item())
        metrics["train_steps"] = float(self._steps)
        metrics["unified_shape"] = float(unified_latent.shape[0])

        return TrainStepResult(
            loss=total_loss,
            metrics=metrics,
            auxiliary_losses={},
        )
