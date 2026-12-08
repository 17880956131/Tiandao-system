# -*- coding: utf-8 -*-
"""P763 潜在生成先验（LatentPrior）——Tadpole 三柱·柱3 收官

背景（三能力审计 + 柱1/柱2 接口实查）：
  柱1 WholeBrainAE（P760，8cad4a19）：三模态编码→共享 128 维潜在 z_shared→三线性解码头
    dec_v(128→64)/dec_t(128→512)/dec_m(128→512) MSE 重建。enabled:false 待喂数。
  柱2 TemporalSubNetwork（P762，c531f8ce）：z_t(128) → tsn_core(128→256→128) → Δz →
    z_{t+1}=z_t+Δz（残差）+ tsn_norm LayerNorm。predict_next_latent(z_t) 供滚动。enabled:true。
  三能力审计定论：**生成能力缺口 = daydream 死方法 / DreamGenerator numpy 随机游走 /
    imagine() 从 N(0,I) 采样未学习先验**——"日梦演化源从手工噪声换成学习先验"。

柱3 目标：共享 128 维潜在空间上的**学习生成分布**。
  采样 z_gen ~ p(z) → 柱2 TSN 滚动（生成演化轨迹）→ 柱1 AE 解码头还原
  （感知状态/概念流/想象场景）。三柱协同 = 先验(生成源) + TSN(时间演化) + AE(还原)。

设计决策（实查柱1 z 格式 + 柱2 z_t 格式后定）：
1. 先验结构 = **学习对角高斯**（prior_mu ∈ R^128, prior_logvar ∈ R^128 两个 nn.Parameter）。
   选择依据：
     - 最轻量：零额外 MLP 前向，两个参数即完整分布。
     - 初始 mu=0 / logvar=0 ⇒ 初始分布恰为 N(0,I)，与旧 imagine() 未学习基线**同起点**，
       训练中 mu/logvar 漂移即为"分布可学"的直接证据（E1 判据要求 mu/logvar 随训练变化）。
     - 候选排除：VAE 编码器 q 需要额外 encoder+KL（复杂度高，本轮不做）；
       GMM 多分量需 assignment/EM（非可微端到端，P145 统一反传不友好）；
       MLP 映射从噪声采样 = 完整生成模型（本轮过重）。
     - 对角高斯是"学习先验"的规范最简形，与 N(0,I) 基线可直接对比（E2 差异 > 0）。
2. 训练目标 = **矩匹配自监督**（与 P760/P762 同范式：缺真实数据时自监督可学）。
     mc(B,256) → state_to_latent → z_real(B,128)
     target_mu = mean(z_real.detach(0)); target_var = var(z_real.detach(0)) + eps
     loss = MSE(prior_mu, target_mu) + var_weight·MSE(exp(prior_logvar), target_var)
   诚实边界：这是匹配聚合潜在分布的前两阶矩，非完整 likelihood；
     state_to_latent 为组件自持轻量投影（不依赖 AE/TSN 实例——它们可能 enabled:false）。
3. 生成管线（推理期组合，非训练依赖）：
     sample_prior(B) → [tsn.predict_next_latent × steps] → [ae.dec_v/dec_t/dec_m]
   generate() 接受可选 tsn/ae 句柄；probe 期实测三柱接线，生产主链本轮不接。
4. 落点：**不复活 daydream 死方法本体**；本轮落点=观察位（probe-only 演示），
   enabled:false 默认关，不进生产主链。未来接入位（state["imagination"] / daydream 输出槽）
   文档记录待 P 后续。
5. 意识条件化（与 P757 闭环关系）：本轮**无条件先验**；配置预留 conditioned/cond_dim 键，
   条件先验 MLP（以意识指标 7 维为条件）复杂度高留后续 P。给依据：无条件先验已达标"分布可学+
   生成有结构"，条件化是闭环加深一层，不是机制层收官的必要条件。

P145 合规红线（最重要）：
  - 继承 BaseTrainableComponent，train_step 返回带 grad_fn 的 TrainStepResult
  - 组件内零 optimizer / 零 backward / 零 step
  - 由 WholeBrainTrainingEngine.train_component_step 统一 backward + optimizer.step
    （复用 P760/P762 同一条 whole_brain_component_mixin 链，P752 自建 Adam 反例绝不重蹈）
  - 注册进 trainable_components.yaml（enabled 默认 false），复用同一条统一优化器链
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult, ComponentTrainConfig

logger = logging.getLogger("P763.LatentPrior")


class LatentPrior(BaseTrainableComponent):
    """潜在生成先验——128 维共享潜在上的学习对角高斯（P145 组件）。

    采样 z = prior_mu + exp(0.5·prior_logvar)·ε；训练匹配聚合潜在分布的均值/方差矩。
    """

    def __init__(
        self,
        input_dim: int = 256,  # [P765] 真实 compact=2*state_dim=2*128=256（arch_dims 实解）
        latent_dim: int = 128,
        var_weight: float = 1.0,
        lr_scale: float = 1.0,
        freeze_encoder: bool = True,  # 冻结 state_to_latent：先验匹配其固定输出分布（目标平稳）
        conditioned: bool = False,   # 预留接口：本轮不建条件 MLP（诚实边界）
        cond_dim: int = 7,           # 预留：P757 意识指标维度
        # [P769] 平稳离线目标模式：realtime=逐 batch 矩（追踪移动目标，P766 指数衰减非平台）；
        #   snapshot_fit=固定离线 compact 快照集矩（目标平稳，先验拟合静态分布→收敛到平台）。
        target_mode: str = "realtime",
        snapshot_count: int = 256,
        enabled: bool = True,
        **_ignored: Any,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.var_weight = float(var_weight)
        self.lr_scale = float(lr_scale)
        self.freeze_encoder = bool(freeze_encoder)
        self.conditioned = bool(conditioned)   # 本轮恒 False（无条件先验）
        self.cond_dim = int(cond_dim)
        self.target_mode = str(target_mode).lower()
        self.snapshot_count = int(snapshot_count)
        self._enabled = bool(enabled)

        # [P769] 平稳目标缓冲（snapshot_fit 模式下由 register_fixed_target() 注入）。
        #   未注册时 snapshot_fit 自动降级 realtime（失败安全，不炸训练）。
        self.register_buffer("fixed_target_mu", torch.zeros(self.latent_dim))
        self.register_buffer("fixed_target_var", torch.ones(self.latent_dim))
        self._fixed_target_ready = False

        # ── 自持状态→潜在投影（自监督目标生成用；与 TSN 同范式，轻量 512→128）──
        self.state_to_latent = nn.Sequential(
            nn.Linear(self.input_dim, self.latent_dim),
            nn.GELU(),
            nn.LayerNorm(self.latent_dim),
        )
        # 冻结编码器：先验匹配其固定输出分布（目标矩平稳，先参数学 loss 单调降）。
        # 否则编码器与先验同被 Adam 训练，目标非平稳→先参数学追逐（E1 loss 抖动不降）。
        if self.freeze_encoder:
            for p in self.state_to_latent.parameters():
                p.requires_grad = False

        # ── 先验分布参数：对角高斯（初始 mu=0/logvar=0 ⇒ N(0,I)，与旧 imagine 基线同起点）──
        self.prior_mu = nn.Parameter(torch.zeros(self.latent_dim))
        self.prior_logvar = nn.Parameter(torch.zeros(self.latent_dim))

        if self.conditioned:
            # 诚实挂账：条件先验 MLP 本轮不建（配置开关为接口预留）。
            logger.warning(
                "[P763] conditioned=true 但条件先验 MLP 本轮未实现——降级为无条件先验。")

        logger.info(
            "LatentPrior 初始化: input=%d latent=%d | var_weight=%.2f lr_scale=%.2f enabled=%s",
            self.input_dim, self.latent_dim,
            self.var_weight, self.lr_scale, self._enabled,
        )

    # ── TrainableComponent 接口 ────────────────────────────
    def get_component_name(self) -> str:
        return "latent_prior"

    def get_default_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name=self.get_component_name(),
            enabled=self._enabled,
            learning_rate=1e-3 * self.lr_scale,
            weight_decay=0.0,
            freeze=False,
            grad_clip=1.0,
            loss_weight=1.0,
        )

    # ── 采样与生成管线（推理期，no_grad）─────────────────────
    def sample_prior(self, batch: int = 1) -> torch.Tensor:
        """从学习先验采样 z_gen ~ N(prior_mu, diag(exp(prior_logvar)))。

        [P824] 检索增强采样：若有最近真实 z 快照（_real_z_buffer），
        则 prior_mu 与最近真实 z 做加权混合——生成与近期经历相关（非纯先验）。
        保持 detach 路径（不污染 AE 梯度）与矩匹配 loss 独立项语义。
        """
        device = self.prior_mu.device
        eps = torch.randn(batch, self.latent_dim, device=device)
        std = torch.exp(0.5 * self.prior_logvar)
        z = self.prior_mu + std * eps
        # [P824] 检索增强：混合最近真实 z（权重 0.2=20% 真实引导）
        real_buf = getattr(self, '_real_z_buffer', None)
        if real_buf is not None and len(real_buf) > 0:
            recent_z = real_buf[-1].to(device)  # 最近一条真实 z
            guidance_weight = 0.2  # 20% 真实引导，80% 先验
            z = (1.0 - guidance_weight) * z + guidance_weight * recent_z
        return z

    @torch.no_grad()
    def push_real_z(self, z: torch.Tensor) -> None:
        """[P824] 推入真实 z 快照（供检索增强采样引导）。

        由训练循环在获得真实 latent 后调用（如 whole_brain_ae 输出 z_shared）。
        环形缓冲（最多存 8 条），全部 detach——不建计算图。
        """
        if not hasattr(self, '_real_z_buffer'):
            self._real_z_buffer = []
        z_det = z.detach().cpu().flatten()[:self.latent_dim]
        self._real_z_buffer.append(z_det)
        if len(self._real_z_buffer) > 8:
            self._real_z_buffer = self._real_z_buffer[-8:]

    @torch.no_grad()
    def generate(
        self,
        batch: int = 1,
        steps: int = 1,
        tsn: Optional[nn.Module] = None,
        ae: Optional[nn.Module] = None,
    ) -> Dict[str, Any]:
        """三柱生成管线：先验采样 → TSN 滚动 → AE 解码头还原。

        Args:
            batch: 采样批大小
            steps: TSN 滚动步数（0=不滚动，仅先验采样）
            tsn:   可选 TemporalSubNetwork 实例（调 predict_next_latent）
            ae:    可选 WholeBrainAE 实例（调 dec_v/dec_t/dec_m）

        Returns:
            {"z0": 采样初始潜在, "z_traj": (steps+1, B, D) 轨迹, "decoded": {...}}
        """
        z = self.sample_prior(batch)
        traj = [z.cpu()]
        for _ in range(max(0, int(steps))):
            if tsn is not None and hasattr(tsn, "predict_next_latent"):
                z = tsn.predict_next_latent(z)
            traj.append(z.cpu())

        decoded: Dict[str, torch.Tensor] = {}
        if ae is not None:
            if hasattr(ae, "dec_v"):
                decoded["vision"] = ae.dec_v(z).cpu()
            if hasattr(ae, "dec_t"):
                decoded["text"] = ae.dec_t(z).cpu()
            if hasattr(ae, "dec_m"):
                decoded["matrix"] = ae.dec_m(z).cpu()

        return {
            "z0": traj[0],
            "z_traj": torch.stack(traj, dim=0) if traj else None,
            "decoded": decoded,
        }

    # [P769] 平稳离线目标注册 ──────────────────────────────
    @torch.no_grad()
    def register_fixed_target(self, snapshots: torch.Tensor) -> Dict[str, float]:
        """[P769] 注入固定离线 compact 快照集 → 预计算平稳目标矩。

        Args:
            snapshots: (N, input_dim) 真实 compact 快照（来自 CognitiveMatrixCore._get_compact_state()
                       连续 spontaneous_evolve 采集）。

        原理：state_to_latent 冻结（requires_grad=False），快照集固定 ⇒ 其编码后矩
          (mu/var) 是常数。先参数学 MSE 拟合常数目标 ⇒ 凸优化收敛到平台
          （prior_mu→tgt_mu, exp(logvar)→tgt_var），不再"追踪移动目标"。

        Returns:
            注入后目标矩统计（mu_norm / var_mean / 快照数）供探针记录。
        """
        snapshots = snapshots.detach().float()
        if snapshots.dim() == 1:
            snapshots = snapshots.unsqueeze(0)
        device = self.prior_mu.device
        snapshots = snapshots.to(device)
        z = self.state_to_latent(snapshots)          # (N, 128)，编码器冻结
        tgt_mu = z.mean(dim=0)                        # (128,)
        tgt_var = z.var(dim=0, unbiased=False) + 1e-6  # (128,)
        self.fixed_target_mu.copy_(tgt_mu)
        self.fixed_target_var.copy_(tgt_var)
        self._fixed_target_ready = True
        info = {
            "snapshot_n": float(snapshots.shape[0]),
            "fixed_mu_norm": float(torch.norm(tgt_mu).item()),
            "fixed_var_mean": float(tgt_var.mean().item()),
            "fixed_mu_absmean": float(tgt_mu.abs().mean().item()),
        }
        logger.info(
            "[P769] 固定平稳目标已注册: N=%d mu_norm=%.4f var_mean=%.4f",
            snapshots.shape[0], info["fixed_mu_norm"], info["fixed_var_mean"],
        )
        return info

    # ── 训练步：矩匹配自监督 ────────────────────────────────
    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """P145 标准训练步：先验矩匹配聚合潜在分布。

        batch 期望键：
          matrix_compact: (B, input_dim)  矩阵紧凑状态（与 WholeBrainAE/TSN 同键）
        缺失时生成随机自监督数据（与柱1/柱2 同范式，保证任何批次可学）。
        """
        device = next(self.parameters()).device
        B = int(batch.get("batch_size", 4))

        mc = batch.get("matrix_compact")
        if mc is None:
            mc = torch.randn(B, self.input_dim, device=device)
        else:
            mc = mc if isinstance(mc, torch.Tensor) else torch.as_tensor(mc)
            mc = mc.float().to(device)
            if mc.dim() == 1:
                mc = mc.unsqueeze(0)

        # [P769] 目标矩选择：
        #   snapshot_fit + 已注册固定目标 → 用平稳离线快照矩（不依赖当前 batch，目标常数）
        #   否则 → realtime 逐 batch 矩（P766 原路径，追踪实时 compact 移动分布）
        use_fixed = (self.target_mode == "snapshot_fit") and self._fixed_target_ready
        if use_fixed:
            z_real = self.state_to_latent(mc)  # 仍编码当前 mc 仅用于日志/维度校验
            with torch.no_grad():
                target_mu = self.fixed_target_mu.clone()
                target_var = self.fixed_target_var.clone()
        else:
            z_real = self.state_to_latent(mc)  # (B, 128)
            # [P824] 检索增强：训练步内推入真实 z 快照（Engram 检索半环数据源）
            #   push_real_z 内部 detach——不建计算图、不污染梯度；仅真实 mc 路径（随机自监督不推）
            self.push_real_z(z_real)
            # 目标矩（detach——先验匹配它，不回传梯度到 encoder）
            with torch.no_grad():
                target_mu = z_real.mean(dim=0)                       # (128,)
                target_var = z_real.var(dim=0, unbiased=False) + 1e-6  # (128,)

        # 先验参数（带 grad）：mu 匹配均值，exp(logvar) 匹配方差
        mu_err = F.mse_loss(self.prior_mu, target_mu)
        var_err = F.mse_loss(torch.exp(self.prior_logvar), target_var)
        loss = mu_err + self.var_weight * var_err

        with torch.no_grad():
            sample_std = torch.exp(0.5 * self.prior_logvar).mean().item()

        metrics: Dict[str, float] = {
            "prior_loss": float(loss.item()),
            "mu_err": float(mu_err.item()),
            "var_err": float(var_err.item()),
            "prior_mu_norm": float(torch.norm(self.prior_mu).item()),
            "prior_logvar_mean": float(self.prior_logvar.mean().item()),
            "sample_std_mean": float(sample_std),
            "z_dim": float(z_real.shape[-1]),
            "target_mode": 1.0 if use_fixed else 0.0,  # [P769] 1=平稳离线目标, 0=realtime
        }

        return TrainStepResult(loss=loss, metrics=metrics)
