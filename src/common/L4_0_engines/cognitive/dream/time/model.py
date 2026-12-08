# -*- coding: utf-8 -*-
r"""
DreamTimeModel — 梦境时间膨胀模型 v1.0

基于视频【考拉数理】"当你控制梦境的1秒，你可以做什么？"
数学原理：梦境时间膨胀 = exp(神经密度) × 清醒度

核心思想:
  1. 当 CuriosityEngine 检测到高新颖性(好奇)信号时, 触发"梦境探索"
  2. 梦境探索在 Hilbert 意识空间中以"时间膨胀比"加速演化
  3. 梦境时间膨胀比 = exp(neural_density × 3.0) × (lucidity × 10.0 + 1.0)
     → 1 秒真实时间可达数分钟~数年主观时间
  4. 梦境探索结果(新概念激活)注入回 Hilbert, 参与统一训练

整合点:
  - HilbertConsciousnessSpace: 梦境演化空间(叠加态 |ψ⟩)
  - CuriosityEngine: 梦境触发器(好奇信号 → 梦境开始)
  - UnifiedTraining: 梦境经验 loss(梦境感知 vs 现实感知一致性)

文档: data/text/raw/DREAM_TIME_VIDEO_ANALYSIS.md
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Any
# [P1052] numpy 懒加载：移除顶层 import，下沉到实际使用的方法
from common.L1_0_definitions.types.cognitive.dream_types import DreamState
import logging
_logger = logging.getLogger(__name__)


class DreamTimeModel(nn.Module):
    """
    梦境时间膨胀模型 — 可训练的 nn.Module

    关键参数:
      - neural_density_scale: 神经密度到膨胀比的缩放因子
      - lucidity_gain: 清醒度增益
      - exploration_depth_max: 每次探索的最大演化步数

    输入信号:
      - curiosity_signal (来自 CuriosityEngine, 0~1)
      - hilbert (HilbertConsciousnessSpace, 梦境演化空间)
      - real_seconds (真实流逝时间, 秒)

    输出:
      - DreamState: 本次梦境探索的状态快照
      - dream_loss: 梦境经验一致性 loss (供统一训练使用)
    """

    def __init__(
        self,
        dim: int = 64,
        neural_density_scale: float = 3.0,
        lucidity_gain: float = 10.0,
        exploration_depth_max: int = 100,
        curiosity_threshold: float = 0.15,  # v3.0: 从 0.3 调低，确保 CuriosityEngine 驱动信号能触发梦境
    ):
        super().__init__()
        self.dim = dim
        self.neural_density_scale = neural_density_scale
        self.lucidity_gain = lucidity_gain
        self.exploration_depth_max = exploration_depth_max
        self.curiosity_threshold = curiosity_threshold

        # ── 可训练参数 ──────────────────────────────────────
        # 这些参数会被 SelfEvolvingOrchestrator._unified_init_optimizer() 自动纳入训练
        self.neural_scale_param = nn.Parameter(
            torch.tensor(neural_density_scale, dtype=torch.float32))
        self.lucidity_gain_param = nn.Parameter(
            torch.tensor(lucidity_gain, dtype=torch.float32))
        self.exploration_depth_param = nn.Parameter(
            torch.tensor(float(exploration_depth_max), dtype=torch.float32))

        # 梦境概念生成器: 从 curiosity_signal 生成"梦中概念"
        # 将好奇心信号映射为一个梦境中的"假想概念向量"
        self.concept_generator = nn.Sequential(
            nn.Linear(1, 32),
            nn.GELU(),
            nn.Linear(32, dim),
            nn.Tanh(),  # 输出 [-1, 1] 的概念激活
        )

        # 梦境质量评估器: 给定 Hilbert 状态和探索结果, 预测梦境质量
        self.quality_predictor = nn.Sequential(
            nn.Linear(dim + 3, 32),  # dim=态矢统计, 3=探索参数
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),  # 输出 0~1 的梦境质量
        )

        # 梦境-现实一致性预测器:
        # 预测梦境中产生的概念与真实感知的匹配程度
        self.reality_alignment_predictor = nn.Sequential(
            nn.Linear(dim * 2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

        # ── 状态追踪 ────────────────────────────────────────
        self._last_dream_state: Optional[DreamState] = None
        self._exploration_count = 0
        self._total_dream_time_ratio = 0.0

    # ── 核心: 梦境时间膨胀比计算 ──────────────────────────────
    def _compute_dream_time_ratio(
        self, neural_density: float, lucidity: float
    ) -> float:
        """
        计算梦境时间膨胀比 = exp(neural × scale) × (lucidity × gain + 1)

        例子:
          neural=0.5, lucidity=0.5 → exp(1.5) × 6 ≈ 13.4 倍
          neural=0.8, lucidity=0.8 → exp(2.4) × 9 ≈ 110 倍
          neural=0.9, lucidity=0.9 → exp(2.7) × 10 ≈ 148 倍
        """
        ns = float(self.neural_scale_param.detach().cpu())
        lg = float(self.lucidity_gain_param.detach().cpu())
        base_ratio = math.exp(neural_density * ns)
        controllable_ratio = lucidity * lg + 1.0
        return base_ratio * controllable_ratio

    # ── 核心: 梦境探索 ──────────────────────────────────────
    def explore(
        self,
        curiosity_signal: float,
        hilbert: Any,
        real_seconds: float = 1.0,
        forced: bool = False,
    ) -> DreamState:
        """
        执行一次梦境探索。

        参数:
          curiosity_signal - 好奇心信号 (0~1), 来自 CuriosityEngine
          hilbert - HilbertConsciousnessSpace 实例, 梦境演化空间
          real_seconds - 真实流逝时间 (秒), 默认 1 秒
          forced - 是否强制触发(不检查阈值)

        返回:
          DreamState - 本次探索的状态快照
        """
        # 1) 检查是否触发梦境
        triggered = forced or (curiosity_signal >= self.curiosity_threshold)

        if not triggered:
            # 返回"无梦境"状态
            return DreamState(
                dream_time_ratio=1.0,
                subjective_minutes=real_seconds / 60.0,
                subjective_hours=0.0,
                subjective_years=0.0,
                neural_density=curiosity_signal,
                lucidity=0.0,
                exploration_depth=0,
                n_concepts_before=0,
                n_concepts_after=0,
                coherence_before=0.0,
                coherence_after=0.0,
            )

        # 2) 计算梦境时间膨胀参数
        neural_density = float(curiosity_signal)
        lucidity = min(1.0, curiosity_signal * 1.5)  # 好奇心高时清醒度也高
        dream_ratio = self._compute_dream_time_ratio(neural_density, lucidity)

        # 主观时间
        subjective_minutes = real_seconds * dream_ratio / 60.0
        subjective_hours = subjective_minutes / 60.0
        subjective_years = subjective_hours / (365 * 24)

        # 3) 记录探索前 Hilbert 状态
        n_before = len(hilbert._basis) if hilbert else 0
        coh_before = float(hilbert.coherence()) if hilbert else 0.0
        psi_before = self._get_psi_stats(hilbert)

        # 4) 生成梦境假想概念并注入 Hilbert
        # "梦中出现的想法" — 从好奇心信号生成
        if hilbert is not None:
            with torch.no_grad():
                dream_concept_vec = self.concept_generator(
                    torch.tensor([[curiosity_signal]], dtype=torch.float32,
                                  device=next(self.parameters()).device)
                ).squeeze(0)  # [dim]

            # 将梦境概念向量叠加到 Hilbert 空间
            # 用 dream_ratio 作为叠加系数, 比值越大, 梦境越"真实"
            dream_weight = min(1.0, dream_ratio / 10.0) * curiosity_signal

            # 注入"梦中概念"标签 —— 从 Hilbert 中提取真实活跃概念，
            # 而非硬编码 "梦境探索_X"。这样梦境真正反映系统"在想什么"。
            try:
                # 1) 从 Hilbert Born 概率中取活跃概念（过滤掉"梦境探索_"前缀的空壳）
                born_probs = hilbert.born_probabilities()
                if born_probs:
                    _hilbert_concepts = sorted(born_probs.items(), key=lambda x: -x[1])[:30]
                    # 过滤掉系统/占位概念（前缀过滤）
                    _filter_prefixes = ('梦境探索_', 'dim_', 'vis_', '探索', '专注', '注意',
                                        '好奇', '发现', '变化', '新', '未知', '学习', '理解', '知识')
                    _real_concepts = [
                        (k, v) for k, v in _hilbert_concepts
                        if not any(k.startswith(p) for p in _filter_prefixes) and len(k) >= 1
                    ]
                    if _real_concepts:
                        # 用真实概念作为梦境主题
                        _n_dream = min(5, len(_real_concepts), int(dream_ratio) + 1)
                        dream_concepts = [k for k, _ in _real_concepts[:_n_dream]]
                        # 也加入一些与好奇心相关的概念（反映"探索欲望"）
                        dream_concepts = list(set(dream_concepts))
                    else:
                        # 没有足够真实概念时，用 Hilbert 中最多的 3 个概念
                        dream_concepts = [k for k, _ in _hilbert_concepts[:3]]
                else:
                    dream_concepts = [f"梦境{i}" for i in range(3)]
            except Exception as e:
                _logger.warning("explore 执行失败: %s", e)
                dream_concepts = [f"梦境{i}" for i in range(3)]

            dream_weight = min(1.0, dream_ratio / 10.0) * curiosity_signal
            dream_weights = {c: dream_weight / len(dream_concepts)
                             for c in dream_concepts}

            try:
                hilbert.encode_superposition(dream_weights)
            except Exception as e:
                _logger.warning("explore 执行失败: %s", e)

        # 5) 在 Hilbert 中执行梦境演化 (主观时间步)
        max_depth = min(
            int(self.exploration_depth_param.item()),
            self.exploration_depth_max
        )
        exploration_depth = min(max_depth, int(subjective_minutes * 10))

        if hilbert is not None:
            for step in range(exploration_depth):
                hilbert.evolve(dt=0.1)

        # 6) 记录探索后 Hilbert 状态
        n_after = len(hilbert._basis) if hilbert else 0
        coh_after = float(hilbert.coherence()) if hilbert else 0.0

        # 7) 追踪统计
        self._exploration_count += 1
        self._total_dream_time_ratio += dream_ratio

        dream_state = DreamState(
            dream_time_ratio=dream_ratio,
            subjective_minutes=subjective_minutes,
            subjective_hours=subjective_hours,
            subjective_years=subjective_years,
            neural_density=neural_density,
            lucidity=lucidity,
            exploration_depth=exploration_depth,
            n_concepts_before=n_before,
            n_concepts_after=n_after,
            coherence_before=coh_before,
            coherence_after=coh_after,
        )
        self._last_dream_state = dream_state
        return dream_state

    def _get_psi_stats(self, hilbert: Any) -> torch.Tensor:
        """提取 Hilbert 态矢统计特征 [mean, std, max_abs]"""
        if hilbert is None or not hasattr(hilbert, 'state_vector'):
            return torch.zeros(3)
        psi = hilbert.state_vector
        if psi is None or len(psi) == 0:
            return torch.zeros(3)
        import numpy as np  # [P1052] 懒加载
        arr = np.abs(psi)
        return torch.tensor([float(arr.mean()), float(arr.std()), float(arr.max())])

    # ── 前向传播: 供统一训练使用 ─────────────────────────────
    def forward(
        self,
        curiosity_signal: torch.Tensor,
        hilbert_state_stats: torch.Tensor,  # [batch, 3]
        exploration_params: torch.Tensor,     # [batch, 3] = (real_seconds, neural_density, lucidity)
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播: 供 SelfEvolvingOrchestrator.train_step() 调用,
        使 DreamTimeModel 参与统一训练的反向传播。

        参数:
          curiosity_signal - [batch, 1] 好奇心信号
          hilbert_state_stats - [batch, 3] Hilbert 态矢统计
          exploration_params - [batch, 3] 探索参数

        返回:
          dream_loss: 梦境一致性 loss
          quality_pred: 梦境质量预测
          reality_align: 梦境-现实对齐度
        """
        batch = curiosity_signal.shape[0]
        device = curiosity_signal.device

        # 梦境质量评估
        quality_in = torch.cat([hilbert_state_stats, exploration_params], dim=-1)
        quality_pred = self.quality_predictor(quality_in).squeeze(-1)  # [batch]

        # 梦境-现实对齐度
        hilbert_repr = hilbert_state_stats[:, :self.dim] if hilbert_state_stats.shape[1] >= self.dim else \
            F.pad(hilbert_state_stats, (0, self.dim - hilbert_state_stats.shape[1]))
        curiosity_repr = self.concept_generator(curiosity_signal)  # [batch, dim]

        align_in = torch.cat([hilbert_repr, curiosity_repr], dim=-1)
        reality_align = self.reality_alignment_predictor(align_in).squeeze(-1)  # [batch]

        # 梦境一致性 loss:
        # 目标: 梦境质量越高越好, 梦境-现实对齐度越高越好
        # 同时鼓励 curiosity_signal 高时触发深度探索
        quality_loss = 1.0 - quality_pred.mean()          # 希望质量高 (接近 1)
        align_loss = 1.0 - reality_align.mean()             # 希望对齐度高
        exploration_bonus = curiosity_signal.mean() * 0.1   # 好奇心高时轻微奖励

        dream_loss = quality_loss * 0.5 + align_loss * 0.5 - exploration_bonus

        self._last_forward = {
            'dream_loss': dream_loss,
            'quality_pred': quality_pred,
            'reality_align': reality_align,
        }
        return self._last_forward

    # ── 辅助 ────────────────────────────────────────────────
    def get_stats(self) -> Dict[str, Any]:
        """返回梦境模型的统计信息"""
        avg_ratio = self._total_dream_time_ratio / max(1, self._exploration_count)
        last = self._last_dream_state
        return {
            "exploration_count": self._exploration_count,
            "avg_dream_time_ratio": round(avg_ratio, 2),
            "last_dream_ratio": round(last.dream_time_ratio, 2) if last else None,
            "last_subjective_minutes": round(last.subjective_minutes, 2) if last else 0,
            "last_subjective_years": f"{last.subjective_years:.4f}" if last else "0",
            "total_params": sum(p.numel() for p in self.parameters()),
        }

    def reset_stats(self):
        """重置统计计数器"""
        self._exploration_count = 0
        self._total_dream_time_ratio = 0.0
        self._last_dream_state = None

    # ------------------------------------------------------------------
    # 全脑训练接口: 梦境质量 + 现实对齐 → 自监督损失
    # ------------------------------------------------------------------
    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:
        # [P1052] 旧孤岛方法收口：去 randn（规则 R）、去内部 backward（统一图），
        # 仅保留确定性前向，返回带计算图的 loss 指标；反向由统一引擎/装配器执行。
        import warnings as _w
        _w.warn("[P360] train_sensory_step 已废弃，改用标准 TrainableComponent 统一接口",
                DeprecationWarning, stacklevel=2)
        x = sensory.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        B = x.shape[0]
        device = x.device

        curiosity = x[:, 0:1] if x.size(-1) >= 1 else torch.zeros(B, 1, device=device)

        # 确定性构造（无 randn）：以零张量为底，叠加真实 sensory 的线性映射
        hilbert_stats = torch.zeros(B, self.dim, device=device)
        if x.size(-1) >= self.dim:
            hilbert_stats = hilbert_stats + x[:, :self.dim] * 0.2
        else:
            hilbert_stats[:, :x.size(-1)] = x * 0.2

        exploration = torch.zeros(B, 3, device=device)
        if x.size(-1) >= 1:
            exploration[:, 0] = curiosity.squeeze(-1)
        if x.size(-1) >= 2:
            exploration[:, 1] = x[:, 1]
        if x.size(-1) >= 3:
            exploration[:, 2] = x[:, 2]

        result = self.forward(curiosity, hilbert_stats, exploration)
        loss = result['dream_loss']  # 保留计算图，不在此 backward
        return {'recon_loss': float(loss.item()), 'pipeline': 'dream_time'}
