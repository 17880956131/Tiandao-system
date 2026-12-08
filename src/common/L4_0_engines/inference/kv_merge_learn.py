# -*- coding: utf-8 -*-
"""学习式 KV 合并组件 — 为"重复合并"建模压缩表示（对标 HCA）

P145 合规：实现 TrainableComponent 接口，接入 WholeBrainTrainingEngine 统一训练，
不创建独立训练器，不实现训练循环。

问题（实测，见 tmp/kv_merge_repeat_experiment.py）：
  KVCacheManager.merge_sequence_kv 的硬均值合并，重复使用会把被合并 token 的
  K/V 反复平均化 → 信息坍缩 → 注意力无法区分 → 生成复读死循环。
根因：硬合并没有"学习"——它不知道如何用一条压缩表示保住原 token 组的关键信息。

本组件训练一个可学习的 KV 压缩器：
  - merge_proj_down: d→r 下采样（把 token 组编码为低维压缩表示）
  - merge_proj_up  : r→d 重建（从压缩表示还原 KV）
  - merge_gate     : 合并时按重要性加权（而非简单平均）
训练目标（自监督，对标 self_supervised_component 风格）：
  1. 重建损失：压缩表示必须能重建被合并 token 对的 K/V（信息保持）
训练后推理时用 merge_kv_learned() 替代硬均值做"有意义的重复合并"——
  合并条目是模型学到的"该类相似 token 的最佳联合表示"，而非简单平均。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple
_logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError as e:
    _logger.debug("kv_merge_learn 执行失败: %s", e)
    _HAS_TORCH = False

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent, TrainStepResult

logger = logging.getLogger("KVMergeLearn")


class LearnableKVMergeComponent(BaseTrainableComponent):
    """学习式 KV 合并组件

    训练：学会把相邻高相似 token 的 K/V 压缩成一条可重建的表示。
    推理：merge_kv_learned() 用学到的压缩器合并（替代硬均值）。
    """

    def __init__(
        self,
        token_dim: int = 256,
        compress_dim: int = 32,
        merge_ratio: float = 0.5,
        sim_threshold: float = 0.85,
        recon_weight: float = 1.0,
        batch_size: int = 4,
        seq_len: int = 32,
    ):
        if not _HAS_TORCH:
            raise ImportError("PyTorch不可用")
        BaseTrainableComponent.__init__(self)
        self._component_name = "kv_merge_learn"
        self.token_dim = int(token_dim)
        self.compress_dim = max(1, int(compress_dim))
        self._merge_ratio_default = float(merge_ratio)
        self.min_merge_ratio = 0.05
        self.max_merge_ratio = 0.6
        self.compression_weight = 0.05  # 压缩收益权重：鼓励压缩，与重建损失权衡
        self.sim_threshold = float(sim_threshold)
        self.recon_weight = float(recon_weight)
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)

        # 可训练 KV 特征投影（让压缩学到有效特征，而非直接用原始表示）
        self.k_proj = nn.Linear(token_dim, token_dim, bias=False)
        self.v_proj = nn.Linear(token_dim, token_dim, bias=False)
        # 压缩器：d→r 下采样 / r→d 重建
        self.merge_proj_down = nn.Linear(token_dim, self.compress_dim, bias=False)
        self.merge_proj_up = nn.Linear(self.compress_dim, token_dim, bias=False)
        # 合并门控：决定两 token 合并时的相对权重（学习式，非简单平均）
        self.merge_gate = nn.Linear(token_dim * 2, 1)
        # [P559] 可训练合并强度：模型自己学"多少冗余该合并"（替代固定 merge_ratio）
        # 初始化为配置 merge_ratio（sigmoid^-1），训练时经"重建质量↔压缩收益"权衡自调整
        _init = min(self.max_merge_ratio, max(self.min_merge_ratio, float(merge_ratio)))
        self._merge_ratio_param = nn.Parameter(
            torch.logit(torch.tensor(_init, dtype=torch.float32).clamp(1e-4, 1 - 1e-4)))

    @property
    def merge_ratio(self) -> float:
        """当前学到的合并强度（sigmoid clamp），用于推理选对（长出来，非固定）。"""
        return float(torch.clamp(
            torch.sigmoid(self._merge_ratio_param),
            self.min_merge_ratio, self.max_merge_ratio).item())

    def _merge_ratio_soft(self) -> torch.Tensor:
        """可微合并强度（训练用），供软重建与压缩收益计算。"""
        return torch.clamp(
            torch.sigmoid(self._merge_ratio_param),
            self.min_merge_ratio, self.max_merge_ratio)

    # ------------------------------------------------------------------
    # 训练接口（TrainableComponent 规范）
    # ------------------------------------------------------------------
    def get_component_name(self) -> str:
        return self._component_name

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """自监督：把相邻高相似 token 的 K/V 压缩成可重建表示。

        batch 取标准键 latent_state（或 multi_source_inputs），None 时自监督
        降级用随机序列（对标 self_supervised_component），绝不因缺输入崩溃。
        """
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch不可用")
        # 优先直接压缩原始 KV（与 merge_kv_learned 推理一致）；否则 latent 投影泛化
        k, v = self._extract_kv_seq(batch)
        if k is not None:
            k = k[: self.batch_size, : self.seq_len]
            v = v[: self.batch_size, : self.seq_len]
        else:
            x = self._extract_token_seq(batch)
            if x.shape[-1] != self.token_dim:
                key = "_seq_proj"
                if getattr(self, key, None) is None or \
                        getattr(self, key).in_features != x.shape[-1]:
                    setattr(self, key, nn.Linear(x.shape[-1], self.token_dim, bias=False))
                x = getattr(self, key)(x)
            k, v = self.k_proj(x), self.v_proj(x)  # [B,S,D]
        # 找高相似相邻对（K 余弦，跨头=这里单头）；ratio 用学到的强度（detach 值）
        merged_idx, pairs = self._select_pairs(k, self.merge_ratio)
        if not pairs:
            return TrainStepResult(
                loss=(k.sum() * 0.0),
                metrics={"kv_merge_pairs": 0, "recon_loss": 0.0, "merge_ratio": self.merge_ratio},
                auxiliary_losses={},
            )
        # 可微合并强度：模型自己学"压缩多少"（软重建 + 压缩收益权衡）
        r = self._merge_ratio_soft()
        # 压缩重建：对每对 (i,i+1)，门控加权合并 → 下采样 → 软强度重建
        recon_k, recon_v, gate_mean = self._compress_rebuild(k, v, pairs, soft_ratio=r)
        # 重建目标：每个合并对的两个原 token K/V（压缩表示须同时逼近两者）
        tgt_k = torch.stack([tok for i in pairs for tok in (k[:, i], k[:, i + 1])], dim=1)
        tgt_v = torch.stack([tok for i in pairs for tok in (v[:, i], v[:, i + 1])], dim=1)
        # 重建损失：压缩表示必须能还原被合并 token 对的 K/V
        k_loss = F.mse_loss(recon_k, tgt_k)
        v_loss = F.mse_loss(recon_v, tgt_v)
        recon_loss = self.recon_weight * (k_loss + v_loss)
        # 压缩收益：鼓励压缩（省内存），与重建损失权衡——模型自学习平衡点（长出来）
        compress_encourage = -self.compression_weight * torch.log(r + 1e-6)
        loss = recon_loss + compress_encourage
        return TrainStepResult(
            loss=loss,
            metrics={
                "kv_merge_pairs": len(pairs),
                "recon_loss": float(recon_loss.item()),
                "merge_ratio": self.merge_ratio,
                "gate_mean": float(gate_mean),
            },
            auxiliary_losses={},
        )

    def _extract_kv_seq(self, batch: dict):
        """从 batch 提取原始 KV 序列 (k_seq, v_seq) [B,S,D]；无则返回 (None, None)。

        多头 KV [B,H,S,D]（或 [B,S,H,D]）→ 每头当独立序列 → [B*H,S,D]，
        与推理 merge_kv_learned 的 per-head 维度（head_dim）一致。
        """
        k = batch.get("k")
        if k is None:
            k = batch.get("key_cache")
        v = batch.get("v")
        if v is None:
            v = batch.get("value_cache")
        if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor):
            return self._to_seq(k), self._to_seq(v)
        return None, None

    @staticmethod
    def _to_seq(t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 4:
            if t.shape[1] < t.shape[2]:
                t = t.transpose(1, 2)  # [B,S,H,D]
            b, s, h, d = t.shape
            t = t.permute(0, 2, 1, 3).reshape(b * h, s, d)  # [B*H,S,D]
        if t.dim() == 2:
            t = t.unsqueeze(0)
        return t.float()

    def _extract_token_seq(self, batch: dict) -> torch.Tensor:
        """从 batch 提取 token 表示序列 [B,S,D]；缺输入时自监督随机降级。"""
        latent = batch.get("latent_state")
        if latent is None:
            latent = batch.get("multi_source_inputs")
        if isinstance(latent, torch.Tensor) and latent.dim() >= 2:
            x = latent.float()
            if x.dim() == 2:
                x = x.unsqueeze(0)
            if x.shape[-1] != self.token_dim:
                # 维度不一致：投影适配（lazy，注册到 self 保证优化器可见）
                key = "_seq_proj"
                if getattr(self, key, None) is None or \
                        getattr(self, key).in_features != x.shape[-1]:
                    setattr(self, key, nn.Linear(x.shape[-1], self.token_dim, bias=False))
                x = getattr(self, key)(x)
            return x[: self.batch_size, : self.seq_len]
        # 自监督降级：随机序列
        return torch.randn(self.batch_size, self.seq_len, self.token_dim,
                           dtype=torch.float32)

    def _select_pairs(self, k: torch.Tensor, ratio: float):
        """按 K 余弦找高相似相邻对，返回 (merged_idx, pairs)。"""
        B, S, D = k.shape
        if S <= 2 or ratio <= 0:
            return [], []
        kn = F.normalize(k.float(), dim=-1)
        cos = (kn[:, :-1] * kn[:, 1:]).mean(dim=(0, -1))  # [S-1]
        max_merge = max(0, int(S * ratio))
        used, merged, pairs = set(), [], []
        for i in torch.argsort(cos, descending=True).tolist():
            if len(merged) >= max_merge:
                break
            if i in used or (i + 1) in used or (i - 1) in used:
                continue
            merged.append(i)
            used.add(i)
            used.add(i + 1)
            pairs.append(i)
        return merged, pairs

    def _compress_rebuild(self, k: torch.Tensor, v: torch.Tensor, pairs, soft_ratio=None):
        """压缩并重建被合并对的 K/V，返回 (recon_k, recon_v, gate_mean)。

        soft_ratio: 可微合并强度 [0~1]。给出时用软重建
        rebuilt_soft = r*rebuilt + (1-r)*orig_token，使"压缩强度"可微（模型自学习）；
        缺省时硬重建（rebuilt 直接作为重建，推理用）。
        """
        gate_list, rk_list, rv_list = [], [], []
        for i in pairs:
            ki, kj = k[:, i], k[:, i + 1]
            vi, vj = v[:, i], v[:, i + 1]
            g = torch.sigmoid(self.merge_gate(torch.cat([ki, kj], dim=-1)))  # [B,1]
            gate_list.append(g.mean().item())
            merged = g * ki + (1 - g) * kj           # 门控加权合并
            code = self.merge_proj_down(merged)      # [B,r] 压缩表示
            rebuilt = self.merge_proj_up(code)       # [B,D] 重建
            if soft_ratio is not None:
                # 软重建：模型学"用多少重建 vs 保原"（r 可微）
                rebuilt_k = soft_ratio * rebuilt + (1 - soft_ratio) * merged
                rebuilt_v = soft_ratio * rebuilt + (1 - soft_ratio) * (g * vi + (1 - g) * vj)
                rk_list += [rebuilt_k, rebuilt_k]
                rv_list += [rebuilt_v, rebuilt_v]
            else:
                rk_list += [rebuilt, rebuilt]
                rv_list += [rebuilt, rebuilt]
        recon_k = torch.stack(rk_list, dim=1)  # [B, 2*npairs, D]
        recon_v = torch.stack(rv_list, dim=1)
        gate_mean = float(sum(gate_list) / len(gate_list)) if gate_list else 0.0
        return recon_k, recon_v, gate_mean

    # ------------------------------------------------------------------
    # 推理接口：学习式合并（替代硬均值 merge_sequence_kv）
    # ------------------------------------------------------------------
    @torch.no_grad()
    def merge_kv_learned(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        merge_ratio: Optional[float] = None,
        sim_threshold: Optional[float] = None,
        head_last: bool = True,
        force_pairs: Optional[list] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """用学到的压缩器合并 KV（学习式，非硬平均）。

        Args:
            k, v: KV 张量。head_last=True 时 [B,S,H,D]（KVCacheManager 风格）；
                  head_last=False 时 [B,H,S,D]（transformers 风格）。
            merge_ratio: 合并比例，None 用组件配置。
            sim_threshold: 相似度阈值（预留，学习式主要按 top-k 合并）。
            force_pairs: 外部给定待合并的相邻对索引（跨层统一，保证各层 seq 一致）；
                         为 None 时内部按相似度贪心自选。

        Returns:
            (new_k, new_v)：合并后的 KV，维度布局与输入一致。
        """
        if not _HAS_TORCH:
            return k, v
        ratio = self.merge_ratio if merge_ratio is None else float(merge_ratio)
        if head_last:
            kt, vt = k.transpose(1, 2), v.transpose(1, 2)  # -> [B,H,S,D]
        else:
            kt, vt = k, v
        B, H, S, D = kt.shape
        if S <= 2 or ratio <= 0:
            return k, v
        if force_pairs is not None:
            pairs = [p for p in force_pairs if 0 <= p < S - 1]
        else:
            pairs = self._select_merge_pairs(kt, ratio)
        if not pairs:
            return k, v
        # 逐对门控加权合并 + 重建
        out_k, out_v, pos = [], [], 0
        while pos < S:
            if pos in pairs:
                ki, kj = kt[:, :, pos], kt[:, :, pos + 1]
                vi, vj = vt[:, :, pos], vt[:, :, pos + 1]
                g = torch.sigmoid(self.merge_gate(torch.cat(
                    [ki, kj], dim=-1)))  # [B,H,1]
                mk = g * ki + (1 - g) * kj
                mv = g * vi + (1 - g) * vj
                code_k = self.merge_proj_down(mk)   # [B,H,r]
                code_v = self.merge_proj_down(mv)
                out_k.append(self.merge_proj_up(code_k))
                out_v.append(self.merge_proj_up(code_v))
                pos += 2
            else:
                out_k.append(kt[:, :, pos])
                out_v.append(vt[:, :, pos])
                pos += 1
        nk = torch.stack(out_k, dim=2).to(k.dtype)
        nv = torch.stack(out_v, dim=2).to(v.dtype)
        if head_last:
            return nk.transpose(1, 2), nv.transpose(1, 2)
        return nk, nv

    def _select_merge_pairs(self, kt: torch.Tensor, ratio: float):
        """跨头平均相似度选高相似相邻对（与 merge_sequence_kv 一致的贪心）。"""
        S = kt.shape[2]
        kn = F.normalize(kt.float(), dim=-1)
        cos = (kn[:, :, :-1] * kn[:, :, 1:]).mean(dim=(0, 1, -1))  # [S-1]
        max_merge = max(0, int(S * ratio))
        used, pairs = set(), []
        for i in torch.argsort(cos, descending=True).tolist():
            if len(pairs) >= max_merge:
                break
            if i in used or (i + 1) in used or (i - 1) in used:
                continue
            pairs.append(i)
            used.add(i)
            used.add(i + 1)
        return pairs

    def get_state(self) -> Dict[str, Any]:
        """返回 detach 状态（组件状态管理规范）。"""
        return {"compress_dim": self.compress_dim, "token_dim": self.token_dim}
