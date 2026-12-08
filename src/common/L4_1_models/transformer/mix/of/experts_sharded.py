# -*- coding: utf-8 -*-
"""专家级 MoE 分片稀疏激活（2026-08-21）

时空分片 × 稀疏专家结合（Phase 2 层流式 → 专家级更细粒度）：
  - 全量 MoE 的每个专家独立分片落盘（expert_{i}.pt，≤500MB/片 硬约束 L4）
  - 运行时：router 选 top_k 激活专家 → **只加载激活专家权重到真实 device**
    （未激活专家保持 meta，零内存）→ 计算后驱逐回 meta
  - 收益：稀疏激活（未选中专家不参与计算）+ 分片加载（未激活专家不占内存）双叠加

机制复用：
  - router/top_k/稀疏计算：MixtureOfExperts 同逻辑（不重造）
  - meta 参数加载/驱逐：替换参数对象（airllm 标准，同 LayerStreamingLoader.ParamRefillHook）
  - 配置驱动：enabled=False 默认关（全量模式零回归），启用时走分片

适用：executive_control 脑区（MixtureOfExperts 同脑区）推理路径；
训练路径用全量（梯度贯穿，不流式——时空分片专项训练路径原则）。
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("ExpertShardedMoE")


def shard_experts_to_disk(moe: nn.Module, shard_dir: str) -> Dict[str, int]:
    """把全量 MoE 按专家独立分片落盘（expert_{i}.pt + router.pt）

    Args:
        moe: MixtureOfExperts 实例（全量在内存）
        shard_dir: 分片目录

    Returns:
        {expert_count, router_saved}
    """
    os.makedirs(shard_dir, exist_ok=True)
    for i, exp in enumerate(moe.experts):
        sd = {}
        for pname, p in exp.named_parameters():
            sd[pname] = p.detach().clone()
        torch.save(sd, os.path.join(shard_dir, f"expert_{i}.pt"))
    router_sd = {}
    if hasattr(moe, "router"):
        for pname, p in moe.router.named_parameters():
            router_sd[pname] = p.detach().clone()
    if getattr(moe, "router_bias", None) is not None:
        router_sd["router_bias"] = moe.router_bias.detach().clone()
    torch.save(router_sd, os.path.join(shard_dir, "router.pt"))
    logger.info("专家分片落盘: %s 个专家 + router → %s",
                len(moe.experts), shard_dir)
    return {"expert_count": len(moe.experts), "router_saved": 1}


class ExpertShardedMoE(nn.Module):
    """专家级分片稀疏激活 MoE——仅激活专家加载（未激活保持 meta 零内存）"""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_experts: int = 4,
        top_k: int = 2,
        shard_dir: Optional[str] = None,
        device: str = "cpu",
        enabled: bool = False,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.shard_dir = shard_dir
        self.device = device
        self.enabled = enabled  # False=全量模式（默认，零回归）

        # 专家 meta 实例化（零内存）；enabled=True 时分片加载，False 时全量
        from common.L4_1_models.transformer.mix.of.experts import Expert
        self.experts = nn.ModuleList([
            Expert(input_dim, hidden_dim, output_dim).to("meta")
            for _ in range(num_experts)
        ])

        # 分片有效性：enabled=True 但 shard_dir 无分片 → 自动降级全量（L8）
        if enabled:
            router_pt = os.path.join(shard_dir or "", "router.pt")
            if not shard_dir or not os.path.exists(router_pt):
                logger.warning("ExpertShardedMoE: 分片缺失，降级全量模式")
                enabled = False
        self.enabled = enabled

        # router 真实 device（轻量，需参与前向）
        self.router = nn.Linear(input_dim, num_experts)
        self.router_bias = nn.Parameter(torch.zeros(num_experts))
        nn.init.xavier_uniform_(self.router.weight, gain=0.1)
        nn.init.zeros_(self.router.bias)

        if shard_dir and enabled:
            # 加载 router（分片）——专家权重按需加载
            rp = os.path.join(shard_dir, "router.pt")
            if os.path.exists(rp):
                rsd = torch.load(rp, map_location=device)
                for pname, p in self.router.named_parameters():
                    if pname in rsd:
                        self.router._parameters[pname] = nn.Parameter(
                            rsd[pname].to(device), requires_grad=False)
                if "router_bias" in rsd:
                    self.router_bias.data = rsd["router_bias"].to(device)
        else:
            # 全量模式：专家加载到真实 device（meta→空内存 + 重新初始化，与 MoE 等价零回归）
            self.experts.to_empty(device=device)
            for exp in self.experts:
                for m in exp.modules():
                    if isinstance(m, nn.Linear):
                        m.reset_parameters()

        self._stats = {"loads": 0, "evictions": 0}
        self._last_expert_counts = None
        self._last_router_probs = None
        self._aux_loss = torch.tensor(0.0)

    # ── 专家分片加载 / 驱逐 ──────────────────────────────
    def _load_expert(self, idx: int) -> bool:
        """从分片加载专家权重（meta → 真实 device，load_state_dict assign 标准）"""
        if not self.enabled:
            return False
        p = os.path.join(self.shard_dir or "", f"expert_{idx}.pt")
        if not os.path.exists(p):
            return False
        try:
            sd = torch.load(p, map_location=self.device)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_load_expert 执行失败: %s", e)
            return False
        try:
            self.experts[idx].load_state_dict(sd, assign=True)
            self._stats["loads"] += 1
            return True
        except Exception as e:  # noqa: BLE001 — 形状/键不匹配跳过（L8 降级）
            self._stats["load_fails"] = self._stats.get("load_fails", 0) + 1
            logger.debug("专家 %d 加载失败(降级跳过): %s", idx, e)
            return False

    def _evict_expert(self, idx: int):
        """驱逐专家回 meta（释放真实内存，load_state_dict assign 标准）"""
        exp = self.experts[idx]
        meta_sd = {k: torch.empty_like(v, device="meta")
                   for k, v in exp.state_dict().items()}
        try:
            exp.load_state_dict(meta_sd, assign=True)
            self._stats["evictions"] += 1
        except Exception as e:  # noqa: BLE001
            logger.warning("_evict_expert 执行失败: %s", e)

    def _expert_on_device(self, idx: int) -> bool:
        p = next((p for p in self.experts[idx].parameters()), None)
        return p is not None and p.device.type != "meta"

    # ── 前向（稀疏计算，同 MixtureOfExperts 逻辑）────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.view(-1, x.shape[-1]) if x.dim() == 3 else x
        n_tokens = x_flat.size(0)

        router_logits = self.router(x_flat)
        router_logits = router_logits + self.router_bias
        router_probs = torch.sigmoid(router_logits)
        choice = router_probs + self.router_bias
        top_k_weights, top_k_indices = torch.topk(choice, self.top_k, dim=-1)
        top_k_weights = F.softmax(top_k_weights, dim=-1)

        output = torch.zeros(n_tokens, self.experts[0].fc2.out_features,
                             device=x.device, dtype=x.dtype)

        # 稀疏计算：仅加载/计算被选中的专家
        for k in range(self.top_k):
            expert_idx = top_k_indices[:, k]
            weight = top_k_weights[:, k]
            for e in range(self.num_experts):
                mask = (expert_idx == e)
                if not mask.any():
                    continue
                if self.enabled:
                    if not self._load_expert(e):
                        # L8 降级：分片损坏/缺失的专家跳过（不崩，该 token 由其余激活专家承担）
                        continue
                expert_input = x_flat[mask]
                expert_output = self.experts[e](expert_input)
                output[mask] += weight[mask].unsqueeze(-1) * expert_output
                if self.enabled:
                    self._evict_expert(e)

        with torch.no_grad():
            expert_counts = torch.zeros(self.num_experts, device=x.device)
            for k in range(self.top_k):
                for e in range(self.num_experts):
                    expert_counts[e] += (top_k_indices[:, k] == e).sum().float()
            self._last_expert_counts = expert_counts
            self._last_router_probs = router_probs.mean(dim=0)
        if self.training:
            mean_load = expert_counts.mean()
            std_load = expert_counts.std()
            cv2 = (std_load / (mean_load + 1e-8)) ** 2
            self._aux_loss = cv2 * 0.01
        else:
            self._aux_loss = torch.tensor(0.0, device=x.device)

        if len(orig_shape) == 3:
            output = output.view(orig_shape[0], orig_shape[1], -1)
        return output

    @property
    def aux_loss(self) -> torch.Tensor:
        return self._aux_loss

    def get_routing_stats(self) -> dict:
        return {
            "router_probs": self._last_router_probs.tolist() if self._last_router_probs is not None else None,
            "expert_counts": self._last_expert_counts.tolist() if self._last_expert_counts is not None else None,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
        }

    def get_stats(self) -> Dict[str, int]:
        return dict(self._stats)

    def loaded_experts(self) -> List[int]:
        return [i for i in range(self.num_experts) if self._expert_on_device(i)]

    def get_activation_report(self) -> dict:
        return {
            "enabled": self.enabled,
            "shard_dir": self.shard_dir,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "loaded_experts_now": self.loaded_experts(),
            "stats": self.get_stats(),
        }


__all__ = ["ExpertShardedMoE", "shard_experts_to_disk"]
