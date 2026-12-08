# -*- coding: utf-8 -*-
"""
BidirectionalAttentionVerifier — 双注意力交叉验证 + intent_weight 自适应调节

原理:
  同时运行 QKV-only (3头) 和 QKV+I fused (4头) 两种注意力，
  对比两者的输出/注意力分布/信息流向，产生一致性信号，
  用该信号动态调节 intent_weight，消除硬编码旋钮。

验证维度:
  1. 输出余弦相似度 — 两路输出向量是否指向同一方向
  2. 注意力分布 KL 散度 — 两路注意力模式差异
  3. 有效信息增益 — intent 头给 QKV 增加了多少新信息
  4. 认知稳定性 — 连续步间的一致性变化趋势

自适应控制:
  intent_weight(t) = intent_weight(t-1) + lr * (target_consistency - actual_consistency)
  目标: consistency ≈ 0.7~0.85 (不太一致→意图无效, 太一致→意图冗余)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np


@dataclass
class BidirectionalVerificationResult:
    consistency_score: float
    output_cosine: float
    attention_kl: float
    information_gain: float
    stability_index: float
    intent_weight: float
    intent_weight_target: float
    passed: bool
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return {
            "consistency_score": round(self.consistency_score, 4),
            "output_cosine": round(self.output_cosine, 4),
            "attention_kl": round(self.attention_kl, 4),
            "information_gain": round(self.information_gain, 4),
            "stability_index": round(self.stability_index, 4),
            "intent_weight": round(self.intent_weight, 4),
            "intent_weight_target": round(self.intent_weight_target, 4),
            "passed": self.passed,
        }


class BidirectionalAttentionVerifier(nn.Module):
    """[P444] 死代码：全库无实例化/调用方。

    grep 全库仅命中本文件两处（模块 docstring :3 与类定义 :54），无任何 import/
    实例化/verify() 调用方。保留不删（P145 不删存量组件），仅作历史参考。
    """
    def __init__(self,
                 target_consistency: float = 0.75,
                 consistency_tolerance: float = 0.15,
                 ema_alpha: float = 0.9,
                 intent_lr: float = 0.05,
                 intent_min: float = 0.05,
                 intent_max: float = 0.95):
        super().__init__()
        self.target_consistency = target_consistency
        self.consistency_tolerance = consistency_tolerance
        self.ema_alpha = ema_alpha
        self.intent_lr = intent_lr
        self.intent_min = intent_min
        self.intent_max = intent_max

        self.register_buffer("_consistency_ema", torch.tensor(target_consistency))
        self.register_buffer("_step_count", torch.tensor(0))
        self._history: list = []

    def verify(self, both: Dict[str, Any],
               sparse_attn: Optional[nn.Module] = None) -> BidirectionalVerificationResult:
        qkv_out = both['qkv_output']
        fused_out = both['fused_output']
        qkv_attn = both['qkv_attention']
        fused_attn = both['fused_attention']
        intent_weight_val = float(both['intent_weight'].item())

        output_cosine = self._compute_output_cosine(qkv_out, fused_out)

        attention_kl = self._compute_attention_kl(qkv_attn, fused_attn)

        information_gain = self._compute_information_gain(qkv_out, fused_out)

        consistency_score = self._aggregate_consistency(
            output_cosine, attention_kl, information_gain)

        self._consistency_ema.mul_(self.ema_alpha).add_(
            consistency_score * (1 - self.ema_alpha))

        self._step_count.add_(1)
        stability_index = self._compute_stability()

        intent_weight_target = self._compute_intent_target(
            consistency_score, intent_weight_val)

        passed = abs(consistency_score - self.target_consistency) < self.consistency_tolerance

        result = BidirectionalVerificationResult(
            consistency_score=consistency_score,
            output_cosine=output_cosine,
            attention_kl=attention_kl,
            information_gain=information_gain,
            stability_index=stability_index,
            intent_weight=intent_weight_val,
            intent_weight_target=intent_weight_target,
            passed=passed,
            diagnostics={
                "consistency_ema": float(self._consistency_ema.item()),
                "step": int(self._step_count.item()),
                "divergence_from_target": consistency_score - self.target_consistency,
            },
        )

        self._history.append(result)
        if len(self._history) > 1000:
            self._history = self._history[-500:]

        return result

    def apply_intent_update(self, sparse_attn: nn.Module,
                            target_weight: float):
        current_raw = sparse_attn.intent_weight.data.item()
        new_raw = current_raw + self.intent_lr * (target_weight - current_raw)
        new_raw = max(-3.0, min(3.0, new_raw))
        sparse_attn.intent_weight.data.fill_(new_raw)

    def get_stability_signal(self) -> float:
        if len(self._history) < 3:
            return 0.5
        recent = [r.consistency_score for r in self._history[-5:]]
        return 1.0 - float(np.std(recent)) * 2

    def _compute_output_cosine(self, qkv_out, fused_out) -> float:
        qkv_flat = qkv_out.reshape(-1)
        fused_flat = fused_out.reshape(-1)
        return float(F.cosine_similarity(
            qkv_flat.unsqueeze(0), fused_flat.unsqueeze(0), dim=-1))

    def _compute_attention_kl(self, qkv_attn, fused_attn) -> float:
        qkv_clamped = qkv_attn.clamp_min(1e-9)
        fused_clamped = fused_attn.clamp_min(1e-9)
        kl_qf = F.kl_div(qkv_clamped.log(), fused_clamped,
                          reduction='batchmean', log_target=False)
        kl_fq = F.kl_div(fused_clamped.log(), qkv_clamped,
                          reduction='batchmean', log_target=False)
        jsd = (kl_qf + kl_fq) / 2.0
        return float(torch.tanh(jsd))

    def _compute_information_gain(self, qkv_out, fused_out) -> float:
        qkv_norm = F.normalize(qkv_out, dim=-1)
        fused_norm = F.normalize(fused_out, dim=-1)
        diff = fused_norm - qkv_norm
        gain = float(diff.norm() / (qkv_norm.norm() + 1e-9))
        return float(np.tanh(gain))

    def _aggregate_consistency(self, output_cosine, attention_kl, info_gain) -> float:
        consensus = output_cosine * 0.4 + (1.0 - attention_kl) * 0.35 + (1.0 - info_gain) * 0.25
        return float(np.clip(consensus, 0.0, 1.0))

    def _compute_intent_target(self, consistency_score, current_weight) -> float:
        error = self.target_consistency - consistency_score
        if abs(error) < self.consistency_tolerance:
            return current_weight

        if error > 0:
            adjustment = error * 0.3
        else:
            adjustment = error * 0.5

        target = current_weight + adjustment
        return float(np.clip(target, self.intent_min, self.intent_max))

    def _compute_stability(self) -> float:
        if self._step_count < 3:
            return 1.0
        recent = self._history[-5:]
        if len(recent) < 2:
            return 1.0
        scores = [r.consistency_score for r in recent]
        return float(np.clip(1.0 - np.std(scores) * 3, 0.0, 1.0))

    def get_statistics(self) -> Dict[str, Any]:
        if not self._history:
            return {"verifications": 0, "avg_consistency": 0.0, "pass_rate": 0.0}
        total = len(self._history)
        passed = sum(1 for r in self._history if r.passed)
        return {
            "verifications": total,
            "avg_consistency": round(float(np.mean([r.consistency_score for r in self._history[-100:]])), 4),
            "pass_rate": round(passed / total, 4) if total else 0,
            "current_intent_weight": round(self._history[-1].intent_weight, 4),
            "intent_weight_target": round(self._history[-1].intent_weight_target, 4),
            "stability": round(self._history[-1].stability_index, 4),
        }
