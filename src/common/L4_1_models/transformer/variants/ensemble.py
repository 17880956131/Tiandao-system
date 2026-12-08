# -*- coding: utf-8 -*-
"""
MultiHeadAttentionEnsemble — 多头注意力集成器 v1.0

设计目标:
  消除硬编码的"注意力旋钮"（num_heads 只能固定为 N）。
  通过 YAML 配置动态指定头数组合（如 3头 和 4头），
  同时运行两个不同头数的注意力模块，比较它们的一致性，
  用差异信号调制认知意识矩阵的更新幅度（beta 系数）。

核心流程:
  输入 X
    │
    ├──► MultiHeadAttention(heads=3) ──► output_A
    │
    └──► MultiHeadAttention(heads=4) ──► output_B
    │
    └──► 一致性计算 (Cosine + JSD + InfoGain)
          │
          ▼
      consistency ∈ [0,1]
          │
          ▼
      beta = f(consistency)  → 调制认知矩阵更新幅度
          │
          ▼
      融合输出 = fused(output_A, output_B, consistency)

与现有模块集成:
  - 四头 Transformer:  共享 d_model/d_k, 独立 num_heads
  - 认知意识矩阵:       beta 抑制更新时启用 residual 直通
  - 天眼 (Tianyan):     consistency 持续低于阈值 → 记录异常
  - 天规 (Tiangui):     最低 consistency 要求, 低于阈值 → 安全模式
  - 反思算法:           inconsistency 分析原因 → 生成修正补丁
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
_logger = logging.getLogger(__name__)

try:
    import yaml
    _HAS_YAML = True
except ImportError as e:
    _logger.debug("ensemble 执行失败: %s", e)
    _HAS_YAML = False

from common.L4_1_models.transformer import get_transformer_class
SlidingWindowFourHeadAttention = get_transformer_class("sliding_window_four_head_attention")

logger = logging.getLogger("AttentionEnsemble")


@dataclass
class AttentionEnsembleOutput:
    fused_output: torch.Tensor
    individual_outputs: Dict[str, torch.Tensor]
    consistency_score: float
    output_cosine: float
    attention_jsd: float
    information_gain: float
    beta_coefficient: float
    verdict: str  # "stable" | "uncertain" | "conflict" | "alert"
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return {
            "consistency_score": round(self.consistency_score, 4),
            "output_cosine": round(self.output_cosine, 4),
            "attention_jsd": round(self.attention_jsd, 4),
            "information_gain": round(self.information_gain, 4),
            "beta_coefficient": round(self.beta_coefficient, 4),
            "verdict": self.verdict,
        }


class MultiHeadAttentionEnsemble(nn.Module):
    def __init__(self,
                 d_model: int = 256,
                 head_combo_list: Optional[List[Dict[str, Any]]] = None,
                 config_path: Optional[str] = None,
                 fusion_mode: str = "consensus",
                 consistency_high: float = 0.8,
                 consistency_low: float = 0.3,
                 beta_high: float = 1.0,
                 beta_medium: float = 0.7,
                 beta_low: float = 0.3,
                 alert_threshold: float = 0.3,
                 alert_consecutive: int = 5,
                 d_k: int = 64,
                 window_size: int = 64,
                 dropout: float = 0.1):
        super().__init__()

        if config_path and _HAS_YAML:
            cfg = self._load_config(config_path)
            head_combo_list = cfg.get("heads_combo", head_combo_list)
            fusion_mode = cfg.get("fusion_mode", fusion_mode)
            consistency_high = cfg.get("consistency_high", consistency_high)
            consistency_low = cfg.get("consistency_low", consistency_low)
            beta_cfg = cfg.get("beta", {})
            beta_high = beta_cfg.get("high_consistency", beta_high)
            beta_medium = beta_cfg.get("medium_consistency", beta_medium)
            beta_low = beta_cfg.get("low_consistency", beta_low)
            alert_threshold = beta_cfg.get("alert_threshold", alert_threshold)
            alert_consecutive = beta_cfg.get("alert_consecutive_steps", alert_consecutive)

        if head_combo_list is None:
            head_combo_list = [
                {"name": "3_heads", "num_heads": 3, "intent_weight": 0.35},
                {"name": "4_heads", "num_heads": 4, "intent_weight": 0.70},
            ]

        self.fusion_mode = fusion_mode
        self.consistency_high = consistency_high
        self.consistency_low = consistency_low
        self.beta_high = beta_high
        self.beta_medium = beta_medium
        self.beta_low = beta_low
        self.alert_threshold = alert_threshold
        self.alert_consecutive = alert_consecutive
        self.d_model = d_model
        self.d_k = d_k

        self.heads = nn.ModuleList()
        self.head_names: List[str] = []
        self.head_configs: List[Dict] = []

        for combo in head_combo_list:
            name = combo.get("name", f"head_{len(self.heads)}")
            num_heads = combo.get("num_heads", 4)
            iw = combo.get("intent_weight", 0.35)
            attn = SlidingWindowFourHeadAttention(
                d_model=d_model, d_k=d_k, num_heads=num_heads,
                window_size=window_size, dropout=dropout)
            attn.intent_weight.data.fill_(iw)
            self.heads.append(attn)
            self.head_names.append(name)
            self.head_configs.append(combo)

        self._consistency_history: List[float] = []
        self._beta_history: List[float] = []
        self._alert_count: int = 0
        self._consecutive_low: int = 0
        self._step: int = 0

        self._tianyan_callback: Optional[Callable] = None
        self._reflection_callback: Optional[Callable] = None

        logger.info("注意力集成器: %d个头组, 融合模式=%s",
                     len(self.heads), fusion_mode)
        for i, name in enumerate(self.head_names):
            cfg = self.head_configs[i]
            logger.info("  [%d] %s: num_heads=%d intent_weight=%s",
                         i, name, cfg.get("num_heads"),
                         cfg.get("intent_weight", "default"))

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        base = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))))
        full_path = os.path.join(base, config_path)
        if not os.path.exists(full_path):
            full_path = config_path
        if os.path.exists(full_path):
            with open(full_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            return cfg.get("attention", {})
        return {}

    def set_tianyan_callback(self, cb: Callable):
        self._tianyan_callback = cb

    def set_reflection_callback(self, cb: Callable):
        self._reflection_callback = cb

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None,
                consciousness_state: Optional[torch.Tensor] = None
                ) -> AttentionEnsembleOutput:
        self._step += 1

        all_outputs: Dict[str, torch.Tensor] = {}
        all_attentions: List[torch.Tensor] = []

        for i, attn in enumerate(self.heads):
            out, info = attn(x, mask=mask, consciousness_state=consciousness_state)
            name = self.head_names[i]
            all_outputs[name] = out
            all_attentions.append(info.get("attention_weights", info.get("qkv_scores", out)))

        consistency, cosine, jsd, info_gain = self._compute_consistency(
            all_outputs, all_attentions)

        output_names = list(all_outputs.keys())
        if len(output_names) >= 2:
            fused = self._fuse(all_outputs, consistency)
        else:
            fused = all_outputs[output_names[0]]

        beta = self._compute_beta(consistency)
        verdict = self._compute_verdict(consistency)

        self._consistency_history.append(consistency)
        self._beta_history.append(beta)

        if consistency < self.consistency_low:
            self._consecutive_low += 1
        else:
            self._consecutive_low = 0

        if self._consecutive_low >= self.alert_consecutive:
            self._alert_count += 1
            self._consecutive_low = 0
            self._fire_tianyan(consistency, verdict)
            self._fire_reflection(consistency, all_outputs)

        if len(self._consistency_history) > 500:
            self._consistency_history = self._consistency_history[-250:]
            self._beta_history = self._beta_history[-250:]

        return AttentionEnsembleOutput(
            fused_output=fused,
            individual_outputs=all_outputs,
            consistency_score=consistency,
            output_cosine=cosine,
            attention_jsd=jsd,
            information_gain=info_gain,
            beta_coefficient=beta,
            verdict=verdict,
            diagnostics={
                "step": self._step,
                "alert_count": self._alert_count,
                "consecutive_low": self._consecutive_low,
                "head_names": self.head_names,
                "fusion_mode": self.fusion_mode,
            },
        )

    def _compute_consistency(self, outputs: Dict[str, torch.Tensor],
                             attentions: List[torch.Tensor]
                             ) -> Tuple[float, float, float, float]:
        names = list(outputs.keys())
        if len(names) < 2:
            return 1.0, 1.0, 0.0, 0.0

        out_a = outputs[names[0]].reshape(-1)
        out_b = outputs[names[1]].reshape(-1)
        cosine = float(F.cosine_similarity(
            out_a.unsqueeze(0), out_b.unsqueeze(0), dim=-1))

        jsd = 0.0
        if len(attentions) >= 2:
            a0_avg = attentions[0].mean(dim=1)
            a1_avg = attentions[1].mean(dim=1)
            if a0_avg.shape != a1_avg.shape:
                min_seq = min(a0_avg.shape[-1], a1_avg.shape[-1])
                a0_avg = a0_avg[..., :min_seq, :min_seq]
                a1_avg = a1_avg[..., :min_seq, :min_seq]
            a0_flat = a0_avg.reshape(1, -1).clamp_min(1e-9)
            a1_flat = a1_avg.reshape(1, -1).clamp_min(1e-9)
            kl_01 = F.kl_div(a0_flat.log(), a1_flat,
                              reduction='batchmean', log_target=False)
            kl_10 = F.kl_div(a1_flat.log(), a0_flat,
                              reduction='batchmean', log_target=False)
            jsd = float(torch.tanh((kl_01 + kl_10) / 2))

        out_a_norm = F.normalize(outputs[names[0]], dim=-1)
        out_b_norm = F.normalize(outputs[names[1]], dim=-1)
        info_gain = float(torch.tanh(
            (out_b_norm - out_a_norm).norm() / (out_a_norm.norm() + 1e-9)))

        consistency = float(np.clip(
            cosine * 0.4 + (1.0 - jsd) * 0.35 + (1.0 - info_gain) * 0.25,
            0.0, 1.0))

        return consistency, cosine, jsd, info_gain

    def _fuse(self, outputs: Dict[str, torch.Tensor],
              consistency: float) -> torch.Tensor:
        names = list(outputs.keys())
        out_a = outputs[names[0]]
        out_b = outputs[names[1]]

        if self.fusion_mode == "consensus":
            if consistency >= self.consistency_high:
                return (out_a + out_b) / 2
            elif consistency >= self.consistency_low:
                ratio = (consistency - self.consistency_low) / (
                    self.consistency_high - self.consistency_low + 1e-9)
                return out_a * (1 - ratio) + out_b * ratio
            else:
                return (out_a + out_b) / 2

        elif self.fusion_mode == "adaptive_weighted":
            lbd = torch.sigmoid(torch.tensor((consistency - 0.5) * 10.0))
            return lbd * out_a + (1 - lbd) * out_b

        elif self.fusion_mode == "entropy_gated":
            entropy_a = self._compute_entropy(out_a)
            entropy_b = self._compute_entropy(out_b)
            total = entropy_a + entropy_b + 1e-9
            wa = entropy_b / total
            wb = entropy_a / total
            return wa * out_a + wb * out_b

        return (out_a + out_b) / 2

    def _compute_beta(self, consistency: float) -> float:
        if consistency >= self.consistency_high:
            return self.beta_high
        elif consistency >= self.consistency_low:
            ratio = (consistency - self.consistency_low) / (
                self.consistency_high - self.consistency_low + 1e-9)
            return self.beta_low + ratio * (self.beta_high - self.beta_low)
        else:
            return self.beta_low

    def _compute_verdict(self, consistency: float) -> str:
        if consistency >= self.consistency_high:
            return "stable"
        elif consistency >= 0.6:
            return "uncertain"
        elif consistency >= self.consistency_low:
            return "conflict"
        else:
            return "alert"

    def _compute_entropy(self, x: torch.Tensor) -> float:
        x_norm = F.softmax(x.reshape(-1), dim=0)
        return float(-torch.sum(x_norm * torch.log(x_norm + 1e-12)))

    def _fire_tianyan(self, consistency: float, verdict: str):
        # 防抖: 只在初次触发或每隔 50 步报告一次
        if self._alert_count > 1 and self._alert_count % 10 != 0:
            return
        logger.warning("[天眼] 注意力一致性持续过低: %.4f (%s), 连续%d步 #%d",
                       consistency, verdict, self.alert_consecutive, self._alert_count)
        if self._tianyan_callback:
            try:
                self._tianyan_callback({
                    "event": "attention_inconsistency",
                    "consistency": consistency,
                    "verdict": verdict,
                    "step": self._step,
                    "alert_count": self._alert_count,
                })
            except Exception as e:
                logger.warning("_fire_tianyan 执行失败: %s", e)

    def _fire_reflection(self, consistency: float,
                         outputs: Dict[str, torch.Tensor]):
        if self._reflection_callback:
            try:
                self._reflection_callback({
                    "consistency": consistency,
                    "head_names": self.head_names,
                    "step": self._step,
                    "output_norms": {k: float(v.norm()) for k, v in outputs.items()},
                })
            except Exception as e:
                logger.warning("_fire_reflection 执行失败: %s", e)

    def get_ensemble(self) -> nn.ModuleList:
        return self.heads

    def get_statistics(self) -> Dict[str, Any]:
        if not self._consistency_history:
            return {"steps": 0, "avg_consistency": 0.0, "alerts": 0}
        recent = self._consistency_history[-100:]
        return {
            "steps": self._step,
            "avg_consistency": round(float(np.mean(recent)), 4),
            "std_consistency": round(float(np.std(recent)), 4),
            "avg_beta": round(float(np.mean(self._beta_history[-100:])), 4),
            "alerts_triggered": self._alert_count,
            "head_names": self.head_names,
            "fusion_mode": self.fusion_mode,
            "consecutive_low": self._consecutive_low,
            "current_verdict": self._compute_verdict(recent[-1]) if recent else "unknown",
        }
