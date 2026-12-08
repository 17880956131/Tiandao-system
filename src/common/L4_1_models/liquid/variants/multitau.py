# -*- coding: utf-8 -*-
# [P430 A14 液态多 tau 并行组变体] 统一计算图组件（2026-09-30）
# 设计：快/慢时间常数并行组（对齐《你一生的故事》七肢桶「整体并行理解」）：
#      - 快通道 tau_fast：捕获瞬态（低层细节，快速响应）
#      - 慢通道 tau_slow：捕获长程（整体结构，缓慢积分）
#      - 一阶泄漏积分器离散化：h_t = (1 - 1/tau)·h_{t-1} + (1/tau)·enc(x)
#      两通道状态并行 → 融合投影 → 预测编码自监督（液态预测训练）。
# [P582] 真递归积分落地说明：
#   - 文件头原公式 h_t = (1-1/tau)·h_{t-1} 在 tau<1（如 tau_fast=0.2）时泄漏系数为负
#     → 递归发散。落地采用指数泄漏 exp(-1/tau)，恒稳定（leak∈(0,1) 对任意 tau>0），
#     tau 大时与原式渐近等价——这是有意的设计修正，不是笔误。
#   - 训练路径（self.training=True）：每步不读跨步 buffer，h_t = k·e（P0-2 无跨步图依赖，
#     训练单步增益与 P430 静态缩放逐位一致）；推理 eval 路径：buffer 真跨步累积
#     h_t = leak·h_{t-1} + k·e，batch 均值写回 = 脑区共享状态约定。
# 变体并存（P371）：id = liquid_multitau，与 P427 liquid_neuron_system 并存不互斥。
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional

from common.L3_0_base import BaseModule
from common.L1_0_definitions.trainer_types import TrainStepResult


class LiquidMultiTau(nn.Module, BaseModule):
    """液态多时间常数并行组变体（快/慢 tau）。

    - enc: 共享输入编码（input_dim → hidden_dim）
    - fast/slow 泄漏积分器：tau_fast / tau_slow（时间常数，步数尺度）
    - fusion: 拼接融合投影 + LayerNorm → fused 表征
    - train_step：预测编码（fused → 预测头 → 与输入编码余弦/MSE 一致性），自监督
    """

    def __init__(self, input_dim: int = 128, hidden_dim: int = 64,
                 tau_fast: float = 0.2, tau_slow: float = 3.0,
                 predict_weight: float = 0.5,
                 enable_recurrence: bool = True, state_init: str = "zero"):
        nn.Module.__init__(self)
        BaseModule.__init__(self)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.tau_fast = max(0.05, float(tau_fast))
        self.tau_slow = max(0.05, float(tau_slow))
        self.predict_weight = float(predict_weight)
        # [P582] 真递归积分开关 / 状态初始化方式（注册表 inspect 签名过滤：必须在签名内才会被配置注入）
        self.enable_recurrence = bool(enable_recurrence)
        self.state_init = str(state_init)
        if self.state_init != "zero":
            raise ValueError(
                f"[P582] state_init={self.state_init!r} 当前仅支持 'zero' 初始化，"
                f"其余取值为扩展位预留。")

        self.enc = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU())
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        self.predict_head = nn.Linear(hidden_dim, input_dim)
        # 积分器状态（推理缓冲；训练时每步重置 → 无跨步图依赖，符合 P0-2 状态规范）
        self.register_buffer("fast_state", torch.zeros(hidden_dim))
        self.register_buffer("slow_state", torch.zeros(hidden_dim))
        self._stats = {"taus": f"{self.tau_fast}/{self.tau_slow}", "mean_loss": 0.0}

    # ── P373 五项接口 ──
    def get_component_name(self) -> str:
        return "liquid_multitau"

    def is_trainable(self) -> bool:
        return True

    def get_train_config(self):
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(), enabled=True,
            learning_rate=1e-4, weight_decay=1e-5, freeze=False,
            grad_clip=1.0, loss_weight=1.0,
        )

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    # ── 并行双 tau 前向 ──
    def forward_parallel(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """快/慢通道并行处理（统一泄漏积分骨架 h_t = leak·h_{t-1} + k·e）。

        [P582] 分支约定：
          - 训练模式（self.training=True）或递归关闭（enable_recurrence=False）：
            h_t = k·e —— 训练每步重置（P0-2 无跨步图依赖），递归关闭时完全退回
            P430 静态增益缩放，数值逐位一致。
          - eval 且递归开：h_t = leak·h_{t-1} + k·e —— buffer 真跨步累积，
            写回用 batch 均值（脑区共享状态约定，B=1 时即该帧状态）。
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
        e = self.enc(x)                                          # [B,H]
        k_f, k_s = 1.0 / self.tau_fast, 1.0 / self.tau_slow
        # [P582] 指数泄漏系数：leak = exp(-1/tau) ∈ (0,1) 恒稳定
        #   （原注释公式 (1-1/tau) 在 tau<1 时泄漏系数为负 → 递归发散，故有意修正）
        leak_f = math.exp(-1.0 / self.tau_fast)
        leak_s = math.exp(-1.0 / self.tau_slow)
        if self.training or not self.enable_recurrence:
            # 离散泄漏积分（训练/静态兜底，无跨步状态下的等价稳态响应）：
            #   快通道 tau 小 → k 大 → 放大瞬态输入（快速响应，捕获细节）
            #   慢通道 tau 大 → k 小 → 衰减输入（缓慢积分，保留长程结构）
            fast = k_f * e
            slow = k_s * e
        else:
            # eval 真递归：读跨步 buffer（惰性迁移到输入 device）→ 积分 → batch 均值写回
            h_prev_f = self._state_to_device("fast_state", e)
            h_prev_s = self._state_to_device("slow_state", e)
            fast = leak_f * h_prev_f.unsqueeze(0) + k_f * e
            slow = leak_s * h_prev_s.unsqueeze(0) + k_s * e
            self.fast_state.copy_(fast.detach().mean(dim=0))     # detach 防 buffer 接梯度
            self.slow_state.copy_(slow.detach().mean(dim=0))
        fused = self.fusion(torch.cat([fast, slow], dim=-1))
        pred = self.predict_head(fused)
        return {"fast": fast, "slow": slow, "fused": fused, "pred": pred}

    # [P582] 推理流切换/场景重置：清空快/慢通道跨步累积状态。
    def reset_state(self) -> None:
        fast_state = getattr(self, "fast_state", None)
        slow_state = getattr(self, "slow_state", None)
        if fast_state is not None:
            fast_state.zero_()
        if slow_state is not None:
            slow_state.zero_()

    # [P582] buffer 惰性 device 迁移：buffer 与参考张量 device 不一致则迁移并写回，再返回。
    def _state_to_device(self, name: str, ref: torch.Tensor) -> torch.Tensor:
        buf = getattr(self, name)
        if buf.device != ref.device:
            buf = buf.to(ref.device)
            setattr(self, name, buf)                             # nn.Module.__setattr__ 更新 _buffers
        return buf

    # [P573] P373 标准 forward：组合组件（ComposedComponent）按 comp(batch) 调用，
    # 返回融合表征张量（forward_parallel 的 fused）。液态多时间常数作为子组件参与配置组合。
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.forward_parallel(x)
        return out["fused"]

    # ── P373 train_step ──
    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        x = batch.get("brain_state")
        if x is None:
            x = batch.get("visual_features")
        if x is None or x.numel() == 0:
            dev = self._first_dev()
            return TrainStepResult(loss=torch.zeros(1, device=dev, requires_grad=True) * 0.0,
                                   metrics={"loss": 0.0, "skipped": "no_input"})
        # [P714] 维度对齐：批次脑态向量维 ≠ enc 输入维时补齐/截断（短板 slice 无效曾致 matmul 撞层）
        if x.dim() > 2:
            x = x.reshape(x.shape[0], -1)
        if x.shape[-1] != self.input_dim:
            if x.shape[-1] < self.input_dim:
                _pad = torch.zeros(x.shape[0], self.input_dim - x.shape[-1],
                                   device=x.device, dtype=x.dtype)
                x = torch.cat([x, _pad], dim=-1)
            else:
                x = x[..., :self.input_dim]
        out = self.forward_parallel(x)
        # 预测编码自监督：fused 表征回投影 与 输入编码一致（快慢通道互补压缩）
        pred_loss = F.mse_loss(out["pred"], x)
        # 快慢通道互异正则：快通道应捕获瞬态（与输入编码残差大），慢通道趋稳（残差小）
        e = self.enc(x)
        diff_reg = F.mse_loss(out["fast"], e) - F.mse_loss(out["slow"], e)
        loss = pred_loss + 0.05 * diff_reg
        self._stats["mean_loss"] = 0.9 * self._stats["mean_loss"] + 0.1 * float(loss.detach())
        return TrainStepResult(loss=loss,
                               metrics={"loss": float(loss.detach()),
                                        "pred_loss": float(pred_loss.detach())})

    def _first_dev(self):
        p = next(self.parameters(), None)
        return p.device if p is not None else torch.device("cpu")

    # ── 推理接口 ──
    def time_scale_probe(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """时间尺度探针：快/慢通道输出 + 融合表征（多时间尺度并行理解）。"""
        with torch.no_grad():
            out = self.forward_parallel(x)
            return {"fast_state": out["fast"], "slow_state": out["slow"],
                    "fused": out["fused"]}

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._stats)
