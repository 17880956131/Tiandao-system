# -*- coding: utf-8 -*-
# [P438] 三进制约束层 Mixin（2026-10-01 原创，2026-10-09 P574 下沉至共享层）
# 目标：把 2T1D 三进制神经元（三态权重 + 死区三态判决）做成脑区无关的通用约束层，
#      任何组件均可继承复用（不再局限于液态）。
# 机制：
#   - 权重三态 STE：w -> clip(round(w/s)*s, -s, s)，梯度直通（前向三态、反向可微）
#   - 输出死区三态：训练期软（sigmoid 温度）、推理期硬（>+θ->+1, <-θ->-1, 否则 0）
#   - 三态化正则：辅助损失 push 权重向最近三态点（O7 软约束思路，λ 可配置）
# 配置：params.constraint_cfg（配置驱动；组件 __init__ 接收 constraint_cfg）
# 合规：Mixin 扩展（规则 G.1），不新建独立模块/训练器/验证脚本；不触碰根目录白名单
# 下沉记录（P574）：原位置 common/L4_1_models/liquid/ternary_constraint_mixin.py
#   已改为兼容转发，本文件为唯一真源。引用方（neurons.py 等）两种路径均可用。
import torch
import torch.nn.functional as F


class TernaryConstraintMixin:
    """三进制约束层 Mixin：任意组件之上的可配置三态权重 + 死区判决（脑区无关）。

    用法：class MyComponent(nn.Module, BaseModule, TernaryConstraintMixin)
    在 __init__ 中调用 self._init_ternary_constraint(cfg)。
    配置段（params.constraint_cfg）：
      enabled: bool            是否启用约束层（默认 False，安全兜底）
      mode: "soft"|"hard"      训练软约束 / 推理硬判决（推理统一 hard）
      deadzone_theta_frac: float  死区宽度 = frac × σ（P438 O4 最优区 1.5~2.0）
      weight_ternary: bool     权重三态 STE 量化开关
      weight_scale: float|None 三态定标（None=按权重最大幅度自动定标）
      weight_reg_lambda: float 三态化正则强度（0 关闭）
    """

    def _init_ternary_constraint(self, cfg: dict):
        """从配置初始化约束层参数（P438：死区 θ∈[1.5σ,2σ] Pareto 最优）。"""
        self._tc_enabled = bool(cfg.get("enabled", False))
        self._tc_mode = str(cfg.get("mode", "soft"))
        self._tc_theta_frac = float(cfg.get("deadzone_theta_frac", 1.75))
        self._tc_weight_ternary = bool(cfg.get("weight_ternary", True))
        self._tc_weight_scale = cfg.get("weight_scale")
        self._tc_reg_lambda = float(cfg.get("weight_reg_lambda", 0.1))
        self._tc_stats = {"zero_ratio": 0.0, "ternary_ratio": 0.0}
        return self

    # ---- 权重三态 STE（前向三态、反向梯度直通）----
    def _ternary_ste(self, w: torch.Tensor) -> torch.Tensor:
        """三态 STE 量化：w -> clip(round(w/s)*s, -s, s)，梯度直通。"""
        if not (self._tc_enabled and self._tc_weight_ternary):
            return w
        s = self._tc_weight_scale
        if s is None:
            s = float(w.abs().max().clamp_min(1e-6))
        w_t = torch.clamp(torch.round(w / s) * s, -s, s)
        return w + (w_t - w).detach()

    def _ternary_weight_reg(self) -> torch.Tensor:
        """三态化正则（每组平均）：push 权重向最近三态点（O7 软约束，可微）。"""
        if not (self._tc_enabled and self._tc_reg_lambda > 0):
            return torch.zeros(1, device=self._tc_dev())
        losses = []
        for p in self.parameters():
            if p.requires_grad and p.dim() >= 2:
                s = self._tc_weight_scale
                if s is None:
                    s = float(p.detach().abs().max().clamp_min(1e-6))
                w_t = torch.clamp(torch.round(p / s) * s, -s, s)
                losses.append(F.mse_loss(p, w_t.detach()))
        if not losses:
            return torch.zeros(1, device=self._tc_dev())
        return sum(losses) / len(losses)

    # ---- 输出死区三态（2T1D 双阈值判决的软件对应）----
    @staticmethod
    def _tc_sigma(x: torch.Tensor) -> float:
        """σ 自动估计：输出幅度标准差（保守下界防死区过小，detach 防告警）。"""
        return float(x.detach().std().clamp_min(1e-4))

    def _ternary_deadzone_soft(self, x: torch.Tensor,
                               temperature: float = 1.0) -> torch.Tensor:
        """软三态（训练期，可微）：sigmoid 温度软化，死区内趋近 0。"""
        theta = self._tc_theta_frac * self._tc_sigma(x)
        pos = torch.sigmoid((x - theta) / max(temperature, 1e-3))
        neg = torch.sigmoid((-x - theta) / max(temperature, 1e-3))
        return pos - neg

    def _ternary_deadzone_hard(self, x: torch.Tensor) -> torch.Tensor:
        """硬三态（推理/评估）：> +θ -> +1；< -θ -> -1；否则 0。"""
        theta = self._tc_theta_frac * self._tc_sigma(x)
        out = torch.zeros_like(x)
        out = torch.where(x > theta, torch.ones_like(x), out)
        out = torch.where(x < -theta, -torch.ones_like(x), out)
        return out

    def _ternary_deadzone_hard_ste(self, x: torch.Tensor) -> torch.Tensor:
        """硬三态 + 直通梯度（STE）：前向硬判决，反向梯度直通（identity）。

        [P438 10.8] 供"hard 输出需回灌训练链路"场景（意图注入 / 液态输出→
        认知矩阵再训练）：保留 hard 的离散语义，同时避免输出常量导致
        下游梯度冻结（C3 互测：out+hard 意图梯度归零、PPL 劣化 109.6%）。
        """
        theta = self._tc_theta_frac * self._tc_sigma(x)
        out = torch.zeros_like(x)
        out = torch.where(x > theta, torch.ones_like(x), out)
        out = torch.where(x < -theta, -torch.ones_like(x), out)
        return x + (out - x).detach()

    def _apply_ternary_constraint(self, x: torch.Tensor) -> torch.Tensor:
        """应用约束：soft / hard / hard_ste；记录零态占比统计。

        mode: "soft"=sigmoid 软化（训练安全）；"hard"=硬三态（推理/只读下游）；
              "hard_ste"=硬判决 + 梯度直通（[P438 10.8] 可回灌训练链路的硬输出）。
        """
        if not self._tc_enabled:
            return x
        if self._tc_mode == "hard_ste":
            # 硬判决 + STE 直通梯度（前向三态、反向 identity），训练/推理均生效
            out = self._ternary_deadzone_hard_ste(x)
        elif self._tc_mode == "hard" or not getattr(self, "training", True):
            # 独立实例（无 nn.Module 宿主）默认训练态走 soft；宿主评估期走 hard
            out = self._ternary_deadzone_hard(x)
        else:
            out = self._ternary_deadzone_soft(x)
        with torch.no_grad():
            zr = float((out == 0).float().mean())
            self._tc_stats["zero_ratio"] = (0.9 * self._tc_stats["zero_ratio"]
                                            + 0.1 * zr)
        return out

    def get_ternary_stats(self) -> dict:
        """约束层统计（零态占比等），供监控/验证读取。"""
        return dict(getattr(self, "_tc_stats", {}))

    def _tc_dev(self) -> torch.device:
        p = next(self.parameters(), None)
        return p.device if p is not None else torch.device("cpu")
