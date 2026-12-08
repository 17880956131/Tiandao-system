# -*- coding: utf-8 -*-
"""
P121-V2 全脑区域同步自适应扩层扩维机制

扩展auto_scaling.py，支持：
1. 全脑各区域注册表（可调参数、范围、重要性权重）
2. 按区域重要性分配算力/显存预算
3. 多区域协同优化（总预算约束下优化所有区域）
4. 自动批准流程（配置生成→验证→自动批准）
5. 配置推送（写入YAML + 变更日志 + 版本管理）

用法：
    from common.L4_0_engines.hardware.whole_brain_auto_scaling import whole_brain_auto_configure

    # 一键全脑自适应配置
    result = whole_brain_auto_configure(auto_approve=True)
    print(result.summary())
    print(result.approved)
"""
from __future__ import annotations

import logging
import os
import time
import yaml
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

from common.L4_0_engines.hardware.auto_scaling import (
    HardwareProfiler,
    HardwareProfile,
    ModelConfig,
)

logger = logging.getLogger("whole_brain_auto_scaling")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))))


# ══════════════════════════════════════════════════════════════
# 全脑区域注册表
# ══════════════════════════════════════════════════════════════

@dataclass
class RegionSpec:
    """脑区规格定义"""
    region_id: str
    name: str
    importance_weight: float  # 重要性权重0-1，决定预算分配
    current_params_m: float  # 当前参数量(M)
    tunable_params: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # 格式: {"num_layers": {"min":1, "max":12, "step":1, "current":1},
    #        "d_model": {"min":128, "max":1024, "step":128, "current":512}}

    def estimate_params(self, config: Dict[str, int]) -> float:
        """估算给定配置下的参数量(M) - 由子类实现"""
        return self.current_params_m


class LanguageRegionSpec(RegionSpec):
    """语言/概念区域（concept_decoder）"""

    def __init__(self):
        super().__init__(
            region_id="language",
            name="语言/概念区域 (concept_decoder)",
            importance_weight=0.50,
            current_params_m=9.30,
            tunable_params={
                "num_layers": {"min": 1, "max": 12, "step": 1, "current": 1},
                "d_model": {"min": 256, "max": 768, "step": 128, "current": 512},
                "num_heads": {"min": 4, "max": 16, "step": 2, "current": 8},
                "embed_dim": {"min": 64, "max": 256, "step": 64, "current": 128},
                "state_dim": {"min": 128, "max": 512, "step": 128, "current": 256},
            },
        )

    def estimate_params(self, config: Dict[str, int]) -> float:
        """估算语言区域参数量(M)"""
        num_layers = config.get("num_layers", 1)
        d_model = config.get("d_model", 512)
        embed_dim = config.get("embed_dim", 128)
        state_dim = config.get("state_dim", 256)
        vocab_size = 2048

        # 四头Transformer每层约14×d_model²参数
        transformer_params = num_layers * 14 * d_model * d_model
        # embedding + lm_head
        embed_params = vocab_size * embed_dim + vocab_size * d_model
        # 状态投影 + 门控
        state_params = 3 * d_model * state_dim + 2 * d_model * state_dim
        # embed投影
        proj_params = embed_dim * d_model

        total = transformer_params + embed_params + state_params + proj_params
        return total / 1e6


class StateRegionSpec(RegionSpec):
    """全局状态区域（_state_param）"""

    def __init__(self):
        super().__init__(
            region_id="global_state",
            name="全局状态区域 (_state_param)",
            importance_weight=0.15,
            current_params_m=2.10,
            tunable_params={
                "state_dim": {"min": 256, "max": 1024, "step": 128, "current": 512},
                "state_count": {"min": 512, "max": 4096, "step": 256, "current": 1024},
            },
        )

    def estimate_params(self, config: Dict[str, int]) -> float:
        state_dim = config.get("state_dim", 512)
        state_count = config.get("state_count", 1024)
        return (state_dim * state_count) / 1e6


class WaveEvolverSpec(RegionSpec):
    """波演化器区域（_wave_evolver）"""

    def __init__(self):
        super().__init__(
            region_id="wave_evolver",
            name="波演化器 (_wave_evolver)",
            importance_weight=0.10,
            current_params_m=0.88,
            tunable_params={
                "num_conv_layers": {"min": 2, "max": 8, "step": 1, "current": 2},
                "channels": {"min": 32, "max": 128, "step": 16, "current": 64},
            },
        )

    def estimate_params(self, config: Dict[str, int]) -> float:
        num_layers = config.get("num_conv_layers", 2)
        channels = config.get("channels", 64)
        # 3D卷积: in_ch×out_ch×3×3×3
        in_ch = 16  # 输入通道固定
        per_layer = in_ch * channels * 27 + channels * channels * 27 * (num_layers - 1)
        return per_layer / 1e6


class ConsciousnessRegionSpec(RegionSpec):
    """意识计算区域（consciousness_decoder + predictor）"""

    def __init__(self):
        super().__init__(
            region_id="consciousness",
            name="意识计算区域 (consciousness_decoder)",
            importance_weight=0.10,
            current_params_m=0.20,
            tunable_params={
                "num_layers": {"min": 2, "max": 8, "step": 1, "current": 3},
                "hidden_dim": {"min": 128, "max": 512, "step": 64, "current": 128},
            },
        )

    def estimate_params(self, config: Dict[str, int]) -> float:
        num_layers = config.get("num_layers", 3)
        hidden_dim = config.get("hidden_dim", 128)
        input_dim = 512
        output_dim = 64
        # 每层: input×hidden + hidden×hidden（中间层）+ LayerNorm
        params = input_dim * hidden_dim + hidden_dim * output_dim
        params += (num_layers - 2) * hidden_dim * hidden_dim * 2
        params += num_layers * hidden_dim * 2  # LayerNorm
        return params / 1e6


class HiddenProcessingSpec(RegionSpec):
    """隐藏层处理区域（hidden_1/2 + projections）"""

    def __init__(self):
        super().__init__(
            region_id="hidden_processing",
            name="隐藏层处理区域 (hidden/projections)",
            importance_weight=0.08,
            current_params_m=0.20,
            tunable_params={
                "hidden_dim": {"min": 64, "max": 256, "step": 32, "current": 128},
                "num_hidden_layers": {"min": 1, "max": 4, "step": 1, "current": 2},
            },
        )

    def estimate_params(self, config: Dict[str, int]) -> float:
        hidden_dim = config.get("hidden_dim", 128)
        num_layers = config.get("num_hidden_layers", 2)
        input_dim = 512
        params = input_dim * hidden_dim + hidden_dim * input_dim
        params += (num_layers - 1) * hidden_dim * hidden_dim
        params += num_layers * hidden_dim * 2  # LayerNorm
        return params / 1e6


class GatingRegionSpec(RegionSpec):
    """门控/融合区域（_fusion_gate等）"""

    def __init__(self):
        super().__init__(
            region_id="gating",
            name="门控融合区域 (fusion_gate)",
            importance_weight=0.07,
            current_params_m=0.10,
            tunable_params={
                "gate_dim": {"min": 32, "max": 128, "step": 16, "current": 64},
                "num_gate_layers": {"min": 1, "max": 3, "step": 1, "current": 1},
            },
        )

    def estimate_params(self, config: Dict[str, int]) -> float:
        gate_dim = config.get("gate_dim", 64)
        num_layers = config.get("num_gate_layers", 1)
        input_dim = 512
        params = input_dim * gate_dim + gate_dim * input_dim
        params += (num_layers - 1) * gate_dim * gate_dim
        return params / 1e6


class VisualRegionSpec(RegionSpec):
    """视觉脉冲编码区域（VisualSpikeTrain，LIF 神经元）"""

    def __init__(self):
        super().__init__(
            region_id="vision",
            name="视觉脉冲编码 (VisualSpikeTrain)",
            importance_weight=0.12,
            current_params_m=0.016,
            tunable_params={
                "dim": {"min": 64, "max": 256, "step": 64, "current": 128},
                "steps": {"min": 8, "max": 32, "step": 8, "current": 16},
            },
        )

    def estimate_params(self, config: Dict[str, int]) -> float:
        dim = config.get("dim", 128)
        # 可训练输入投影 Linear(dim, dim)（+bias），主导项 dim²
        return (dim * dim + dim) / 1e6


class AuditoryRegionSpec(RegionSpec):
    """听觉脉冲编码区域（AuditorySpikeTrain，LIF+不应期）"""

    def __init__(self):
        super().__init__(
            region_id="auditory",
            name="听觉脉冲编码 (AuditorySpikeTrain)",
            importance_weight=0.06,
            current_params_m=0.004,
            tunable_params={
                "dim": {"min": 32, "max": 128, "step": 32, "current": 64},
                "steps": {"min": 16, "max": 64, "step": 16, "current": 32},
            },
        )

    def estimate_params(self, config: Dict[str, int]) -> float:
        dim = config.get("dim", 64)
        return (dim * dim + dim) / 1e6


class WorldModelRegionSpec(RegionSpec):
    """世界模型区域（JEPAWorldModel：编码器 + 动力学预测器）"""

    def __init__(self):
        super().__init__(
            region_id="world_model",
            name="世界模型 (JEPAWorldModel)",
            importance_weight=0.10,
            current_params_m=0.65,
            tunable_params={
                "latent_dim": {"min": 128, "max": 512, "step": 128, "current": 256},
                "hidden_dim": {"min": 256, "max": 1024, "step": 256, "current": 512},
            },
        )

    def estimate_params(self, config: Dict[str, int]) -> float:
        latent = config.get("latent_dim", 256)
        hidden = config.get("hidden_dim", 512)
        # encoder(visual 512→…→latent) + dynamics(latent→hidden→latent) 简化量级
        return (latent * hidden * 3 + hidden * hidden) / 1e6


# 全脑区域注册表
REGISTRY: List[RegionSpec] = [
    LanguageRegionSpec(),
    StateRegionSpec(),
    WaveEvolverSpec(),
    ConsciousnessRegionSpec(),
    HiddenProcessingSpec(),
    GatingRegionSpec(),
    VisualRegionSpec(),
    AuditoryRegionSpec(),
    WorldModelRegionSpec(),
]


# ══════════════════════════════════════════════════════════════
# 全脑配置
# ══════════════════════════════════════════════════════════════

@dataclass
class RegionConfig:
    """单个脑区配置"""
    region_id: str
    name: str
    params: Dict[str, int]
    estimated_params_m: float
    budget_allocation_pct: float  # 分配的预算占比


@dataclass
class WholeBrainConfig:
    """全脑配置"""
    regions: Dict[str, RegionConfig] = field(default_factory=dict)
    total_params_m: float = 0
    total_memory_gb: float = 0
    estimated_step_time_s: float = 0
    estimated_1000step_min: float = 0
    hardware_grade: str = ""
    fp16_enabled: bool = False
    batch_size: int = 1
    gradient_accumulation: int = 1
    approved: bool = False
    approval_reason: str = ""
    config_version: str = ""
    created_at: float = field(default_factory=time.time)

    def summary(self) -> str:
        lines = [f"全脑配置 v{self.config_version} (硬件等级:{self.hardware_grade})"]
        lines.append(f"总参数: {self.total_params_m:.1f}M | 显存: {self.total_memory_gb:.1f}GB | "
                     f"单步: {self.estimated_step_time_s:.2f}s | 1000步: {self.estimated_1000step_min:.0f}分钟")
        lines.append(f"FP16: {self.fp16_enabled} | Batch: {self.batch_size} | 梯度累积: {self.gradient_accumulation}")
        lines.append(f"批准: {'✅ 已自动批准' if self.approved else '❌ 未批准'} ({self.approval_reason})")
        lines.append("-" * 70)
        lines.append(f"{'区域':<30} {'参数(M)':<10} {'预算%':<8} {'配置'}")
        lines.append("-" * 70)
        for rid, rc in self.regions.items():
            config_str = ", ".join(f"{k}={v}" for k, v in rc.params.items())
            lines.append(f"{rc.name:<30} {rc.estimated_params_m:<10.2f} "
                         f"{rc.budget_allocation_pct:<8.1f} {config_str}")
        return "\n".join(lines)

    def to_yaml_dict(self) -> Dict[str, Any]:
        """转换为YAML配置字典"""
        result = {
            "meta": {
                "config_version": self.config_version,
                "created_at": self.created_at,
                "hardware_grade": self.hardware_grade,
                "approved": self.approved,
                "approval_reason": self.approval_reason,
                "total_params_m": self.total_params_m,
                "total_memory_gb": self.total_memory_gb,
                "estimated_step_time_s": self.estimated_step_time_s,
                "estimated_1000step_min": self.estimated_1000step_min,
            },
            "training": {
                "mixed_precision": "fp16" if self.fp16_enabled else "fp32",
                "batch_size": self.batch_size,
                "gradient_accumulation_steps": self.gradient_accumulation,
            },
            "regions": {},
        }
        for rid, rc in self.regions.items():
            result["regions"][rid] = {
                "name": rc.name,
                "params": rc.params,
                "estimated_params_m": rc.estimated_params_m,
                "budget_allocation_pct": rc.budget_allocation_pct,
            }
        return result


# ══════════════════════════════════════════════════════════════
# 全脑预算规划器
# ══════════════════════════════════════════════════════════════

class WholeBrainBudgetPlanner:
    """全脑预算规划器

    1. 根据硬件能力计算总算力/显存预算
    2. 按区域重要性分配预算
    3. 为每个区域在预算内搜索最优配置
    4. 验证总预算不超标
    """

    def __init__(self, profile: HardwareProfile):
        self.profile = profile
        self.total_budget_params_m = self._calculate_total_budget()

    def _calculate_total_budget(self) -> float:
        """计算总参数预算(M)

        基于显存和算力双重约束，取较小值。
        """
        # 显存约束: 每M参数约16MB(FP32训练)或10MB(FP16)
        fp16 = self.profile.fp16_supported
        bytes_per_param = 10 if fp16 else 16  # 权重+梯度+优化器+激活
        memory_budget = (self.profile.available_memory_gb * 1024) / bytes_per_param

        # 算力约束: 目标单步<5s
        # 当前12.8M参数单步2.4s，线性估算
        base_params = 12.8
        base_time = 2.4
        target_time = 5.0
        speedup = 1.5 if fp16 else 1.0
        compute_budget = base_params * (target_time / base_time) * speedup

        budget = min(memory_budget, compute_budget)
        logger.info("总预算: %.1fM参数 (显存约束:%.1fM, 算力约束:%.1fM)",
                    budget, memory_budget, compute_budget)
        return budget

    def allocate_budgets(self) -> Dict[str, float]:
        """按区域重要性分配预算"""
        total_weight = sum(r.importance_weight for r in REGISTRY)
        budgets = {}
        for region in REGISTRY:
            pct = region.importance_weight / total_weight
            budgets[region.region_id] = self.total_budget_params_m * pct
        return budgets

    def optimize_region(self, region: RegionSpec, budget_m: float) -> Dict[str, int]:
        """为单个区域在预算内搜索最优配置

        策略：优先增加层数（深度>宽度），在预算内最大化表达能力。
        """
        best_config = {}
        best_score = -1
        best_params = 0

        # 获取参数范围
        param_names = list(region.tunable_params.keys())
        if not param_names:
            return {}

        # 简化搜索：优先层数，然后维度
        # 生成候选配置
        candidates = self._generate_candidates(region)

        for config in candidates:
            params_m = region.estimate_params(config)
            if params_m > budget_m * 1.1:  # 允许10%超预算
                continue
            if params_m < region.current_params_m * 0.5:  # 不小于当前的50%
                continue

            # 表达能力评分：层数权重>维度权重
            score = self._expression_score(region, config)

            if score > best_score:
                best_score = score
                best_config = config
                best_params = params_m

        if not best_config:
            # 回退到当前配置
            best_config = {k: v["current"] for k, v in region.tunable_params.items()}
            best_params = region.current_params_m

        return best_config

    def _generate_candidates(self, region: RegionSpec) -> List[Dict[str, int]]:
        """生成候选配置（优先层数递增）"""
        candidates = []
        params = region.tunable_params

        # 找出层数类参数
        layer_params = [k for k in params if "layer" in k.lower() or "count" in k.lower()]
        dim_params = [k for k in params if k not in layer_params]

        if layer_params:
            layer_key = layer_params[0]
            layer_range = range(params[layer_key]["min"],
                               params[layer_key]["max"] + 1,
                               params[layer_key]["step"])
            for num_layers in layer_range:
                # 维度取中间值
                config = {layer_key: num_layers}
                for dk in dim_params:
                    dim_range = list(range(params[dk]["min"],
                                          params[dk]["max"] + 1,
                                          params[dk]["step"]))
                    config[dk] = dim_range[len(dim_range) // 2]  # 中间维度
                candidates.append(config.copy())

                # 同时尝试低维度高层数和高维度低层数
                for dk in dim_params:
                    dim_range = list(range(params[dk]["min"],
                                          params[dk]["max"] + 1,
                                          params[dk]["step"]))
                    config[dk] = dim_range[0]  # 最低维度
                    candidates.append(config.copy())
                    config[dk] = dim_range[-1]  # 最高维度
                    candidates.append(config.copy())
        else:
            # 没有层数参数，只调维度
            config = {}
            for dk in dim_params:
                dim_range = list(range(params[dk]["min"],
                                      params[dk]["max"] + 1,
                                      params[dk]["step"]))
                config[dk] = dim_range[len(dim_range) // 2]
            candidates.append(config)

        return candidates

    def _expression_score(self, region: RegionSpec, config: Dict[str, int]) -> float:
        """表达能力评分"""
        score = 1.0
        for key, value in config.items():
            spec = region.tunable_params.get(key, {})
            current = spec.get("current", value)
            ratio = value / current if current > 0 else 1.0
            if "layer" in key.lower() or "count" in key.lower():
                score *= (1.0 + (ratio - 1) * 0.7)  # 层数增益70%/倍
            else:
                score *= ratio ** 0.5  # 维度平方根增益
        return score

    def plan(self) -> WholeBrainConfig:
        """执行全脑配置规划"""
        budgets = self.allocate_budgets()

        regions = {}
        total_params = 0
        for region in REGISTRY:
            budget = budgets[region.region_id]
            config = self.optimize_region(region, budget)
            params_m = region.estimate_params(config)
            budget_pct = region.importance_weight * 100

            regions[region.region_id] = RegionConfig(
                region_id=region.region_id,
                name=region.name,
                params=config,
                estimated_params_m=params_m,
                budget_allocation_pct=budget_pct,
            )
            total_params += params_m
            logger.info("区域 %s: %.2fM参数 (预算%.1fM, 配置=%s)",
                       region.name, params_m, budget, config)

        # 计算总体指标
        fp16 = self.profile.fp16_supported
        memory_gb = self._estimate_memory(total_params, fp16)
        step_time = self._estimate_step_time(total_params, fp16)
        time_1000 = step_time * 1000 / 60

        # batch size根据硬件等级
        grade_configs = {
            "S": 8, "A": 4, "B": 2, "C": 1, "D": 1,
        }
        batch_size = grade_configs.get(self.profile.hardware_grade, 1)

        config = WholeBrainConfig(
            regions=regions,
            total_params_m=total_params,
            total_memory_gb=memory_gb,
            estimated_step_time_s=step_time,
            estimated_1000step_min=time_1000,
            hardware_grade=self.profile.hardware_grade,
            fp16_enabled=fp16,
            batch_size=batch_size,
            gradient_accumulation=max(1, 4 // batch_size),
            config_version=f"auto-{time.strftime('%Y%m%d-%H%M%S')}",
        )

        return config

    def _estimate_memory(self, params_m: float, fp16: bool) -> float:
        bytes_per_param = 2 if fp16 else 4
        weight_gb = params_m * 1e6 * bytes_per_param / 1024**3
        optimizer_gb = params_m * 1e6 * 8 / 1024**3
        grad_gb = weight_gb
        activation_gb = params_m * 1e6 * 0.03 * 4 / 1024**3
        system_gb = 2.0
        return weight_gb + optimizer_gb + grad_gb + activation_gb + system_gb

    def _estimate_step_time(self, params_m: float, fp16: bool) -> float:
        base_params = 12.8
        base_time = 2.4
        speedup = 1.5 if fp16 else 1.0
        return base_time * (params_m / base_params) / speedup


# ══════════════════════════════════════════════════════════════
# 自动批准与配置推送
# ══════════════════════════════════════════════════════════════

class ConfigApprover:
    """配置自动批准器

    验证配置是否满足约束，满足则自动批准。
    """

    def __init__(self, profile: HardwareProfile,
                 max_memory_pct: float = 0.85,
                 max_step_time: float = 6.0,
                 max_1000step_min: float = 100.0):
        self.profile = profile
        self.max_memory_pct = max_memory_pct
        self.max_step_time = max_step_time
        self.max_1000step_min = max_1000step_min

    def approve(self, config: WholeBrainConfig) -> Tuple[bool, str]:
        """验证并自动批准配置

        Returns:
            (是否批准, 原因)
        """
        checks = []

        # 1. 显存检查
        memory_pct = config.total_memory_gb / self.profile.total_memory_gb
        if memory_pct > self.max_memory_pct:
            checks.append((False, f"显存占用{memory_pct:.0%}超过上限{self.max_memory_pct:.0%}"))
        else:
            checks.append((True, f"显存占用{memory_pct:.0%}在安全范围"))

        # 2. 单步时间检查
        if config.estimated_step_time_s > self.max_step_time:
            checks.append((False, f"单步时间{config.estimated_step_time_s:.1f}s超过上限{self.max_step_time}s"))
        else:
            checks.append((True, f"单步时间{config.estimated_step_time_s:.1f}s在可接受范围"))

        # 3. 1000步时间检查
        if config.estimated_1000step_min > self.max_1000step_min:
            checks.append((False, f"1000步{config.estimated_1000step_min:.0f}分钟超过上限{self.max_1000step_min}分钟"))
        else:
            checks.append((True, f"1000步{config.estimated_1000step_min:.0f}分钟在可接受范围"))

        # 4. 参数量合理性检查（不超过当前的5倍）
        if config.total_params_m > 12.8 * 5:
            checks.append((False, f"参数{config.total_params_m:.1f}M超过当前5倍({12.8*5:.0f}M)"))
        else:
            checks.append((True, f"参数{config.total_params_m:.1f}M在合理范围"))

        # 5. 各区域预算分配检查
        for rid, rc in config.regions.items():
            if rc.estimated_params_m < 0.01:
                checks.append((False, f"区域{rc.name}参数过小"))
                break
        else:
            checks.append((True, "各区域参数合理"))

        # 汇总
        all_passed = all(c[0] for c in checks)
        reason = "; ".join(c[1] for c in checks)

        if all_passed:
            reason = "全部检查通过，自动批准。" + reason
        else:
            reason = "检查未通过，拒绝批准。" + reason

        config.approved = all_passed
        config.approval_reason = reason

        logger.info("配置批准结果: %s - %s", "✅通过" if all_passed else "❌拒绝", reason)
        return all_passed, reason


class ConfigPusher:
    """配置推送器

    将批准的配置写入YAML文件，并记录变更日志。
    """

    def __init__(self, config_dir: Optional[str] = None):
        self.config_dir = config_dir or os.path.join(_PROJECT_ROOT, "configs")
        # 路由优先（config_router）→ 失败回退旧路径（L8 降级，不 crash）
        self._config_yaml = self._resolve(
            "auto_scaling_config",
            os.path.join(self.config_dir, "auto_scaling_config.yaml"))
        self.log_file = self._resolve(
            "auto_scaling_changelog",
            os.path.join(self.config_dir, "auto_scaling_changelog.yaml"))

    @staticmethod
    def _resolve(config_name: str, fallback: str) -> str:
        """路由优先解析配置路径，路由不可用/目标缺失 → 回退旧路径（L8）"""
        path = None
        try:
            from common.L3_0_base.config.config_router import (
                get_config_path as _get_cfg)
            path = _get_cfg(config_name, required=False)
        except Exception as e:  # noqa: BLE001 — 路由不可用 → 回退旧路径（L8）
            logger.debug("_resolve 执行失败: %s", e)
            path = None
        return os.path.abspath(path) if path else os.path.abspath(fallback)

    def push(self, config: WholeBrainConfig, target_yaml: Optional[str] = None) -> str:
        """推送配置到YAML文件

        Args:
            config: 已批准的全脑配置
            target_yaml: 目标YAML文件路径，默认写入auto_scaling_config.yaml

        Returns:
            写入的文件路径
        """
        if not config.approved:
            raise ValueError("配置未批准，无法推送。请先调用ConfigApprover.approve()")

        if target_yaml is None:
            target_yaml = self._config_yaml

        # 写入配置
        yaml_dict = config.to_yaml_dict()
        with open(target_yaml, "w", encoding="utf-8") as f:
            yaml.dump(yaml_dict, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

        # 记录变更日志
        self._log_change(config, target_yaml)

        logger.info("配置已推送到: %s", target_yaml)
        return target_yaml

    def _log_change(self, config: WholeBrainConfig, target_yaml: str):
        """记录变更日志"""
        log_entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config_version": config.config_version,
            "hardware_grade": config.hardware_grade,
            "total_params_m": config.total_params_m,
            "total_memory_gb": config.total_memory_gb,
            "estimated_step_time_s": config.estimated_step_time_s,
            "target_file": target_yaml,
            "regions": {rid: {"params": rc.params, "params_m": rc.estimated_params_m}
                        for rid, rc in config.regions.items()},
        }

        # 读取现有日志
        history = []
        if os.path.exists(self.log_file):
            try:
                with open(self.log_file, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
                    history = data.get("history", [])
            except Exception as e:  # noqa: BLE001
                logger.warning("_log_change 执行失败: %s", e)
                history = []

        history.append(log_entry)

        # 只保留最近20条
        history = history[-20:]

        with open(self.log_file, "w", encoding="utf-8") as f:
            yaml.dump({"history": history}, f, allow_unicode=True, default_flow_style=False)


# ══════════════════════════════════════════════════════════════
# 一键接口
# ══════════════════════════════════════════════════════════════

def whole_brain_auto_configure(auto_approve: bool = True,
                               auto_push: bool = True,
                               target_yaml: Optional[str] = None) -> WholeBrainConfig:
    """一键全脑自适应配置

    流程：硬件探测 → 预算分配 → 多区域协同优化 → 自动批准 → 配置推送

    Args:
        auto_approve: 是否自动批准
        auto_push: 是否自动推送到YAML
        target_yaml: 目标YAML文件路径

    Returns:
        全脑配置（含批准状态）
    """
    logger.info("=" * 60)
    logger.info("全脑自适应配置开始")
    logger.info("=" * 60)

    # 1. 硬件探测
    profile = HardwareProfiler.profile()
    logger.info("硬件: %s", profile.summary())

    # 2. 预算规划（多区域协同优化）
    planner = WholeBrainBudgetPlanner(profile)
    config = planner.plan()
    logger.info("规划完成: 总参数%.1fM, 显存%.1fGB, 单步%.2fs",
                config.total_params_m, config.total_memory_gb, config.estimated_step_time_s)

    # 3. 自动批准
    if auto_approve:
        approver = ConfigApprover(profile)
        approved, reason = approver.approve(config)
        logger.info("批准结果: %s", reason)
    else:
        config.approved = False
        config.approval_reason = "手动批准模式，未自动批准"

    # 4. 配置推送
    if auto_push and config.approved:
        pusher = ConfigPusher()
        pushed_file = pusher.push(config, target_yaml)
        logger.info("配置已推送: %s", pushed_file)

    logger.info("=" * 60)
    logger.info("全脑自适应配置完成")
    logger.info("=" * 60)

    return config


# ══════════════════════════════════════════════════════════════
# 测试
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("=" * 70)
    print("P121-V2 全脑区域同步自适应 - 测试")
    print("=" * 70)

    # 一键全脑自适应
    config = whole_brain_auto_configure(auto_approve=True, auto_push=True)

    print()
    print(config.summary())

    print()
    print("=" * 70)
    print("各区域当前 vs 推荐配置对比")
    print("=" * 70)
    print(f"{'区域':<25} {'当前(M)':<10} {'推荐(M)':<10} {'增长':<8} {'配置变化'}")
    print("-" * 70)
    for region in REGISTRY:
        rc = config.regions.get(region.region_id)
        if rc:
            growth = (rc.estimated_params_m / region.current_params_m - 1) * 100
            changes = []
            for k, v in rc.params.items():
                current = region.tunable_params.get(k, {}).get("current", v)
                if v != current:
                    changes.append(f"{k}:{current}→{v}")
            change_str = ", ".join(changes) if changes else "无变化"
            print(f"{region.name:<25} {region.current_params_m:<10.2f} "
                  f"{rc.estimated_params_m:<10.2f} {growth:<+7.0f}% {change_str}")

    print()
    print("总参数: 当前12.8M → 推荐%.1fM (%.1f倍)" %
          (config.total_params_m, config.total_params_m / 12.8))
