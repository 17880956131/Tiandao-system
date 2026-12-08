# -*- coding: utf-8 -*-
"""
P121 自适应算力预算与扩层扩维机制

三层架构：
L1 HardwareProfiler  - 硬件能力探测
L2 ComputeBudgetPlanner - 算力预算计算，输出最优配置
L3 DynamicModelScaler - 运行时动态扩层/降层

用法：
    from common.L4_0_engines.hardware.auto_scaling import auto_configure

    # 自动探测硬件并生成最优配置
    config = auto_configure()
    print(config.recommended_layers, config.recommended_d_model)

    # 训练中动态调整
    scaler = DynamicModelScaler(model, config)
    scaler.on_step_end(step, loss, grad_norm, step_time)
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger("auto_scaling")


# ══════════════════════════════════════════════════════════════
# L1 硬件探测层
# ══════════════════════════════════════════════════════════════

@dataclass
class HardwareProfile:
    """硬件能力画像"""
    device_type: str = "unknown"  # xpu / cuda / cpu
    device_name: str = ""
    total_memory_gb: float = 0
    available_memory_gb: float = 0
    eu_count: int = 0  # 执行单元数（XPU）/ SM数（CUDA）
    fp16_supported: bool = False
    fp16_tflops: float = 0  # 估算FP16算力
    memory_bus_width: int = 0
    memory_bandwidth_gbs: float = 0
    hardware_grade: str = "D"  # S/A/B/C/D
    is_integrated: bool = False

    def summary(self) -> str:
        return (f"{self.device_name} | {self.total_memory_gb:.1f}GB | "
                f"{self.fp16_tflops:.1f}T FP16 | 等级{self.hardware_grade}")


class HardwareProfiler:
    """硬件能力探测器"""

    @staticmethod
    def profile() -> HardwareProfile:
        """探测当前硬件，返回能力画像"""
        profile = HardwareProfile()

        # 优先XPU
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            profile.device_type = "xpu"
            props = torch.xpu.get_device_properties(0)
            profile.device_name = props.name
            profile.total_memory_gb = props.total_memory / 1024**3
            profile.eu_count = getattr(props, "gpu_eu_count", 0)
            profile.fp16_supported = getattr(props, "has_fp16", False)
            profile.memory_bus_width = getattr(props, "memory_bus_width", 0)
            profile.is_integrated = getattr(props, "is_integrated_gpu", False)

            # 估算FP16算力：EU数 × 8 ALU × 2 FLOP × 2GHz × 2(FP16)
            clock_ghz = 2.0  # 保守估计
            profile.fp16_tflops = profile.eu_count * 8 * 2 * clock_ghz * 2 / 1000

            # 估算显存带宽：bus_width × data_rate / 8
            data_rate_gbps = 8.5  # LPDDR5X保守估计
            profile.memory_bandwidth_gbs = profile.memory_bus_width * data_rate_gbps / 8

            # 可用显存
            try:
                reserved = torch.xpu.memory_reserved(0) / 1024**3
                profile.available_memory_gb = profile.total_memory_gb - reserved - 2.0
            except Exception as e:  # noqa: BLE001
                logger.debug("profile 执行失败: %s", e)
                profile.available_memory_gb = profile.total_memory_gb - 2.0

        # CUDA
        elif torch.cuda.is_available():
            profile.device_type = "cuda"
            props = torch.cuda.get_device_properties(0)
            profile.device_name = props.name
            profile.total_memory_gb = props.total_memory / 1024**3
            profile.eu_count = props.multi_processor_count
            profile.fp16_supported = True
            # NVIDIA FP16算力估算（保守）
            profile.fp16_tflops = profile.eu_count * 128 * 2 * 1.5 / 1000
            profile.memory_bus_width = 256  # 保守
            profile.memory_bandwidth_gbs = 300  # 保守
            profile.is_integrated = False
            profile.available_memory_gb = profile.total_memory_gb - 1.0

        # CPU
        else:
            profile.device_type = "cpu"
            profile.device_name = "CPU"
            profile.total_memory_gb = 16.0  # 估算
            profile.available_memory_gb = 8.0
            profile.eu_count = 0
            profile.fp16_supported = False
            profile.fp16_tflops = 0.5
            profile.memory_bandwidth_gbs = 50

        # 硬件等级评定
        profile.hardware_grade = HardwareProfiler._grade(profile)

        logger.info("硬件探测完成: %s", profile.summary())
        return profile

    @staticmethod
    def _grade(p: HardwareProfile) -> str:
        """根据显存和算力评定等级"""
        if p.total_memory_gb >= 40 and p.fp16_tflops >= 100:
            return "S"
        if p.total_memory_gb >= 16 and p.fp16_tflops >= 20:
            return "A"
        if p.total_memory_gb >= 8 and p.fp16_tflops >= 5:
            return "B"
        if p.total_memory_gb >= 4 and p.fp16_tflops >= 2:
            return "C"
        return "D"


# ══════════════════════════════════════════════════════════════
# L2 算力预算计算层
# ══════════════════════════════════════════════════════════════

@dataclass
class ModelConfig:
    """模型配置建议"""
    num_layers: int = 1
    d_model: int = 512
    num_heads: int = 8
    vocab_size: int = 2048
    estimated_params_m: float = 0  # 估算全脑参数量(M)
    estimated_memory_gb: float = 0  # 估算显存占用
    estimated_step_time_s: float = 0  # 估算单步时间
    estimated_1000step_min: float = 0  # 估算1000步时间(分钟)
    expression_score: float = 1.0  # 表达能力评分
    hardware_grade: str = "D"
    fp16_enabled: bool = False
    gradient_accumulation: int = 1
    batch_size: int = 1

    def summary(self) -> str:
        return (f"{self.num_layers}层×{self.d_model}维×{self.num_heads}头 | "
                f"{self.estimated_params_m:.1f}M参数 | "
                f"{self.estimated_memory_gb:.1f}GB | "
                f"1000步={self.estimated_1000step_min:.0f}分钟 | "
                f"表达力={self.expression_score:.1f}x")


class ComputeBudgetPlanner:
    """算力预算规划器

    根据硬件能力计算最优的模型配置（层数×维度）。
    """

    # 各硬件等级的推荐配置
    GRADE_CONFIGS = {
        "S": {"num_layers": 12, "d_model": 1024, "num_heads": 16, "fp16": True, "batch_size": 8},
        "A": {"num_layers": 8, "d_model": 768, "num_heads": 12, "fp16": True, "batch_size": 4},
        "B": {"num_layers": 4, "d_model": 512, "num_heads": 8, "fp16": True, "batch_size": 2},
        "C": {"num_layers": 2, "d_model": 384, "num_heads": 6, "fp16": True, "batch_size": 1},
        "D": {"num_layers": 1, "d_model": 256, "num_heads": 4, "fp16": False, "batch_size": 1},
    }

    # 四头Transformer每层参数量（d_model=512时约7.4M）
    @staticmethod
    def _estimate_transformer_params(num_layers: int, d_model: int) -> float:
        """估算四头Transformer参数量(M)"""
        # 基础注意力: 4×d_model² (Q,K,V,I + out)
        # MLP: 2×d_model×4d_model = 8d_model²
        # 频率/概率编码: ~2d_model²
        # 总计每层约14d_model²
        per_layer = 14 * d_model * d_model
        total = num_layers * per_layer
        # embedding + lm_head
        total += 2048 * 128 + 2048 * d_model
        return total / 1e6

    @staticmethod
    def _estimate_total_params(transformer_params_m: float) -> float:
        """估算全脑总参数量(M) - 语言区域占74%"""
        other_regions_m = 3.3  # 其他区域固定约3.3M
        return transformer_params_m + other_regions_m

    @staticmethod
    def _estimate_memory(params_m: float, fp16: bool) -> float:
        """估算显存占用(GB)"""
        bytes_per_param = 2 if fp16 else 4
        weight_gb = params_m * 1e6 * bytes_per_param / 1024**3
        # Adam优化器: 2×权重大小
        optimizer_gb = params_m * 1e6 * 8 / 1024**3  # Adam始终FP32
        # 梯度: 与权重相同
        grad_gb = weight_gb
        # 激活值: 约参数的2%
        activation_gb = params_m * 1e6 * 0.02 * 4 / 1024**3
        # 系统预留
        system_gb = 2.0
        return weight_gb + optimizer_gb + grad_gb + activation_gb + system_gb

    @staticmethod
    def _estimate_step_time(params_m: float, fp16: bool) -> float:
        """估算单步训练时间(s)

        基于实测：12.8M参数，完整训练单步约2.4s
        计算量与参数量近似线性，FP16加速约1.5x
        """
        base_params = 12.8
        base_time = 2.4
        speedup = 1.5 if fp16 else 1.0
        return base_time * (params_m / base_params) / speedup

    @staticmethod
    def _expression_score(num_layers: int, d_model: int) -> float:
        """表达能力评分（相对1层512维）

        深度比宽度更重要：层数的非线性增益
        """
        depth_factor = 1.0 + (num_layers - 1) * 0.7  # 每层+70%
        width_factor = (d_model / 512) ** 0.5  # 维度平方根增益
        return depth_factor * width_factor

    @classmethod
    def plan(cls, profile: HardwareProfile,
             target_step_time: float = 5.0,
             target_1000step_min: float = 80.0) -> ModelConfig:
        """根据硬件画像计算最优配置

        Args:
            profile: 硬件画像
            target_step_time: 目标单步时间上限(s)
            target_1000step_min: 目标1000步时间上限(分钟)

        Returns:
            最优模型配置
        """
        # 从等级推荐配置开始
        grade_cfg = cls.GRADE_CONFIGS.get(profile.hardware_grade, cls.GRADE_CONFIGS["D"])

        best_config = None
        best_score = -1

        # 搜索空间：层数1-12，维度256-1024
        for num_layers in [1, 2, 3, 4, 6, 8, 12]:
            for d_model in [256, 384, 512, 768, 1024]:
                fp16 = profile.fp16_supported and grade_cfg["fp16"]

                # 估算参数
                transformer_params = cls._estimate_transformer_params(num_layers, d_model)
                total_params = cls._estimate_total_params(transformer_params)

                # 估算显存
                memory_gb = cls._estimate_memory(total_params, fp16)
                if memory_gb > profile.available_memory_gb * 0.9:
                    continue  # 显存不够

                # 估算时间
                step_time = cls._estimate_step_time(total_params, fp16)
                time_1000 = step_time * 1000 / 60

                if step_time > target_step_time or time_1000 > target_1000step_min:
                    continue  # 时间超标

                # 表达能力评分
                score = cls._expression_score(num_layers, d_model)

                if score > best_score:
                    best_score = score
                    num_heads = max(4, min(16, d_model // 32))
                    best_config = ModelConfig(
                        num_layers=num_layers,
                        d_model=d_model,
                        num_heads=num_heads,
                        vocab_size=2048,
                        estimated_params_m=total_params,
                        estimated_memory_gb=memory_gb,
                        estimated_step_time_s=step_time,
                        estimated_1000step_min=time_1000,
                        expression_score=score,
                        hardware_grade=profile.hardware_grade,
                        fp16_enabled=fp16,
                        gradient_accumulation=max(1, 4 // grade_cfg["batch_size"]),
                        batch_size=grade_cfg["batch_size"],
                    )

        if best_config is None:
            # 回退到最小配置
            best_config = ModelConfig(
                num_layers=1, d_model=256, num_heads=4,
                estimated_params_m=5.0, estimated_memory_gb=1.5,
                estimated_step_time_s=1.0, estimated_1000step_min=17,
                expression_score=0.5, hardware_grade=profile.hardware_grade,
            )

        logger.info("预算规划完成: %s", best_config.summary())
        return best_config


# ══════════════════════════════════════════════════════════════
# L3 动态扩层降层
# ══════════════════════════════════════════════════════════════

@dataclass
class ScalingEvent:
    """扩层/降层事件记录"""
    step: int
    action: str  # scale_up / scale_down
    from_layers: int
    to_layers: int
    reason: str
    timestamp: float = field(default_factory=time.time)


class DynamicModelScaler:
    """动态模型缩放器

    训练中监控资源使用，自动扩层或降层。
    """

    def __init__(self, model: torch.nn.Module, config: ModelConfig,
                 target_step_time: float = 5.0,
                 memory_threshold: float = 0.6,
                 stable_steps: int = 100):
        self.model = model
        self.config = config
        self.target_step_time = target_step_time
        self.memory_threshold = memory_threshold
        self.stable_steps = stable_steps

        self.current_layers = config.num_layers
        self.events: List[ScalingEvent] = []
        self.recent_losses: List[float] = []
        self.recent_step_times: List[float] = []
        self.recent_grad_norms: List[float] = []
        self.last_scale_step = 0
        self.scale_cooldown = 200  # 扩层后冷却步数

    def on_step_end(self, step: int, loss: float, grad_norm: float,
                    step_time: float) -> Optional[ScalingEvent]:
        """每步结束时调用，判断是否需要扩层/降层

        Returns:
            如果发生缩放，返回ScalingEvent；否则返回None
        """
        self.recent_losses.append(loss)
        self.recent_step_times.append(step_time)
        self.recent_grad_norms.append(grad_norm)

        # 保持最近100步的记录
        if len(self.recent_losses) > 100:
            self.recent_losses.pop(0)
            self.recent_step_times.pop(0)
            self.recent_grad_norms.pop(0)

        # 冷却期不缩放
        if step - self.last_scale_step < self.scale_cooldown:
            return None

        # 检查是否需要降层（紧急情况）
        if self._should_scale_down():
            return self._scale_down(step, "资源不足或训练不稳定")

        # 检查是否可以扩层
        if self._should_scale_up():
            return self._scale_up(step, "资源充裕且训练稳定")

        return None

    def _should_scale_up(self) -> bool:
        """判断是否可以扩层"""
        if len(self.recent_losses) < self.stable_steps:
            return False

        # 1. 显存使用率 < 60%
        memory_usage = self._get_memory_usage()
        if memory_usage > self.memory_threshold:
            return False

        # 2. 平均单步时间 < 目标的70%
        avg_step_time = sum(self.recent_step_times[-50:]) / len(self.recent_step_times[-50:])
        if avg_step_time > self.target_step_time * 0.7:
            return False

        # 3. loss持续下降（最近50步比前50步低）
        if len(self.recent_losses) >= 100:
            first_half = sum(self.recent_losses[:50]) / 50
            second_half = sum(self.recent_losses[-50:]) / 50
            if second_half >= first_half:
                return False  # loss没下降

        # 4. 梯度范数合理（0.1-10之间）
        avg_grad = sum(self.recent_grad_norms[-20:]) / len(self.recent_grad_norms[-20:])
        if avg_grad < 0.01 or avg_grad > 50:
            return False

        # 5. 当前层数未达上限
        if self.current_layers >= 12:
            return False

        return True

    def _should_scale_down(self) -> bool:
        """判断是否需要降层"""
        # 1. OOM风险（显存>90%）
        if self._get_memory_usage() > 0.9:
            return True

        # 2. 单步时间超标150%
        if self.recent_step_times:
            avg_time = sum(self.recent_step_times[-10:]) / len(self.recent_step_times[-10:])
            if avg_time > self.target_step_time * 1.5:
                return True

        # 3. 连续50步loss不下降
        if len(self.recent_losses) >= 50:
            first = sum(self.recent_losses[-50:-25]) / 25
            second = sum(self.recent_losses[-25:]) / 25
            if second > first * 1.05:  # loss上升5%以上
                return True

        return False

    def _scale_up(self, step: int, reason: str) -> ScalingEvent:
        """执行扩层"""
        old_layers = self.current_layers
        new_layers = min(old_layers * 2, 12)  # 翻倍，最多12层
        self.current_layers = new_layers
        self.last_scale_step = step

        event = ScalingEvent(
            step=step, action="scale_up",
            from_layers=old_layers, to_layers=new_layers,
            reason=reason,
        )
        self.events.append(event)
        logger.warning("动态扩层: %d→%d层, 原因: %s", old_layers, new_layers, reason)
        return event

    def _scale_down(self, step: int, reason: str) -> ScalingEvent:
        """执行降层"""
        old_layers = self.current_layers
        new_layers = max(1, old_layers // 2)  # 减半，最少1层
        self.current_layers = new_layers
        self.last_scale_step = step

        event = ScalingEvent(
            step=step, action="scale_down",
            from_layers=old_layers, to_layers=new_layers,
            reason=reason,
        )
        self.events.append(event)
        logger.warning("动态降层: %d→%d层, 原因: %s", old_layers, new_layers, reason)
        return event

    def _get_memory_usage(self) -> float:
        """获取当前显存使用率"""
        try:
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                total = torch.xpu.get_device_properties(0).total_memory
                allocated = torch.xpu.memory_allocated(0)
                return allocated / total
            elif torch.cuda.is_available():
                total = torch.cuda.get_device_properties(0).total_memory
                allocated = torch.cuda.memory_allocated(0)
                return allocated / total
        except Exception as e:  # noqa: BLE001
            logger.warning("_get_memory_usage 执行失败: %s", e)
        return 0.5

    def get_events(self) -> List[ScalingEvent]:
        """获取所有缩放事件"""
        return self.events


# ══════════════════════════════════════════════════════════════
# 便捷接口
# ══════════════════════════════════════════════════════════════

def auto_configure(target_step_time: float = 5.0,
                   target_1000step_min: float = 80.0) -> Tuple[HardwareProfile, ModelConfig]:
    """一键自动配置：探测硬件 → 计算预算 → 返回最优配置

    Args:
        target_step_time: 目标单步时间上限(s)
        target_1000step_min: 目标1000步时间上限(分钟)

    Returns:
        (硬件画像, 模型配置)
    """
    profile = HardwareProfiler.profile()
    config = ComputeBudgetPlanner.plan(profile, target_step_time, target_1000step_min)
    return profile, config


def apply_config_to_yaml(config: ModelConfig, yaml_path: str):
    """将推荐配置写入YAML配置文件"""
    import yaml
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if "four_head" not in cfg:
        cfg["four_head"] = {}
    cfg["four_head"]["num_layers"] = config.num_layers
    cfg["four_head"]["d_model"] = config.d_model
    cfg["four_head"]["num_heads"] = config.num_heads

    if "training" not in cfg:
        cfg["training"] = {}
    cfg["training"]["mixed_precision"] = "fp16" if config.fp16_enabled else "fp32"
    cfg["training"]["batch_size"] = config.batch_size
    cfg["training"]["gradient_accumulation_steps"] = config.gradient_accumulation

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False)

    logger.info("配置已写入 %s: %s", yaml_path, config.summary())


# ══════════════════════════════════════════════════════════════
# 测试
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("=" * 70)
    print("P121 自适应算力预算与扩层扩维机制 - 测试")
    print("=" * 70)

    # 自动配置
    profile, config = auto_configure()

    print(f"\n硬件画像:")
    print(f"  设备: {profile.device_name}")
    print(f"  类型: {profile.device_type}")
    print(f"  显存: {profile.total_memory_gb:.1f}GB (可用{profile.available_memory_gb:.1f}GB)")
    print(f"  EU数: {profile.eu_count}")
    print(f"  FP16算力: {profile.fp16_tflops:.1f} TFLOPS")
    print(f"  显存带宽: {profile.memory_bandwidth_gbs:.1f} GB/s")
    print(f"  硬件等级: {profile.hardware_grade}级")
    print(f"  集成显卡: {profile.is_integrated}")

    print(f"\n推荐配置:")
    print(f"  层数: {config.num_layers}")
    print(f"  维度: {config.d_model}")
    print(f"  头数: {config.num_heads}")
    print(f"  估算参数: {config.estimated_params_m:.1f}M")
    print(f"  估算显存: {config.estimated_memory_gb:.1f}GB")
    print(f"  估算单步: {config.estimated_step_time_s:.2f}s")
    print(f"  估算1000步: {config.estimated_1000step_min:.0f}分钟")
    print(f"  表达能力: {config.expression_score:.1f}x (相对1层512维)")
    print(f"  FP16: {config.fp16_enabled}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  梯度累积: {config.gradient_accumulation}")

    # 各等级配置对比
    print(f"\n各硬件等级推荐配置:")
    print(f"{'等级':<6} {'层数':<6} {'维度':<8} {'头数':<6} {'FP16':<6} {'Batch':<6}")
    print("-" * 45)
    for grade, cfg in ComputeBudgetPlanner.GRADE_CONFIGS.items():
        print(f"{grade:<6} {cfg['num_layers']:<6} {cfg['d_model']:<8} "
              f"{cfg['num_heads']:<6} {str(cfg['fp16']):<6} {cfg['batch_size']:<6}")

    print(f"\n{'='*70}")
    print("测试完成！")
    print(f"{'='*70}")
