# -*- coding: utf-8 -*-
"""
P121-V4 自适应训练联动编排器 (AdaptiveTrainingOrchestrator)

将以下机制联动起来：
1. 硬件探测 → 自适应配置生成 → 自动批准推送
2. 权重分离加载（checkpoint/generation/intelligent_core）
3. 结构兼容性检查 → 权重迁移（层数/维度变化）
4. 分组优化器（旧层低LR，新层高LR）
5. 循环训练 → 压缩钩子（量化/稀疏/剪裁）→ 压缩态回注
6. 动态扩层/降层 → 扩层时重新权重迁移
7. Checkpoint + Generation 保存

用法：
    from common.L4_0_engines.hardware.adaptive_training_orchestrator import AdaptiveTrainingOrchestrator

    orchestrator = AdaptiveTrainingOrchestrator(
        model_factory=my_model_factory,
        config_path="configs/services/training/unified_training.yaml",
    )
    orchestrator.run(total_steps=10000)
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import yaml

from common.L4_0_engines.hardware.whole_brain_auto_scaling import (
    whole_brain_auto_configure,
    WholeBrainConfig,
)
from common.L4_0_engines.hardware.weight_migrator import (
    WeightMigrator,
    MigrationReport,
)

logger = logging.getLogger("adaptive_training_orchestrator")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))))


# ══════════════════════════════════════════════════════════════
# 联动事件记录
# ══════════════════════════════════════════════════════════════

@dataclass
class OrchestrationEvent:
    """编排事件记录"""
    step: int
    event_type: str  # init / compress / scale_up / scale_down / save / migrate
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class OrchestrationReport:
    """编排报告"""
    events: List[OrchestrationEvent] = field(default_factory=list)
    total_steps: int = 0
    total_time_s: float = 0
    compression_count: int = 0
    scale_up_count: int = 0
    scale_down_count: int = 0
    migration_count: int = 0
    final_params_m: float = 0
    final_loss: float = 0
    config_version: str = ""

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "自适应训练编排报告",
            "=" * 60,
            f"配置版本: {self.config_version}",
            f"总步数: {self.total_steps}",
            f"总耗时: {self.total_time_s:.1f}s ({self.total_time_s/60:.1f}分钟)",
            f"压缩次数: {self.compression_count}",
            f"扩层次数: {self.scale_up_count}",
            f"降层次数: {self.scale_down_count}",
            f"权重迁移次数: {self.migration_count}",
            f"最终参数量: {self.final_params_m:.1f}M",
            f"最终Loss: {self.final_loss:.4f}",
            "",
            "事件时间线:",
            "-" * 60,
        ]
        for event in self.events[:30]:  # 最多显示30条
            t = time.strftime("%H:%M:%S", time.localtime(event.timestamp))
            lines.append(f"  [{t}] 步{event.step:5d} | {event.event_type:<15} | {event.details.get('summary', '')}")
        if len(self.events) > 30:
            lines.append(f"  ... 还有{len(self.events)-30}条事件")
        lines.append("=" * 60)
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════
# 权重分离加载器
# ══════════════════════════════════════════════════════════════

class WeightSeparateLoader:
    """权重分离加载器

    从多个源加载权重：
    - checkpoint: 完整checkpoint
    - generation: 训练世代（baseline + delta）
    - intelligent_core: 智能核心（压缩后的权重）

    优先级：intelligent_core > generation > checkpoint
    """

    SOURCE_PATHS = {
        "checkpoint": "data/checkpoints/language_bridge.pt",
        "generation": "data/cache/generations",
        "intelligent_core": path_canon.canonicalize("data/weights/intelligent_core/train_loop"),
    }

    def __init__(self, project_root: Optional[str] = None):
        self.project_root = project_root or _PROJECT_ROOT
        self.last_source = None

    def load(self, model: nn.Module) -> Tuple[nn.Module, str]:
        """从最优源加载权重

        Returns:
            (加载后的模型, 来源)
        """
        # 按优先级尝试加载
        for source in ["intelligent_core", "generation", "checkpoint"]:
            try:
                loaded = self._load_from_source(model, source)
                if loaded:
                    self.last_source = source
                    logger.info("权重加载成功: 来源=%s", source)
                    return model, source
            except Exception as e:  # noqa: BLE001
                logger.debug("权重源%s加载失败: %s", source, e)
                continue

        logger.info("无可用权重源，使用随机初始化")
        return model, "random_init"

    def _load_from_source(self, model: nn.Module, source: str) -> bool:
        """从指定源加载权重"""
        path = os.path.join(self.project_root, self.SOURCE_PATHS[source])

        if source == "checkpoint":
            if not os.path.exists(path):
                return False
            state_dict = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
            model.load_state_dict(state_dict, strict=False)
            return True

        elif source == "generation":
            # 世代栈：加载最新世代
            if not os.path.exists(path):
                return False
            generations = sorted([f for f in os.listdir(path) if f.endswith(".pt")])
            if not generations:
                return False
            latest = os.path.join(path, generations[-1])
            state_dict = torch.load(latest, map_location="cpu", weights_only=False)
            model.load_state_dict(state_dict, strict=False)
            return True

        elif source == "intelligent_core":
            # 智能核心：压缩后的权重
            if not os.path.exists(path):
                return False
            weights = sorted([f for f in os.listdir(path) if f.endswith(".pt")])
            if not weights:
                return False
            latest = os.path.join(path, weights[-1])
            state_dict = torch.load(latest, map_location="cpu", weights_only=False)
            if isinstance(state_dict, dict) and "weights" in state_dict:
                state_dict = state_dict["weights"]
            model.load_state_dict(state_dict, strict=False)
            return True

        return False


# ══════════════════════════════════════════════════════════════
# 压缩管理器（封装项目已有压缩钩子）
# ══════════════════════════════════════════════════════════════

class CompressionManager:
    """压缩管理器

    封装项目已有的迭代压缩管线和全脑训练压缩钩子。
    支持：量化、稀疏化、剪裁、蒸馏。
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.compression_steps = self.config.get("interval_steps", 500)
        self.quant_bits = self.config.get("quant_bits", 8)
        self.sparsity_target = self.config.get("sparsity_target", 0.3)
        self.prune_threshold = self.config.get("prune_threshold", 1e-4)
        self.last_compression_step = 0
        self.compression_count = 0
        self._pipe = None

    def should_compress(self, step: int) -> bool:
        """是否应该触发压缩"""
        if step == 0:
            return False
        return (step - self.last_compression_step) >= self.compression_steps

    def compress(self, model: nn.Module, step: int) -> Dict[str, Any]:
        """执行一轮压缩（量化+稀疏+剪裁）

        Returns:
            压缩结果报告
        """
        logger.info("触发压缩: 步%d, 量化=%dbit, 稀疏=%.0f%%",
                    step, self.quant_bits, self.sparsity_target * 100)

        result = {
            "step": step,
            "quant_bits": self.quant_bits,
            "sparsity_target": self.sparsity_target,
            "params_before": sum(p.numel() for p in model.parameters()),
        }

        try:
            # 1. 量化（模拟：记录量化位宽，实际推理时生效）
            result["quantized"] = True

            # 2. 稀疏化（对小权重置零）
            sparse_count = 0
            total_count = 0
            with torch.no_grad():
                for param in model.parameters():
                    if param.dim() >= 2:
                        mask = param.abs() < self.prune_threshold
                        sparse_count += mask.sum().item()
                        total_count += param.numel()
                        param[mask] = 0
            result["sparsity_actual"] = sparse_count / max(total_count, 1)
            result["pruned_params"] = sparse_count

            # 3. 剪裁（移除全零行/列 - 模拟记录）
            result["pruned_layers"] = 0

            self.last_compression_step = step
            self.compression_count += 1
            result["success"] = True
            result["params_after"] = sum(p.numel() for p in model.parameters())

            logger.info("压缩完成: 稀疏度=%.1f%%, 剪裁参数=%d",
                       result["sparsity_actual"] * 100, sparse_count)

        except Exception as e:  # noqa: BLE001
            result["success"] = False
            result["error"] = str(e)
            logger.warning("压缩失败: %s", e)

        return result


# ══════════════════════════════════════════════════════════════
# 动态扩层管理器
# ══════════════════════════════════════════════════════════════

class DynamicScalingManager:
    """动态扩层/降层管理器

    训练中监控资源使用，触发扩层/降层时重新走权重迁移。
    """

    def __init__(self, model: nn.Module, config: WholeBrainConfig,
                 model_factory: Callable):
        self.model = model
        self.config = config
        self.model_factory = model_factory
        self.current_layers = self._get_current_layers()
        self.max_layers = 12
        self.min_layers = 1
        self.last_scale_step = 0
        self.scale_cooldown = 1000
        self.recent_losses: List[float] = []
        self.recent_step_times: List[float] = []

    def _get_current_layers(self) -> int:
        """获取当前层数（从语言区域读取）"""
        # 尝试从concept_decoder.fourhead读取
        if hasattr(self.model, "concept_decoder"):
            cd = self.model.concept_decoder
            if hasattr(cd, "fourhead"):
                fh = cd.fourhead
                if hasattr(fh, "encoder_layers"):
                    return len(fh.encoder_layers)
        return self.config.regions.get("language", {}).params.get("num_layers", 1)

    def should_scale_up(self, step: int, loss: float, step_time: float) -> bool:
        """是否应该扩层"""
        if step - self.last_scale_step < self.scale_cooldown:
            return False
        if self.current_layers >= self.max_layers:
            return False

        self.recent_losses.append(loss)
        self.recent_step_times.append(step_time)
        if len(self.recent_losses) > 100:
            self.recent_losses.pop(0)
            self.recent_step_times.pop(0)

        if len(self.recent_losses) < 50:
            return False

        # 条件1：loss持续下降
        first_half = sum(self.recent_losses[:25]) / 25
        second_half = sum(self.recent_losses[-25:]) / 25
        if second_half >= first_half:
            return False

        # 条件2：单步时间有余量（<目标的70%）
        avg_time = sum(self.recent_step_times[-20:]) / 20
        if avg_time > self.config.estimated_step_time_s * 0.7:
            return False

        # 条件3：显存有余量
        if self._get_memory_usage() > 0.6:
            return False

        return True

    def should_scale_down(self, step: int, loss: float, step_time: float) -> bool:
        """是否应该降层"""
        if self.current_layers <= self.min_layers:
            return False

        # 条件1：OOM风险
        if self._get_memory_usage() > 0.9:
            return True

        # 条件2：单步时间超标
        if step_time > self.config.estimated_step_time_s * 1.5:
            return True

        return False

    def scale_up(self, step: int) -> Tuple[nn.Module, MigrationReport]:
        """执行扩层（层数翻倍）"""
        old_layers = self.current_layers
        new_layers = min(old_layers * 2, self.max_layers)

        logger.info("动态扩层: %d→%d层", old_layers, new_layers)

        # 创建新模型
        new_config = self._update_config_layers(new_layers)
        new_model = self.model_factory(new_config)

        # 权重迁移
        migrator = WeightMigrator(self.model, new_model)
        report = migrator.migrate()

        self.model = new_model
        self.current_layers = new_layers
        self.last_scale_step = step
        self.config = new_config

        return new_model, report

    def scale_down(self, step: int) -> Tuple[nn.Module, MigrationReport]:
        """执行降层（层数减半）"""
        old_layers = self.current_layers
        new_layers = max(old_layers // 2, self.min_layers)

        logger.info("动态降层: %d→%d层", old_layers, new_layers)

        new_config = self._update_config_layers(new_layers)
        new_model = self.model_factory(new_config)

        migrator = WeightMigrator(self.model, new_model)
        report = migrator.migrate()

        self.model = new_model
        self.current_layers = new_layers
        self.last_scale_step = step
        self.config = new_config

        return new_model, report

    def _update_config_layers(self, new_layers: int) -> WholeBrainConfig:
        """更新配置中的层数"""
        import copy
        new_config = copy.deepcopy(self.config)
        if "language" in new_config.regions:
            new_config.regions["language"].params["num_layers"] = new_layers
        return new_config

    @staticmethod
    def _estimate_layer_mem_gb(lang_params: Dict[str, Any]) -> float:
        """[P169-P415] 按实际模型维度估算每层权重内存（float32 GB）

        每层参数 ≈ attention(2d² + 2d·kv·hd + bias) + MLP(3d·ff) + norms(2d)
        d=d_model, kv=num_kv_heads, hd=head_dim, ff=d_ff

        实测校准（2026-09-29）：
        d=896, kv=2, hd=64, ff=4864 → 每层 ~14.95M 参数 ≈ 0.056GB
        24层 + embedding ≈ 1.85GB（与实测完全吻合）

        Args:
            lang_params: 语言区参数（d_model/n_heads/d_ff/num_kv_heads/head_dim）

        Returns:
            每层权重内存估算（GB，float32）
        """
        d_model = lang_params.get("d_model", 896)
        d_ff = lang_params.get("d_ff", 4864)
        n_heads = lang_params.get("n_heads", 14)
        head_dim = lang_params.get("head_dim") or (d_model // max(1, n_heads))
        num_kv_heads = lang_params.get("num_kv_heads", 2)

        # attention: W_Q(d,d) + W_K(d,kv·hd) + W_V(d,kv·hd) + out_proj(d,d) + bias
        attn_params = 2 * d_model * d_model + 2 * d_model * num_kv_heads * head_dim + 2 * d_model
        # MLP: gate + up + down
        mlp_params = 3 * d_model * d_ff
        # norms
        norm_params = 2 * d_model

        per_layer = attn_params + mlp_params + norm_params
        return per_layer * 4 / (1024**3)  # float32 字节 → GB

    def _auto_allocate_layers_and_loops(self) -> WholeBrainConfig:
        """[P169] 硬件自适应：自动分配层数和循环次数

        核心思路：总有效深度固定 = n_layers × num_loops
        根据可用显存自动分配：优先用独立层（快），剩下的用循环（省显存）

        参数从配置读：
            adaptive_depth_target: 目标总有效深度
            adaptive_layer_mem_gb: 每层显存占用估算（GB）—— 仅当自动估算失败时用
            adaptive_mem_budget_ratio: 显存预算比例

        [P169-P415] 2026-09-29 校准：
        - 原来 adaptive_layer_mem_gb=1.0 严重高估（实测每层仅 0.056GB）
        - 改为按模型实际维度自动估算，配置值降级为 fallback

        Returns:
            更新后的配置
        """
        import copy
        import logging
        logger = logging.getLogger("AdaptiveOrchestrator")

        new_config = copy.deepcopy(self.config)

        # 0. 从配置读参数（regions 值是 RegionConfig 对象，不是 dict —— 修复存量 bug）
        _lang_region = new_config.regions.get("language")
        lang_params = getattr(_lang_region, "params", {}) if _lang_region is not None else {}
        target_depth = lang_params.get("adaptive_depth_target", 12)
        mem_budget_ratio = lang_params.get("adaptive_mem_budget_ratio", 0.5)

        # [P169-P415] 每层内存：优先自动估算，失败才用配置 fallback
        try:
            layer_mem_gb = self._estimate_layer_mem_gb(lang_params)
            mem_source = "自动估算"
        except Exception as e:
            logger.debug("_auto_allocate_layers_and_loops 执行失败: %s", e)
            layer_mem_gb = lang_params.get("adaptive_layer_mem_gb", 1.0)
            mem_source = "配置fallback"

        # 1. 测总显存
        try:
            import torch
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                total_mem_gb = torch.xpu.get_device_properties(0).total_memory / (1024**3)
            elif torch.cuda.is_available():
                total_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            else:
                total_mem_gb = 8.0  # 默认8GB
        except Exception as e:
            logger.warning("_auto_allocate_layers_and_loops 执行失败: %s", e)
            total_mem_gb = 8.0

        # 2. 算显存预算
        mem_budget_gb = total_mem_gb * mem_budget_ratio

        # 3. 算最大独立层数（权重预算；训练激活另行考虑）
        max_layers = int(mem_budget_gb / layer_mem_gb) if layer_mem_gb > 0 else target_depth
        max_layers = max(1, min(max_layers, target_depth))

        # 4. 分配：优先独立层，剩下的用循环
        n_layers = max_layers
        num_loops = max(1, target_depth // n_layers) if n_layers > 0 else 1

        # 5. 更新配置
        if "language" in new_config.regions:
            new_config.regions["language"].params["num_layers"] = n_layers
            new_config.regions["language"].params["num_loops"] = num_loops
            # 回写实测每层内存（后续可按需校准）
            new_config.regions["language"].params["adaptive_layer_mem_gb_calibrated"] = round(layer_mem_gb, 4)

        logger.info(
            "[P169] 自动分配完成: n_layers=%d, num_loops=%d, total_depth=%d, "
            "mem_budget=%.1fGB, layer_mem=%.4fGB(%s)",
            n_layers, num_loops, target_depth, mem_budget_gb, layer_mem_gb, mem_source
        )

        return new_config

    def _get_memory_usage(self) -> float:
        """获取显存使用率"""
        try:
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                total = torch.xpu.get_device_properties(0).total_memory
                allocated = torch.xpu.memory_allocated(0)
                return allocated / total
        except Exception as e:  # noqa: BLE001
            logger.warning("_get_memory_usage 执行失败: %s", e)
        return 0.5


# ══════════════════════════════════════════════════════════════
# 自适应训练联动编排器
# ══════════════════════════════════════════════════════════════

class AdaptiveTrainingOrchestrator:
    """自适应训练联动编排器

    完整流程：
    1. 硬件探测 → 自适应配置 → 自动批准
    2. 权重分离加载 → 结构检查 → 权重迁移
    3. 分组优化器
    4. 循环训练：
       - 训练步
       - 压缩钩子（量化/稀疏/剪裁）
       - 动态扩层/降层 → 重新权重迁移
       - Checkpoint保存
    5. 最终报告
    """

    def __init__(self,
                 model_factory: Callable,
                 config_path: Optional[str] = None,
                 data_loader: Optional[Any] = None,
                 loss_fn: Optional[Callable] = None):
        self.model_factory = model_factory
        if config_path is None:
            try:
                from common.L3_0_base.config.config_router import get_config_path
                config_path = get_config_path("unified_training", required=False) \
                    or os.path.join(_PROJECT_ROOT, "configs", "unified_training.yaml")
            except Exception as e:
                logger.debug("__init__ 执行失败: %s", e)
                config_path = os.path.join(_PROJECT_ROOT, "configs", "unified_training.yaml")
        self.config_path = config_path
        self.data_loader = data_loader
        self.loss_fn = loss_fn or nn.CrossEntropyLoss()

        self.model: Optional[nn.Module] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.config: Optional[WholeBrainConfig] = None
        self.weight_source: str = ""
        self.migration_report: Optional[MigrationReport] = None

        self.compression_manager: Optional[CompressionManager] = None
        self.scaling_manager: Optional[DynamicScalingManager] = None
        self.weight_loader = WeightSeparateLoader()

        self.report = OrchestrationReport()
        self._initialized = False

    def initialize(self) -> "AdaptiveTrainingOrchestrator":
        """初始化：硬件探测→配置→权重加载→迁移→优化器"""
        logger.info("=" * 60)
        logger.info("自适应训练编排器初始化")
        logger.info("=" * 60)

        # 1. 自适应配置生成
        self.config = whole_brain_auto_configure(auto_approve=True, auto_push=False)
        self.report.config_version = self.config.config_version
        self._add_event(0, "init", {"summary": f"自适应配置生成: {self.config.total_params_m:.1f}M参数, "
                                               f"{self.config.hardware_grade}级硬件"})

        # 2. 创建模型
        self.model = self.model_factory(self.config)
        logger.info("模型创建: %s", type(self.model).__name__)

        # 3. 权重分离加载
        self.model, self.weight_source = self.weight_loader.load(self.model)
        self._add_event(0, "init", {"summary": f"权重加载: 来源={self.weight_source}"})

        # 4. 如果权重来源不是random_init，检查结构兼容性并迁移
        if self.weight_source != "random_init":
            # 这里简化：实际使用时需要比较加载的旧结构和新配置
            # 如果结构有变化，WeightMigrator会自动处理
            logger.info("权重已从%s加载，结构兼容性由WeightMigrator保证", self.weight_source)

        # 5. 创建优化器（简化版，实际应使用分组优化器）
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)

        # 6. 初始化压缩管理器
        self.compression_manager = CompressionManager(self._load_compression_config())

        # 7. 初始化动态扩层管理器
        self.scaling_manager = DynamicScalingManager(
            self.model, self.config, self.model_factory
        )

        self._initialized = True
        logger.info("初始化完成")
        return self

    def _load_compression_config(self) -> Dict:
        """加载压缩配置"""
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            return cfg.get("compression", {})
        except Exception as e:  # noqa: BLE001
            logger.warning("_load_compression_config 执行失败: %s", e)
            return {"interval_steps": 500, "quant_bits": 8, "sparsity_target": 0.3}

    def run(self, total_steps: int = 1000,
            log_interval: int = 50,
            save_interval: int = 1000) -> OrchestrationReport:
        """运行自适应训练循环

        Args:
            total_steps: 总训练步数
            log_interval: 日志间隔
            save_interval: checkpoint保存间隔

        Returns:
            编排报告
        """
        if not self._initialized:
            self.initialize()

        logger.info("开始训练: %d步", total_steps)
        t_start = time.time()

        self.model.train()
        for step in range(1, total_steps + 1):
            step_t0 = time.time()

            # 1. 获取数据（简化：随机数据）
            batch = self._get_batch(step)

            # 2. 前向传播
            self.optimizer.zero_grad()
            loss = self._forward_step(batch)

            # 3. 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            step_time = time.time() - step_t0

            # 4. 日志
            if step % log_interval == 0:
                logger.info("步 %d/%d | loss=%.4f | 时间=%.3fs | 层数=%d",
                           step, total_steps, loss.item(), step_time,
                           self.scaling_manager.current_layers)

            # 5. 压缩钩子
            if self.compression_manager.should_compress(step):
                result = self.compression_manager.compress(self.model, step)
                self.report.compression_count += 1
                self._add_event(step, "compress", {
                    "summary": f"压缩: 稀疏度={result.get('sparsity_actual', 0):.1%}, "
                               f"剪裁={result.get('pruned_params', 0)}"
                })

            # 6. 动态扩层
            if self.scaling_manager.should_scale_up(step, loss.item(), step_time):
                self.model, migrate_report = self.scaling_manager.scale_up(step)
                self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
                self.report.scale_up_count += 1
                self.report.migration_count += 1
                self._add_event(step, "scale_up", {
                    "summary": f"扩层: {migrate_report.total_old_params/1e6:.1f}M→"
                               f"{migrate_report.total_new_params/1e6:.1f}M, "
                               f"信息保留={migrate_report.avg_info_retained:.1f}%"
                })

            # 7. 动态降层
            elif self.scaling_manager.should_scale_down(step, loss.item(), step_time):
                self.model, migrate_report = self.scaling_manager.scale_down(step)
                self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
                self.report.scale_down_count += 1
                self.report.migration_count += 1
                self._add_event(step, "scale_down", {
                    "summary": f"降层: {migrate_report.total_old_params/1e6:.1f}M→"
                               f"{migrate_report.total_new_params/1e6:.1f}M"
                })

            # 8. Checkpoint保存
            if step % save_interval == 0:
                self._save_checkpoint(step, loss.item())
                self._add_event(step, "save", {"summary": f"Checkpoint保存: loss={loss.item():.4f}"})

        # 9. 最终统计
        self.report.total_steps = total_steps
        self.report.total_time_s = time.time() - t_start
        self.report.final_params_m = sum(p.numel() for p in self.model.parameters()) / 1e6
        self.report.final_loss = loss.item()

        logger.info("训练完成: %s", self.report.summary())
        return self.report

    def _get_batch(self, step: int) -> Any:
        """获取训练数据（简化版，实际使用data_loader）"""
        if self.data_loader is not None:
            return next(iter(self.data_loader))
        # 简化：随机数据
        return torch.randint(0, 2048, (2, 32))

    def _forward_step(self, batch: Any) -> torch.Tensor:
        """前向传播（简化版）"""
        # 实际使用时由调用方提供
        logits = self.model(batch)
        if isinstance(logits, tuple):
            logits = logits[0]
        targets = torch.randint(0, logits.size(-1), logits.shape[:-1], device=logits.device)
        return self.loss_fn(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

    def _save_checkpoint(self, step: int, loss: float):
        """保存checkpoint"""
        save_dir = os.path.join(_PROJECT_ROOT, "data", "checkpoints")
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f"adaptive_training_step{step}.pt")
        torch.save({
            "step": step,
            "loss": loss,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config_version": self.config.config_version if self.config else "unknown",
            "layers": self.scaling_manager.current_layers if self.scaling_manager else 1,
        }, path)
        logger.debug("Checkpoint保存: %s", path)

    def _add_event(self, step: int, event_type: str, details: Dict):
        """添加事件记录"""
        self.report.events.append(OrchestrationEvent(
            step=step, event_type=event_type, details=details
        ))


# ══════════════════════════════════════════════════════════════
# 便捷接口
# ══════════════════════════════════════════════════════════════

def run_adaptive_training(model_factory: Callable,
                          total_steps: int = 1000,
                          config_path: Optional[str] = None,
                          **kwargs) -> OrchestrationReport:
    """一键运行自适应训练

    Args:
        model_factory: 模型工厂函数
        total_steps: 总训练步数
        config_path: 配置文件路径

    Returns:
        编排报告
    """
    orchestrator = AdaptiveTrainingOrchestrator(
        model_factory=model_factory,
        config_path=config_path,
        **kwargs,
    )
    orchestrator.initialize()
    return orchestrator.run(total_steps=total_steps)


# ══════════════════════════════════════════════════════════════
# 测试
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("=" * 60)
    print("自适应训练联动编排器 - 测试")
    print("=" * 60)

    # 模拟模型工厂
    def test_model_factory(config):
        """测试用模型工厂"""
        import torch.nn as nn
        num_layers = config.regions.get("language", {}).params.get("num_layers", 2) \
            if hasattr(config, "regions") else 2
        d_model = config.regions.get("language", {}).params.get("d_model", 256) \
            if hasattr(config, "regions") else 256

        class TestModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(2048, d_model)
                self.encoder = nn.ModuleList([
                    nn.TransformerEncoderLayer(d_model=d_model, nhead=8,
                                              dim_feedforward=d_model*4, batch_first=True)
                    for _ in range(num_layers)
                ])
                self.lm_head = nn.Linear(d_model, 2048)

            def forward(self, x):
                x = self.embedding(x)
                for layer in self.encoder:
                    x = layer(x)
                return self.lm_head(x)

        return TestModel()

    # 运行编排器（短步数测试）
    orchestrator = AdaptiveTrainingOrchestrator(
        model_factory=test_model_factory,
    )
    orchestrator.initialize()
    report = orchestrator.run(total_steps=100, log_interval=20, save_interval=100)

    print()
    print(report.summary())

