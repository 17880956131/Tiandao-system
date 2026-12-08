# -*- coding: utf-8 -*-
"""
P121-V3 结构变化权重迁移器 (Weight Migration for Structure Changes)

解决硬件迁移时，自适应配置变化（层数/维度/词表）导致旧权重无法直接使用的问题。

策略：
1. 结构兼容部分 → 直接复制权重
2. 层数增加 → 旧层复制到前N层，新层Xavier初始化
3. 层数减少 → 保留前N层（丢弃后面的层）
4. 维度增加 → 旧权重零填充/投影到新维度
5. 维度减少 → 旧权重截断/SVD压缩到新维度
6. 词表变化 → 旧词保留，新词随机初始化

迁移后训练策略：
- 已迁移权重：学习率×0.5（保护已有知识）
- 新初始化权重：学习率×2.0（加速收敛）
- 前100步warmup

用法：
    from common.L4_0_engines.hardware.weight_migrator import WeightMigrator

    migrator = WeightMigrator(old_model, new_model, old_config, new_config)
    report = migrator.migrate()
    print(report.summary())
    # new_model现在包含迁移后的权重
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger("weight_migrator")


# ══════════════════════════════════════════════════════════════
# 迁移报告
# ══════════════════════════════════════════════════════════════

@dataclass
class MigrationItem:
    """单个权重的迁移记录"""
    param_name: str
    old_shape: Tuple[int, ...]
    new_shape: Tuple[int, ...]
    action: str  # copied / zero_padded / truncated / svd_compressed / reinitialized / skipped
    info_retained_pct: float  # 信息保留率0-100


@dataclass
class MigrationReport:
    """权重迁移报告"""
    items: List[MigrationItem] = field(default_factory=list)
    total_old_params: int = 0
    total_new_params: int = 0
    copied_params: int = 0
    reinitialized_params: int = 0
    avg_info_retained: float = 0.0
    migration_time_s: float = 0.0
    training_strategy: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "权重迁移报告",
            "=" * 60,
            f"旧模型参数: {self.total_old_params:,}",
            f"新模型参数: {self.total_new_params:,}",
            f"直接复制: {self.copied_params:,} ({self.copied_params/self.total_old_params*100:.1f}%)",
            f"重新初始化: {self.reinitialized_params:,} ({self.reinitialized_params/self.total_new_params*100:.1f}%)",
            f"平均信息保留率: {self.avg_info_retained:.1f}%",
            f"迁移耗时: {self.migration_time_s:.2f}s",
            "",
            "迁移后训练策略:",
            f"  已迁移层学习率: ×{self.training_strategy.get('pretrained_lr_scale', 0.5)}",
            f"  新层学习率: ×{self.training_strategy.get('new_layer_lr_scale', 2.0)}",
            f"  Warmup步数: {self.training_strategy.get('warmup_steps', 100)}",
            "",
            "各区域迁移详情:",
            "-" * 60,
        ]

        # 按区域汇总
        region_stats = {}
        for item in self.items:
            region = item.param_name.split('.')[0] if '.' in item.param_name else 'other'
            if region not in region_stats:
                region_stats[region] = {"copied": 0, "reinit": 0, "total": 0}
            region_stats[region]["total"] += 1
            if item.action == "copied":
                region_stats[region]["copied"] += 1
            else:
                region_stats[region]["reinit"] += 1

        for region, stats in region_stats.items():
            lines.append(f"  {region}: {stats['copied']}复制/{stats['reinit']}重初始化/{stats['total']}总计")

        lines.append("=" * 60)
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════
# 结构兼容性分析器
# ══════════════════════════════════════════════════════════════

class StructureCompatibilityAnalyzer:
    """结构兼容性分析器

    比较旧模型和新模型的结构，识别哪些权重可以直接迁移。
    """

    @staticmethod
    def analyze(old_model: nn.Module, new_model: nn.Module) -> Dict[str, Any]:
        """分析两个模型的结构兼容性

        Returns:
            {
                "compatible_params": [...],  # 形状完全相同的参数
                "shape_mismatch": [...],     # 形状不同的参数
                "only_in_old": [...],        # 只在旧模型中的参数
                "only_in_new": [...],        # 只在新模型中的参数
            }
        """
        old_state = old_model.state_dict()
        new_state = new_model.state_dict()

        old_keys = set(old_state.keys())
        new_keys = set(new_state.keys())

        compatible = []
        mismatch = []

        for key in old_keys & new_keys:
            old_shape = tuple(old_state[key].shape)
            new_shape = tuple(new_state[key].shape)
            if old_shape == new_shape:
                compatible.append((key, old_shape, new_shape))
            else:
                mismatch.append((key, old_shape, new_shape))

        only_old = sorted(old_keys - new_keys)
        only_new = sorted(new_keys - old_keys)

        result = {
            "compatible_params": compatible,
            "shape_mismatch": mismatch,
            "only_in_old": only_old,
            "only_in_new": only_new,
        }

        logger.info("结构分析: 兼容%d, 形状不匹配%d, 仅旧模型%d, 仅新模型%d",
                    len(compatible), len(mismatch), len(only_old), len(only_new))
        return result


# ══════════════════════════════════════════════════════════════
# 权重迁移器
# ══════════════════════════════════════════════════════════════

class WeightMigrator:
    """权重迁移器

    处理结构变化时的权重迁移，支持：
    - 相同形状：直接复制
    - 层数变化：按层索引匹配
    - 维度变化：零填充/截断/SVD压缩
    - 词表变化：旧词保留，新词初始化
    """

    def __init__(self, old_model: nn.Module, new_model: nn.Module,
                 old_config: Optional[Dict] = None,
                 new_config: Optional[Dict] = None):
        self.old_model = old_model
        self.new_model = new_model
        self.old_config = old_config or {}
        self.new_config = new_config or {}
        self.report = MigrationReport()
        self._new_param_groups = {"pretrained": [], "new": []}

    def migrate(self) -> MigrationReport:
        """执行权重迁移

        Returns:
            迁移报告
        """
        t0 = time.time()
        logger.info("开始权重迁移...")

        old_state = self.old_model.state_dict()
        new_state = self.new_model.state_dict()

        self.report.total_old_params = sum(p.numel() for p in old_state.values())
        self.report.total_new_params = sum(p.numel() for p in new_state.values())

        # 1. 结构兼容性分析
        analysis = StructureCompatibilityAnalyzer.analyze(self.old_model, self.new_model)

        # 2. 迁移兼容参数（直接复制）
        for key, old_shape, new_shape in analysis["compatible_params"]:
            self._copy_param(key, old_state[key], new_state, old_shape, new_shape)

        # 3. 迁移形状不匹配的参数
        for key, old_shape, new_shape in analysis["shape_mismatch"]:
            self._migrate_mismatch(key, old_state[key], new_state, old_shape, new_shape)

        # 4. 处理仅在新模型中的参数（新层/新维度）
        for key in analysis["only_in_new"]:
            self._init_new_param(key, new_state)

        # 5. 按层模式匹配（处理层数变化时的层重命名）
        self._migrate_by_layer_pattern(old_state, new_state)

        # 6. 加载迁移后的状态到新模型
        self.new_model.load_state_dict(new_state, strict=False)

        # 7. 计算统计
        self.report.migration_time_s = time.time() - t0
        if self.report.items:
            self.report.avg_info_retained = sum(i.info_retained_pct for i in self.report.items) / len(self.report.items)

        # 8. 设置训练策略
        self.report.training_strategy = {
            "pretrained_lr_scale": 0.5,
            "new_layer_lr_scale": 2.0,
            "warmup_steps": 100,
            "new_param_names": [i.param_name for i in self.report.items if i.action == "reinitialized"],
        }

        logger.info("权重迁移完成: 复制%.1f%%, 信息保留%.1f%%",
                    self.report.copied_params / self.report.total_old_params * 100,
                    self.report.avg_info_retained)

        return self.report

    def _copy_param(self, key: str, old_tensor: torch.Tensor,
                    new_state: Dict[str, torch.Tensor],
                    old_shape: Tuple, new_shape: Tuple):
        """直接复制权重"""
        new_state[key].copy_(old_tensor)
        self.report.copied_params += old_tensor.numel()
        self.report.items.append(MigrationItem(
            param_name=key, old_shape=old_shape, new_shape=new_shape,
            action="copied", info_retained_pct=100.0,
        ))
        self._new_param_groups["pretrained"].append(key)

    def _migrate_mismatch(self, key: str, old_tensor: torch.Tensor,
                          new_state: Dict[str, torch.Tensor],
                          old_shape: Tuple, new_shape: Tuple):
        """迁移形状不匹配的参数"""
        # 判断是维度增加还是减少
        if len(old_shape) == len(new_shape):
            # 维度变化（线性层权重/embedding）
            if all(o <= n for o, n in zip(old_shape, new_shape)):
                # 维度增加：零填充
                self._zero_pad(key, old_tensor, new_state, old_shape, new_shape)
            elif all(o >= n for o, n in zip(old_shape, new_shape)):
                # 维度减少：截断或SVD
                self._truncate_or_svd(key, old_tensor, new_state, old_shape, new_shape)
            else:
                # 混合变化：重新初始化
                self._reinit(key, new_state, old_shape, new_shape, "mixed_dim_change")
        else:
            # 维度数不同（可能是层结构变化），重新初始化
            self._reinit(key, new_state, old_shape, new_shape, "ndim_change")

    def _zero_pad(self, key: str, old_tensor: torch.Tensor,
                  new_state: Dict[str, torch.Tensor],
                  old_shape: Tuple, new_shape: Tuple):
        """零填充到新维度"""
        new_tensor = torch.zeros(new_shape, dtype=old_tensor.dtype, device=old_tensor.device)

        # 构建切片索引
        slices = tuple(slice(0, min(o, n)) for o, n in zip(old_shape, new_shape))
        new_tensor[slices] = old_tensor[slices]

        new_state[key].copy_(new_tensor)

        # 信息保留率 = 旧元素数/新元素数
        old_elements = old_tensor.numel()
        new_elements = new_tensor.numel()
        info_pct = old_elements / new_elements * 100

        self.report.copied_params += old_elements
        self.report.items.append(MigrationItem(
            param_name=key, old_shape=old_shape, new_shape=new_shape,
            action="zero_padded", info_retained_pct=info_pct,
        ))
        self._new_param_groups["pretrained"].append(key)
        logger.debug("零填充: %s %s→%s (保留%.1f%%)", key, old_shape, new_shape, info_pct)

    def _truncate_or_svd(self, key: str, old_tensor: torch.Tensor,
                         new_state: Dict[str, torch.Tensor],
                         old_shape: Tuple, new_shape: Tuple):
        """截断或SVD压缩到新维度"""
        # 对于2D权重矩阵，优先用SVD压缩
        if old_tensor.dim() == 2 and old_shape[0] > new_shape[0] and old_shape[1] > new_shape[1]:
            try:
                self._svd_compress(key, old_tensor, new_state, old_shape, new_shape)
                return
            except Exception as e:  # noqa: BLE001
                logger.debug("SVD压缩失败，使用截断: %s, %s", key, e)

        # 截断
        slices = tuple(slice(0, n) for n in new_shape)
        new_tensor = old_tensor[slices].clone()
        new_state[key].copy_(new_tensor)

        old_elements = old_tensor.numel()
        new_elements = new_tensor.numel()
        info_pct = new_elements / old_elements * 100

        self.report.copied_params += new_elements
        self.report.items.append(MigrationItem(
            param_name=key, old_shape=old_shape, new_shape=new_shape,
            action="truncated", info_retained_pct=info_pct,
        ))
        self._new_param_groups["pretrained"].append(key)

    def _svd_compress(self, key: str, old_tensor: torch.Tensor,
                      new_state: Dict[str, torch.Tensor],
                      old_shape: Tuple, new_shape: Tuple):
        """SVD压缩（仅2D矩阵）"""
        U, S, V = torch.linalg.svd(old_tensor.float(), full_matrices=False)

        # 取前k个奇异值
        k = min(new_shape[0], new_shape[1], len(S))
        U_k = U[:, :k]
        S_k = S[:k]
        V_k = V[:k, :]

        # 重建压缩后的矩阵
        compressed = (U_k * S_k.unsqueeze(0)) @ V_k
        compressed = compressed[:new_shape[0], :new_shape[1]]

        if old_tensor.dtype == torch.float16:
            compressed = compressed.half()

        new_state[key].copy_(compressed)

        info_pct = (k / len(S)) * 100
        self.report.copied_params += compressed.numel()
        self.report.items.append(MigrationItem(
            param_name=key, old_shape=old_shape, new_shape=new_shape,
            action="svd_compressed", info_retained_pct=info_pct,
        ))
        self._new_param_groups["pretrained"].append(key)
        logger.debug("SVD压缩: %s %s→%s (保留%.1f%%奇异值)", key, old_shape, new_shape, info_pct)

    def _reinit(self, key: str, new_state: Dict[str, torch.Tensor],
                old_shape: Tuple, new_shape: Tuple, reason: str):
        """重新初始化参数（Xavier）"""
        tensor = new_state[key]
        if tensor.dim() >= 2:
            nn.init.xavier_uniform_(tensor)
        else:
            nn.init.zeros_(tensor)

        self.report.reinitialized_params += tensor.numel()
        self.report.items.append(MigrationItem(
            param_name=key, old_shape=old_shape, new_shape=new_shape,
            action="reinitialized", info_retained_pct=0.0,
        ))
        self._new_param_groups["new"].append(key)
        logger.debug("重新初始化: %s %s→%s (%s)", key, old_shape, new_shape, reason)

    def _init_new_param(self, key: str, new_state: Dict[str, torch.Tensor]):
        """初始化仅在新模型中的参数（新增层）"""
        tensor = new_state[key]
        if tensor.dim() >= 2:
            nn.init.xavier_uniform_(tensor)
        else:
            nn.init.zeros_(tensor)

        self.report.reinitialized_params += tensor.numel()
        self.report.items.append(MigrationItem(
            param_name=key, old_shape=(), new_shape=tuple(tensor.shape),
            action="reinitialized", info_retained_pct=0.0,
        ))
        self._new_param_groups["new"].append(key)

    def _migrate_by_layer_pattern(self, old_state: Dict, new_state: Dict):
        """按层模式匹配迁移（处理层数变化）

        例如旧模型有encoder_layers.0-3，新模型有encoder_layers.0-7
        → 旧的0-3层复制到新的0-3层，新的4-7层重新初始化
        """
        # 查找层模式（如 encoder_layers.N. , layers.N. , transformer.N.）
        import re
        layer_pattern = re.compile(r'^(.+\.)(\d+)(\..+)$')

        old_layers = {}  # prefix -> {layer_num: {suffix: tensor}}
        for key, tensor in old_state.items():
            m = layer_pattern.match(key)
            if m:
                prefix, num, suffix = m.groups()
                if prefix not in old_layers:
                    old_layers[prefix] = {}
                if num not in old_layers[prefix]:
                    old_layers[prefix][num] = {}
                old_layers[prefix][num][suffix] = tensor

        new_layers = {}
        for key, tensor in new_state.items():
            m = layer_pattern.match(key)
            if m:
                prefix, num, suffix = m.groups()
                if prefix not in new_layers:
                    new_layers[prefix] = {}
                if num not in new_layers[prefix]:
                    new_layers[prefix][num] = {}
                new_layers[prefix][num][suffix] = key

        # 按层迁移
        for prefix, old_nums in old_layers.items():
            if prefix not in new_layers:
                continue
            new_nums = new_layers[prefix]
            max_old = max(int(n) for n in old_nums.keys())
            max_new = max(int(n) for n in new_nums.keys())

            if max_new > max_old:
                logger.info("层扩展: %s %d层→%d层", prefix.strip('.'), max_old + 1, max_new + 1)

            for old_num_str, old_suffixes in old_nums.items():
                old_num = int(old_num_str)
                if old_num_str not in new_nums:
                    continue
                for suffix, old_tensor in old_suffixes.items():
                    new_key = new_nums[old_num_str].get(suffix)
                    if new_key and new_key in new_state:
                        new_tensor = new_state[new_key]
                        if tuple(old_tensor.shape) == tuple(new_tensor.shape):
                            # 直接复制
                            if not any(i.param_name == new_key for i in self.report.items):
                                new_state[new_key].copy_(old_tensor)
                                self.report.copied_params += old_tensor.numel()
                                self.report.items.append(MigrationItem(
                                    param_name=new_key,
                                    old_shape=tuple(old_tensor.shape),
                                    new_shape=tuple(new_tensor.shape),
                                    action="copied", info_retained_pct=100.0,
                                ))
                                self._new_param_groups["pretrained"].append(new_key)

    def get_param_groups(self, optimizer_cls=torch.optim.AdamW,
                         base_lr: float = 1e-3) -> torch.optim.Optimizer:
        """根据迁移结果创建参数分组优化器

        已迁移的参数用低学习率，新初始化的参数用高学习率。
        """
        pretrained_params = []
        new_params = []

        for name, param in self.new_model.named_parameters():
            if not param.requires_grad:
                continue
            if name in self._new_param_groups["new"]:
                new_params.append(param)
            else:
                pretrained_params.append(param)

        optimizer = optimizer_cls([
            {"params": pretrained_params, "lr": base_lr * 0.5, "name": "pretrained"},
            {"params": new_params, "lr": base_lr * 2.0, "name": "new_layers"},
        ], lr=base_lr)

        logger.info("优化器分组: 已迁移%d个参数(0.5x LR), 新层%d个参数(2.0x LR)",
                    len(pretrained_params), len(new_params))
        return optimizer


# ══════════════════════════════════════════════════════════════
# 便捷接口：硬件迁移时的完整流程
# ══════════════════════════════════════════════════════════════

def migrate_on_hardware_change(old_model: nn.Module,
                               old_config: Dict,
                               new_config: Dict,
                               model_factory,
                               base_lr: float = 1e-3) -> Tuple[nn.Module, MigrationReport, torch.optim.Optimizer]:
    """硬件迁移时的完整权重迁移流程

    Args:
        old_model: 旧模型（已训练）
        old_config: 旧配置
        new_config: 新配置（自适应生成）
        model_factory: 模型工厂函数，接收config返回新模型实例
        base_lr: 基础学习率

    Returns:
        (新模型, 迁移报告, 优化器)
    """
    logger.info("=" * 60)
    logger.info("硬件迁移权重迁移流程")
    logger.info("=" * 60)

    # 1. 创建新模型
    logger.info("创建新模型 (配置: %s)", new_config.get("config_version", "unknown"))
    new_model = model_factory(new_config)

    # 2. 执行权重迁移
    migrator = WeightMigrator(old_model, new_model, old_config, new_config)
    report = migrator.migrate()

    # 3. 创建分组优化器
    optimizer = migrator.get_param_groups(base_lr=base_lr)

    logger.info("迁移完成: %s", report.summary())
    return new_model, report, optimizer


# ══════════════════════════════════════════════════════════════
# 测试
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("=" * 60)
    print("权重迁移器测试 - 模拟1层→4层结构变化")
    print("=" * 60)

    # 模拟旧模型（1层）
    class OldModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(2048, 128)
            self.encoder = nn.ModuleList([
                nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=512, batch_first=True)
                for _ in range(1)
            ])
            self.lm_head = nn.Linear(128, 2048)

    # 模拟新模型（4层，维度扩大到256）
    class NewModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(4096, 256)  # 词表和维度都扩大
            self.encoder = nn.ModuleList([
                nn.TransformerEncoderLayer(d_model=256, nhead=8, dim_feedforward=1024, batch_first=True)
                for _ in range(4)
            ])
            self.lm_head = nn.Linear(256, 4096)

    old_model = OldModel()
    new_model = NewModel()

    print(f"\n旧模型: {sum(p.numel() for p in old_model.parameters()):,} 参数")
    print(f"新模型: {sum(p.numel() for p in new_model.parameters()):,} 参数")

    # 执行迁移
    migrator = WeightMigrator(old_model, new_model)
    report = migrator.migrate()

    print()
    print(report.summary())

    # 测试前向传播
    print("\n前向传播测试:")
    x = torch.randint(0, 2048, (2, 16))
    with torch.no_grad():
        out = new_model.embedding(x)
        for layer in new_model.encoder:
            out = layer(out)
        logits = new_model.lm_head(out)
    print(f"  输入: {x.shape}")
    print(f"  输出: {logits.shape}")
    print("  ✅ 前向传播成功")

    # 测试优化器分组
    optimizer = migrator.get_param_groups(base_lr=1e-3)
    print(f"\n优化器参数组: {len(optimizer.param_groups)}")
    for group in optimizer.param_groups:
        print(f"  {group.get('name', 'unknown')}: lr={group['lr']}, params={len(group['params'])}")

    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
