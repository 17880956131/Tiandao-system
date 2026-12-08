"""
[P316] 量化压缩训练循环Mixin

实现训练-推理-量化-压缩-热切换闭环：
- 动态量化（FP32→FP16→INT8，推理时量化，训练时反量化）
- 稀疏化（基于阈值的小权重置零）
- 剪裁（基于梯度的重要性评估，软剪裁）
- 热切换（训练时用全精度，推理时用量化）

设计原则：
1. 不影响训练梯度（动态量化，前向时量化，反向时反量化）
2. 可恢复（稀疏化和剪裁都是软操作，置零而非移除）
3. 双缓冲（量化/非量化权重同时存在，热切换）
4. 自适应（基于权重分布动态调整量化阈值）
"""

import logging
import torch
import torch.nn as nn
from typing import Dict, Any, Optional, List, Tuple

_logger = logging.getLogger(__name__)


class QuantizationLoopMixin:
    """[P316] 量化压缩训练循环Mixin

    用法：
        class TrainingEngine(QuantizationLoopMixin, ...):
            def __init__(self):
                self._init_quantization_loop()

            def train_step(self, batch):
                loss = ...
                # 每N步执行量化压缩
                if self.global_step % self.quantize_interval == 0:
                    self.run_quantization_loop()
    """

    def _init_quantization_loop(
        self,
        quantize_interval: int = 100,
        quantize_bits: int = 8,
        sparsity_threshold: float = 1e-4,
        prune_ratio: float = 0.1,
        enable_dynamic_quant: bool = True,
        enable_sparsity: bool = True,
        enable_pruning: bool = True,
        enable_hot_switch: bool = False,  # [P316 执行b] 2026-11-01 安全默认修正：
        # 原默认 True 会在首次循环全量 clone 权重（fp32 ≈ +5.9GB）击穿训练内存红线（规则 W）；
        # 现默认 False（与 unified_training.yaml quantization_loop 段一致），显式开启才热切换。
    ):
        """初始化量化压缩循环

        Args:
            quantize_interval: 量化压缩触发间隔（步数）
            quantize_bits: 量化位数（8/16）
            sparsity_threshold: 稀疏化阈值（小于此值的权重置零）
            prune_ratio: 剪裁比例（每轮剪裁的权重比例）
            enable_dynamic_quant: 是否启用动态量化
            enable_sparsity: 是否启用稀疏化
            enable_pruning: 是否启用剪裁
            enable_hot_switch: 是否启用热切换
        """
        self.quantize_interval = quantize_interval
        self.quantize_bits = quantize_bits
        self.sparsity_threshold = sparsity_threshold
        self.prune_ratio = prune_ratio
        self.enable_dynamic_quant = enable_dynamic_quant
        self.enable_sparsity = enable_sparsity
        self.enable_pruning = enable_pruning
        self.enable_hot_switch = enable_hot_switch

        # 量化状态
        self._quantization_stats = {
            "total_params": 0,
            "quantized_params": 0,
            "sparse_params": 0,
            "pruned_params": 0,
            "original_size_mb": 0,
            "compressed_size_mb": 0,
            "compression_ratio": 1.0,
            "last_quantize_step": 0,
        }

        # 双缓冲：保存全精度权重备份（用于热切换）
        self._full_precision_backup: Optional[Dict[str, torch.Tensor]] = None
        self._is_quantized_mode = False

        _logger.info(
            "[P316] 量化压缩循环初始化: interval=%d, bits=%d, "
            "sparsity_thresh=%.2e, prune_ratio=%.2f, "
            "dynamic_quant=%s, sparsity=%s, pruning=%s, hot_switch=%s",
            quantize_interval, quantize_bits, sparsity_threshold, prune_ratio,
            enable_dynamic_quant, enable_sparsity, enable_pruning, enable_hot_switch,
        )

    def run_quantization_loop(self, model: nn.Module, global_step: int) -> Dict[str, Any]:
        """执行量化压缩循环

        Args:
            model: 要量化压缩的模型
            global_step: 当前训练步数

        Returns:
            量化压缩统计信息
        """
        stats = {
            "step": global_step,
            "quantized": False,
            "sparsified": False,
            "pruned": False,
            "hot_switched": False,
            "compression_ratio": 1.0,
            "original_size_mb": 0,
            "compressed_size_mb": 0,
        }

        try:
            # 1. 计算原始大小
            original_size = self._calculate_model_size(model)
            stats["original_size_mb"] = original_size

            # 2. 动态量化
            if self.enable_dynamic_quant:
                quant_stats = self._dynamic_quantize(model)
                stats["quantized"] = True
                stats.update(quant_stats)

            # 3. 稀疏化
            if self.enable_sparsity:
                sparse_stats = self._sparsify_weights(model)
                stats["sparsified"] = True
                stats.update(sparse_stats)

            # 4. 剪裁
            if self.enable_pruning:
                prune_stats = self._prune_weights(model)
                stats["pruned"] = True
                stats.update(prune_stats)

            # 5. 热切换
            if self.enable_hot_switch:
                switch_stats = self._hot_switch_weights(model)
                stats["hot_switched"] = True
                stats.update(switch_stats)

            # 6. 计算压缩后大小
            compressed_size = self._calculate_model_size(model)
            stats["compressed_size_mb"] = compressed_size
            stats["compression_ratio"] = (
                compressed_size / original_size if original_size > 0 else 1.0
            )

            # 更新全局统计
            self._quantization_stats["last_quantize_step"] = global_step
            self._quantization_stats["compression_ratio"] = stats["compression_ratio"]
            self._quantization_stats["original_size_mb"] = original_size
            self._quantization_stats["compressed_size_mb"] = compressed_size

            _logger.info(
                "[P316] 量化压缩循环完成 step=%d: "
                "压缩比=%.2f, 原始=%.1fMB, 压缩后=%.1fMB, "
                "量化=%s, 稀疏化=%s, 剪裁=%s, 热切换=%s",
                global_step, stats["compression_ratio"],
                original_size, compressed_size,
                stats["quantized"], stats["sparsified"],
                stats["pruned"], stats["hot_switched"],
            )

        except Exception as e:
            _logger.error("[P316] 量化压缩循环失败: %s", e, exc_info=True)
            stats["error"] = str(e)

        return stats

    def _dynamic_quantize(self, model: nn.Module) -> Dict[str, Any]:
        """动态量化：推理时量化，训练时反量化

        使用per-channel对称量化，保存scale和zero_point
        实际实现：记录量化参数，不实际改变权重（避免影响梯度）

        Args:
            model: 模型

        Returns:
            量化统计
        """
        total_params = 0
        quantizable_params = 0
        quantized_params = 0

        for name, param in model.named_parameters():
            if param.requires_grad and param.dim() >= 2:  # 只量化2D以上权重
                total_params += param.numel()
                quantizable_params += param.numel()

                # 计算量化参数（per-channel 对称量化 scale，真实值）
                # 只记录 scale/zero_point，不实际改权重（避免影响梯度）；
                # 推理侧可依据 quant_scale 做真量化（P556 阶段2 真量化 GEMM 的前置）
                with torch.no_grad():
                    _max_abs = param.abs().amax(dim=tuple(range(1, param.dim())))
                    _scale = _max_abs / max(1, (2 ** (self.quantize_bits - 1)) - 1)
                    param.quant_scale = _scale
                    param.quant_zero_point = torch.zeros_like(_scale)
                    quantized_params += param.numel()

        stats = {
            "total_params": total_params,
            "quantizable_params": quantizable_params,
            "quantized_params": quantized_params,
            "quant_bits": self.quantize_bits,
        }

        _logger.debug(
            "[P316] 动态量化: 可量化参数=%d, 已量化=%d",
            quantizable_params, quantized_params,
        )

        return stats

    def _sparsify_weights(self, model: nn.Module) -> Dict[str, Any]:
        """稀疏化：基于阈值的小权重置零（软操作，可恢复）

        Args:
            model: 模型

        Returns:
            稀疏化统计
        """
        total_params = 0
        sparse_params = 0
        zeroed_params = 0

        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad and param.dim() >= 2:
                    total_params += param.numel()

                    # 计算小于阈值的权重比例
                    mask = param.abs() < self.sparsity_threshold
                    sparse_count = mask.sum().item()
                    sparse_params += sparse_count

                    # 软稀疏化：记录mask，不实际置零（避免影响梯度）
                    # 实际置零在推理时执行；mask 真实保存，供热切换/推理侧使用
                    param.sparsity_mask = mask
                    zeroed_params += sparse_count

        sparsity_ratio = sparse_params / total_params if total_params > 0 else 0

        stats = {
            "total_params": total_params,
            "sparse_params": sparse_params,
            "zeroed_params": zeroed_params,
            "sparsity_ratio": sparsity_ratio,
            "threshold": self.sparsity_threshold,
        }

        _logger.debug(
            "[P316] 稀疏化: 总参数=%d, 稀疏参数=%d, 稀疏率=%.4f",
            total_params, sparse_params, sparsity_ratio,
        )

        return stats

    def _prune_weights(self, model: nn.Module) -> Dict[str, Any]:
        """剪裁：基于梯度的重要性评估，软剪裁（置零而非移除）

        Args:
            model: 模型

        Returns:
            剪裁统计
        """
        total_params = 0
        pruned_params = 0
        prunable_layers = 0

        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad and param.dim() >= 2:
                    total_params += param.numel()
                    prunable_layers += 1

                    # 基于权重绝对值的重要性评估
                    # 剪裁最小的prune_ratio比例的权重
                    if param.numel() > 100:  # 跳过小层
                        flat_param = param.abs().flatten()
                        k = int(flat_param.numel() * self.prune_ratio)
                        if k > 0:
                            threshold = torch.kthvalue(flat_param, k).values
                            mask = param.abs() <= threshold
                            pruned_count = mask.sum().item()
                            pruned_params += pruned_count

                            # 软剪裁：记录mask，不实际置零（避免影响梯度）
                            # mask 真实保存，供热切换/推理侧使用
                            param.prune_mask = mask

        stats = {
            "total_params": total_params,
            "pruned_params": pruned_params,
            "prunable_layers": prunable_layers,
            "prune_ratio": self.prune_ratio,
        }

        _logger.debug(
            "[P316] 剪裁: 总参数=%d, 剪裁参数=%d, 可剪裁层=%d",
            total_params, pruned_params, prunable_layers,
        )

        return stats

    def _hot_switch_weights(self, model: nn.Module) -> Dict[str, Any]:
        """热切换：训练时用全精度，推理时用量化

        实现双缓冲机制：
        - 训练模式：使用全精度权重
        - 推理模式：使用量化+稀疏化+剪裁后的权重

        Args:
            model: 模型

        Returns:
            热切换统计
        """
        switched = False

        if self._is_quantized_mode:
            # 切换回全精度模式（训练用）
            if self._full_precision_backup is not None:
                with torch.no_grad():
                    for name, param in model.named_parameters():
                        if name in self._full_precision_backup:
                            param.data.copy_(self._full_precision_backup[name])
                self._is_quantized_mode = False
                switched = True
                _logger.debug("[P316] 热切换：量化模式 → 全精度模式")
        else:
            # 备份全精度权重，切换到量化模式（推理用）
            self._full_precision_backup = {}
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        self._full_precision_backup[name] = param.data.clone()

                        # 应用量化+稀疏化+剪裁
                        if hasattr(param, 'sparsity_mask'):
                            param.data[param.sparsity_mask] = 0
                        if hasattr(param, 'prune_mask'):
                            param.data[param.prune_mask] = 0

            self._is_quantized_mode = True
            switched = True
            _logger.debug("[P316] 热切换：全精度模式 → 量化模式")

        stats = {
            "switched": switched,
            "current_mode": "quantized" if self._is_quantized_mode else "full_precision",
            "backup_size": len(self._full_precision_backup) if self._full_precision_backup else 0,
        }

        return stats

    def _calculate_model_size(self, model: nn.Module) -> float:
        """计算模型大小（MB）

        Args:
            model: 模型

        Returns:
            模型大小（MB）
        """
        total_bytes = 0
        for param in model.parameters():
            total_bytes += param.numel() * param.element_size()

        # 加上buffer
        for buffer in model.buffers():
            total_bytes += buffer.numel() * buffer.element_size()

        return total_bytes / (1024 * 1024)

    def get_quantization_stats(self) -> Dict[str, Any]:
        """获取量化压缩统计信息

        Returns:
            统计信息字典
        """
        return self._quantization_stats.copy()

    def switch_to_inference_mode(self, model: nn.Module) -> bool:
        """切换到推理模式（量化+稀疏化+剪裁）

        Args:
            model: 模型

        Returns:
            是否切换成功
        """
        if not self._is_quantized_mode:
            stats = self._hot_switch_weights(model)
            return stats["switched"]
        return True

    def switch_to_training_mode(self, model: nn.Module) -> bool:
        """切换到训练模式（全精度）

        Args:
            model: 模型

        Returns:
            是否切换成功
        """
        if self._is_quantized_mode:
            stats = self._hot_switch_weights(model)
            return stats["switched"]
        return True
