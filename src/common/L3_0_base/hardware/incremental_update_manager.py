# -*- coding: utf-8 -*-
"""
增量更新管理器（P319）
只保存变化的参数（Δw），基线权重 + 增量叠加 = 当前权重

设计原则：
- 基线权重完整保存一次
- 后续更新只保存变化的部分（Δw）
- 当前权重 = 基线权重 + ΣΔwi
- 支持回滚到任意世代（减去某个增量即可）
- 与世代栈（TrainingGenerationStack）联动
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger("IncrementalUpdateManager")


class IncrementalUpdateManager:
    """增量更新管理器

    只保存变化的参数，大大减少存储空间
    """

    def __init__(
        self,
        baseline_path: str = path_canon.canonicalize("data/weights/baseline"),
        delta_path: str = path_canon.canonicalize("data/weights/deltas"),
        delta_threshold: float = 1e-6,
        max_delta_ratio: float = 0.5,
    ):
        self.baseline_path = baseline_path
        self.delta_path = delta_path
        self.delta_threshold = delta_threshold  # 变化小于此值的参数不保存
        self.max_delta_ratio = max_delta_ratio  # 增量超过基线的比例时，重新建立基线

        os.makedirs(self.baseline_path, exist_ok=True)
        os.makedirs(self.delta_path, exist_ok=True)

        self.current_generation = 0
        self.baseline_weights: Optional[Dict[str, torch.Tensor]] = None
        self.delta_history: List[Dict[str, torch.Tensor]] = []

        # 统计
        self.stats = {
            "baseline_size_mb": 0,
            "total_delta_size_mb": 0,
            "avg_delta_ratio": 0,
            "savings_ratio": 0,
            "updates": 0,
        }

        logger.info(
            "增量更新管理器初始化: baseline=%s, delta=%s, threshold=%.2e",
            baseline_path, delta_path, delta_threshold
        )

    def set_baseline(self, weights: Dict[str, torch.Tensor], generation: int = 0) -> None:
        """设置基线权重（完整保存）"""
        self.baseline_weights = {k: v.detach().clone() for k, v in weights.items()}
        self.current_generation = generation
        self.delta_history = []

        # 保存基线权重
        baseline_file = os.path.join(self.baseline_path, f"baseline_gen{generation}.pt")
        torch.save(self.baseline_weights, baseline_file)

        baseline_size = sum(p.numel() * p.element_size() for p in self.baseline_weights.values()) / (1024 * 1024)
        self.stats["baseline_size_mb"] = baseline_size
        logger.info("基线权重已保存: %s (%.2fMB)", baseline_file, baseline_size)

    def compute_delta(
        self,
        new_weights: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], float]:
        """计算增量（只保存变化的参数）

        Returns:
            delta: 变化的参数字典
            delta_ratio: 变化参数占总参数的比例
        """
        if self.baseline_weights is None:
            logger.warning("基线权重未设置，将当前权重作为基线")
            self.set_baseline(new_weights)
            return {}, 0.0

        delta = {}
        total_params = 0
        changed_params = 0

        for name, new_param in new_weights.items():
            if name not in self.baseline_weights:
                # 新参数，完整保存
                delta[name] = new_param.detach().clone()
                changed_params += new_param.numel()
                total_params += new_param.numel()
                continue

            baseline_param = self.baseline_weights[name]
            if baseline_param.shape != new_param.shape:
                # 形状变化，完整保存
                delta[name] = new_param.detach().clone()
                changed_params += new_param.numel()
                total_params += new_param.numel()
                continue

            # 计算变化量
            diff = new_param.detach() - baseline_param
            max_diff = diff.abs().max().item()

            if max_diff > self.delta_threshold:
                # 只保存变化超过阈值的参数
                delta[name] = diff
                changed_params += (diff.abs() > self.delta_threshold).sum().item()

            total_params += new_param.numel()

        delta_ratio = changed_params / total_params if total_params > 0 else 0
        return delta, delta_ratio

    def apply_delta(
        self,
        baseline: Dict[str, torch.Tensor],
        delta: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """应用增量到基线权重"""
        result = {k: v.clone() for k, v in baseline.items()}
        for name, diff in delta.items():
            if name in result:
                if result[name].shape == diff.shape:
                    result[name] += diff
                else:
                    result[name] = diff.clone()
            else:
                result[name] = diff.clone()
        return result

    def save_update(
        self,
        new_weights: Dict[str, torch.Tensor],
        generation: Optional[int] = None,
    ) -> Dict[str, Any]:
        """保存增量更新

        Returns:
            result: {generation, delta_size_mb, delta_ratio, saved, rebuild_baseline}
        """
        if generation is None:
            generation = self.current_generation + 1

        # 计算增量
        delta, delta_ratio = self.compute_delta(new_weights)

        # 检查是否需要重新建立基线
        rebuild_baseline = delta_ratio > self.max_delta_ratio
        if rebuild_baseline:
            logger.info("增量比例%.1f%%超过阈值%.1f%%，重新建立基线",
                       delta_ratio * 100, self.max_delta_ratio * 100)
            self.set_baseline(new_weights, generation)
            delta = {}
            delta_ratio = 0.0

        # 保存增量
        delta_size_mb = 0
        if delta:
            delta_file = os.path.join(self.delta_path, f"delta_gen{generation}.pt")
            torch.save(delta, delta_file)
            delta_size_mb = sum(p.numel() * p.element_size() for p in delta.values()) / (1024 * 1024)
            self.delta_history.append(delta)
            self.stats["total_delta_size_mb"] += delta_size_mb

        self.current_generation = generation
        self.stats["updates"] += 1
        self.stats["avg_delta_ratio"] = (
            (self.stats["avg_delta_ratio"] * (self.stats["updates"] - 1) + delta_ratio)
            / self.stats["updates"]
        )

        # 计算节省比例
        if self.stats["baseline_size_mb"] > 0:
            total_size = self.stats["baseline_size_mb"] + self.stats["total_delta_size_mb"]
            full_size = self.stats["baseline_size_mb"] * self.stats["updates"]
            self.stats["savings_ratio"] = 1 - total_size / full_size if full_size > 0 else 0

        result = {
            "generation": generation,
            "delta_size_mb": delta_size_mb,
            "delta_ratio": delta_ratio,
            "saved": bool(delta),
            "rebuild_baseline": rebuild_baseline,
        }

        logger.info(
            "增量更新保存: gen=%d, delta=%.2fMB (%.1f%%参数变化), 节省=%.1f%%",
            generation, delta_size_mb, delta_ratio * 100,
            self.stats["savings_ratio"] * 100
        )

        return result

    def reconstruct_weights(
        self,
        target_generation: Optional[int] = None,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """重建指定世代的权重（基线 + 增量叠加）

        Args:
            target_generation: 目标世代，None表示当前世代
        """
        if self.baseline_weights is None:
            logger.warning("基线权重未设置")
            return None

        if target_generation is None:
            target_generation = self.current_generation

        # 从基线开始
        result = {k: v.clone() for k, v in self.baseline_weights.items()}

        # 叠加增量（直到目标世代）
        for i, delta in enumerate(self.delta_history):
            gen = i + 1  # delta_history[0]对应generation 1
            if gen > target_generation:
                break
            result = self.apply_delta(result, delta)

        logger.info("权重重建完成: generation=%d", target_generation)
        return result

    def rollback(self, target_generation: int) -> bool:
        """回滚到指定世代"""
        if target_generation < 0 or target_generation > self.current_generation:
            logger.warning("无效的回滚目标: %d (当前: %d)", target_generation, self.current_generation)
            return False

        # 截断增量历史
        self.delta_history = self.delta_history[:target_generation]
        self.current_generation = target_generation
        logger.info("已回滚到世代: %d", target_generation)
        return True

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "current_generation": self.current_generation,
            "baseline_size_mb": self.stats["baseline_size_mb"],
            "total_delta_size_mb": self.stats["total_delta_size_mb"],
            "avg_delta_ratio": self.stats["avg_delta_ratio"],
            "savings_ratio": self.stats["savings_ratio"],
            "total_updates": self.stats["updates"],
            "delta_count": len(self.delta_history),
        }

    def get_activation_report(self) -> str:
        """获取激活报告"""
        stats = self.get_stats()
        lines = [
            "=" * 50,
            "增量更新管理器状态报告",
            "=" * 50,
            f"当前世代: {stats['current_generation']}",
            f"基线大小: {stats['baseline_size_mb']:.2f}MB",
            f"增量总大小: {stats['total_delta_size_mb']:.2f}MB",
            f"平均变化比例: {stats['avg_delta_ratio']:.1%}",
            f"空间节省: {stats['savings_ratio']:.1%}",
            f"总更新次数: {stats['total_updates']}",
            f"增量数量: {stats['delta_count']}",
            "=" * 50,
        ]
        return "\n".join(lines)

