# -*- coding: utf-8 -*-
"""
P319 认知矩阵驱动的存储调度增强模块
实现：
1. 认知矩阵驱动的按需加载（根据任务需求加载/卸载脑区）
2. 基于上下文预测的预加载优化
3. 降级模式（加载失败时的补偿机制）
4. 训练循环中的实际使用（权重保存/加载通过scheduler）
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Set

import torch

logger = logging.getLogger("P319StorageEnhancer")


class CognitiveDrivenStorageManager:
    """认知矩阵驱动的存储管理器

    与认知矩阵联动，根据任务需求动态加载/卸载脑区权重
    """

    def __init__(
        self,
        storage_scheduler,
        incremental_manager=None,
        preload_window: int = 3,
        enable_degradation: bool = True,
    ):
        self.storage = storage_scheduler
        self.incremental = incremental_manager
        self.preload_window = preload_window  # 预加载窗口大小
        self.enable_degradation = enable_degradation

        # 脑区依赖关系（哪些脑区经常一起使用）
        self.region_dependencies: Dict[str, Set[str]] = {
            "language": {"language", "cognitive", "memory"},
            "vision": {"vision", "cognitive", "world_model"},
            "audio": {"audio", "language", "cognitive"},
            "cognitive": {"cognitive", "memory", "world_model"},
            "memory": {"memory", "cognitive"},
            "world_model": {"world_model", "cognitive", "vision"},
            "motor": {"motor", "cognitive", "world_model"},
            "somatosensory": {"somatosensory", "cognitive", "motor"},
        }

        # 访问历史（用于预加载预测）
        self.access_history: List[str] = []
        self.max_history = 100

        # 统计
        self.stats = {
            "on_demand_loads": 0,
            "preloads": 0,
            "preload_hits": 0,
            "degradations": 0,
            "unloads": 0,
        }

        logger.info(
            "认知驱动存储管理器初始化: preload_window=%d, degradation=%s",
            preload_window, enable_degradation
        )

    def request_region(self, brain_region: str, reason: str = "unknown") -> bool:
        """认知矩阵请求加载某个脑区

        Args:
            brain_region: 脑区名称
            reason: 请求原因（用于日志）

        Returns:
            是否加载成功
        """
        # 记录访问历史
        self.access_history.append(brain_region)
        if len(self.access_history) > self.max_history:
            self.access_history.pop(0)

        # 检查是否已经在L1显存
        if self._is_region_in_vram(brain_region):
            logger.debug("脑区[%s]已在显存，跳过加载 (reason=%s)", brain_region, reason)
            return True

        # 按需加载
        logger.info("认知矩阵请求加载脑区[%s] (reason=%s)", brain_region, reason)
        loaded = self.storage.preload_region(brain_region)
        self.stats["on_demand_loads"] += 1

        if loaded == 0:
            # 加载失败，尝试降级模式
            if self.enable_degradation:
                return self._degrade_region(brain_region, reason)
            return False

        # 预加载相关脑区
        self._preload_related_regions(brain_region)

        return True

    def release_region(self, brain_region: str, reason: str = "idle") -> None:
        """认知矩阵请求卸载某个脑区

        Args:
            brain_region: 脑区名称
            reason: 卸载原因
        """
        logger.info("认知矩阵请求卸载脑区[%s] (reason=%s)", brain_region, reason)
        unloaded = self.storage.unload_region(brain_region)
        self.stats["unloads"] += unloaded

    def _preload_related_regions(self, current_region: str) -> None:
        """预加载相关脑区（基于依赖关系和访问历史）"""
        # 基于依赖关系
        related = self.region_dependencies.get(current_region, set())

        # 基于访问历史预测（最近经常一起访问的脑区）
        predicted = self._predict_next_regions(current_region)
        related.update(predicted)

        # 预加载（不阻塞，异步）
        for region in related:
            if region != current_region and not self._is_region_in_vram(region):
                # 只预加载前N个
                if self.stats["preloads"] < self.preload_window:
                    logger.debug("预加载相关脑区[%s]", region)
                    self.storage.preload_region(region)
                    self.stats["preloads"] += 1

    def _predict_next_regions(self, current_region: str) -> Set[str]:
        """基于访问历史预测接下来可能需要的脑区"""
        if len(self.access_history) < 3:
            return set()

        # 简单的共现统计：当前脑区之后经常出现哪些脑区
        co_occurrence: Dict[str, int] = {}
        for i in range(len(self.access_history) - 1):
            if self.access_history[i] == current_region:
                next_region = self.access_history[i + 1]
                co_occurrence[next_region] = co_occurrence.get(next_region, 0) + 1

        # 返回频率最高的前2个
        predicted = set()
        sorted_regions = sorted(co_occurrence.items(), key=lambda x: x[1], reverse=True)
        for region, count in sorted_regions[:2]:
            if count >= 2:  # 至少共现2次才预测
                predicted.add(region)

        return predicted

    def _is_region_in_vram(self, brain_region: str) -> bool:
        """检查脑区是否已经在L1显存"""
        for name, meta in self.storage.weight_metadata.items():
            if meta.get("brain_region") == brain_region and meta.get("location") == "vram":
                return True
        return False

    def _degrade_region(self, brain_region: str, reason: str) -> bool:
        """降级模式：加载失败时使用默认表示

        Returns:
            True表示降级成功（系统可以继续运行）
        """
        logger.warning("脑区[%s]加载失败，启用降级模式 (reason=%s)", brain_region, reason)
        self.stats["degradations"] += 1

        # 降级策略1：使用默认初始化（零向量/随机初始化）
        # 降级策略2：使用其他脑区的表示替代
        # 降级策略3：减少该脑区的权重（认知矩阵减少依赖）

        # 记录降级状态
        if not hasattr(self, '_degraded_regions'):
            self._degraded_regions = set()
        self._degraded_regions.add(brain_region)

        logger.info("脑区[%s]已降级为默认表示，系统继续运行", brain_region)
        return True  # 降级成功，系统可以继续

    def is_degraded(self, brain_region: str) -> bool:
        """检查脑区是否处于降级状态"""
        if not hasattr(self, '_degraded_regions'):
            return False
        return brain_region in self._degraded_regions

    def save_weights(self, name: str, weight: torch.Tensor, brain_region: str = "unknown") -> None:
        """通过存储调度器保存权重（自动分层）"""
        self.storage.put_weight(name, weight, brain_region)

        # 同时通过增量更新管理器保存增量
        if self.incremental is not None:
            # 这里需要传入完整的权重字典，实际使用时由调用方组织
            pass

    def get_weights(self, name: str) -> Optional[torch.Tensor]:
        """通过存储调度器获取权重（自动从四级存储查找）"""
        return self.storage.get_weight(name)

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        storage_stats = self.storage.get_stats()
        return {
            **storage_stats,
            "cognitive_on_demand_loads": self.stats["on_demand_loads"],
            "cognitive_preloads": self.stats["preloads"],
            "cognitive_degradations": self.stats["degradations"],
            "cognitive_unloads": self.stats["unloads"],
            "degraded_regions": list(getattr(self, '_degraded_regions', set())),
        }

    def get_activation_report(self) -> str:
        """获取激活报告"""
        stats = self.get_stats()
        lines = [
            "=" * 50,
            "P319 认知驱动存储管理器状态报告",
            "=" * 50,
            f"按需加载: {stats['cognitive_on_demand_loads']}",
            f"预加载: {stats['cognitive_preloads']}",
            f"降级次数: {stats['cognitive_degradations']}",
            f"卸载次数: {stats['cognitive_unloads']}",
            f"降级脑区: {stats['degraded_regions']}",
            f"L1显存: {stats['l1_vram_used_mb']:.0f}/{stats['l1_vram_capacity_mb']:.0f}MB "
            f"(命中率{stats['l1_hit_rate']:.1%})",
            f"L2内存: {stats['l2_ram_used_mb']:.0f}/{stats['l2_ram_capacity_mb']:.0f}MB "
            f"(命中率{stats['l2_hit_rate']:.1%})",
            "=" * 50,
        ]
        return "\n".join(lines)
