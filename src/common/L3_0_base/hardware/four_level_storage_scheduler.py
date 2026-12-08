# -*- coding: utf-8 -*-
"""
四级存储调度器（P319）
显存→内存→SSD→HDD，按需加载，LRU替换

设计原则：
- L1 显存：当前活跃权重（毫秒级切换，LRU替换）
- L2 内存：近期使用的权重缓存（秒级切换）
- L3 SSD：常用权重+当前世代（10秒级切换）
- L4 HDD：全量权重+历史世代+冷数据（分钟级切换）

与认知矩阵联动：根据任务需求决定加载哪些脑区
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
import os
import time
from typing import Any, Dict, Optional

import torch

from common.L3_0_base.hardware.lru_cache import PlainLRUCache

logger = logging.getLogger("FourLevelStorageScheduler")


# P1038 收敛④：裸值 LRU 下沉为共享实现，本地保留薄别名兼容旧引用（规则 V）
LRUCache = PlainLRUCache


class FourLevelStorageScheduler:
    """四级存储调度器

    L1 显存（GPU VRAM）：当前活跃权重
    L2 内存（RAM）：近期使用的权重缓存
    L3 固态硬盘（SSD）：常用权重+当前世代
    L4 机械硬盘（HDD）：全量权重+历史世代+冷数据
    """

    def __init__(
        self,
        vram_capacity_mb: int = 12000,      # L1 显存容量（MB），留4GB给系统
        ram_capacity_mb: int = 24000,        # L2 内存容量（MB），留8GB给系统
        ssd_path: str = path_canon.canonicalize("data/weights/ssd_cache"),
        hdd_path: str = path_canon.canonicalize("data/weights/hdd_archive"),
        device: str = "cpu",
    ):
        self.device = device
        self.vram_capacity_mb = vram_capacity_mb
        self.ram_capacity_mb = ram_capacity_mb
        self.ssd_path = ssd_path
        self.hdd_path = hdd_path

        # L1 显存缓存（key=权重名，value=张量）
        self.l1_vram: LRUCache = LRUCache(capacity=100, name="L1_VRAM")
        self.l1_used_mb = 0.0

        # L2 内存缓存（key=权重名，value=张量）
        self.l2_ram: LRUCache = LRUCache(capacity=500, name="L2_RAM")
        self.l2_used_mb = 0.0

        # L3 SSD 路径
        os.makedirs(self.ssd_path, exist_ok=True)

        # L4 HDD 路径
        os.makedirs(self.hdd_path, exist_ok=True)

        # 统计
        self.stats = {
            "l1_hits": 0, "l1_misses": 0,
            "l2_hits": 0, "l2_misses": 0,
            "l3_hits": 0, "l3_misses": 0,
            "l4_hits": 0, "l4_misses": 0,
            "loads": 0, "evictions": 0,
        }

        # 权重元数据（key=权重名，value={size_mb, location, last_access, brain_region}）
        self.weight_metadata: Dict[str, Dict[str, Any]] = {}

        logger.info(
            "四级存储调度器初始化: L1=%.0fMB, L2=%.0fMB, L3=%s, L4=%s",
            vram_capacity_mb, ram_capacity_mb, ssd_path, hdd_path
        )

    def register_weight(
        self,
        name: str,
        size_mb: float,
        brain_region: str = "unknown",
        initial_location: str = "hdd",
    ) -> None:
        """注册权重元数据"""
        self.weight_metadata[name] = {
            "size_mb": size_mb,
            "location": initial_location,
            "last_access": time.time(),
            "brain_region": brain_region,
            "access_count": 0,
        }
        logger.debug("注册权重: %s (%.2fMB, %s)", name, size_mb, brain_region)

    def get_weight(self, name: str) -> Optional[torch.Tensor]:
        """获取权重（自动从四级存储中加载）"""
        if name not in self.weight_metadata:
            logger.warning("未注册的权重: %s", name)
            return None

        meta = self.weight_metadata[name]
        meta["last_access"] = time.time()
        meta["access_count"] += 1

        # L1 显存查找
        weight = self.l1_vram.get(name)
        if weight is not None:
            self.stats["l1_hits"] += 1
            meta["location"] = "vram"
            return weight

        # L2 内存查找
        weight = self.l2_ram.get(name)
        if weight is not None:
            self.stats["l2_hits"] += 1
            self._promote_to_l1(name, weight)
            meta["location"] = "vram"
            return weight

        # L3 SSD 查找
        ssd_file = os.path.join(self.ssd_path, f"{name}.pt")
        if os.path.exists(ssd_file):
            self.stats["l3_hits"] += 1
            try:
                weight = torch.load(ssd_file, map_location="cpu")
                self._promote_to_l2(name, weight)
                self._promote_to_l1(name, weight)
                meta["location"] = "vram"
                return weight
            except Exception as e:
                logger.warning("L3 SSD加载失败 %s: %s", name, e)

        # L4 HDD 查找
        hdd_file = os.path.join(self.hdd_path, f"{name}.pt")
        if os.path.exists(hdd_file):
            self.stats["l4_hits"] += 1
            try:
                weight = torch.load(hdd_file, map_location="cpu")
                self._promote_to_l3(name, weight)
                self._promote_to_l2(name, weight)
                self._promote_to_l1(name, weight)
                meta["location"] = "vram"
                return weight
            except Exception as e:
                logger.warning("L4 HDD加载失败 %s: %s", name, e)

        # 都没找到
        if meta["location"] == "vram":
            self.stats["l1_misses"] += 1
        elif meta["location"] == "ram":
            self.stats["l2_misses"] += 1
        elif meta["location"] == "ssd":
            self.stats["l3_misses"] += 1
        else:
            self.stats["l4_misses"] += 1

        logger.warning("权重未找到: %s (最后位置: %s)", name, meta["location"])
        return None

    def put_weight(self, name: str, weight: torch.Tensor, brain_region: str = "unknown") -> None:
        """保存权重（自动分层存储）"""
        size_mb = sum(p.numel() * p.element_size() for p in [weight]) / (1024 * 1024)

        # 注册元数据
        if name not in self.weight_metadata:
            self.register_weight(name, size_mb, brain_region, "vram")
        else:
            self.weight_metadata[name]["size_mb"] = size_mb
            self.weight_metadata[name]["last_access"] = time.time()

        # 保存到L1 显存
        self._promote_to_l1(name, weight)

        # 异步保存到L3 SSD（热数据）
        self._save_to_ssd(name, weight)

        # 保存到L4 HDD（全量备份）
        self._save_to_hdd(name, weight)

        self.stats["loads"] += 1
        logger.debug("保存权重: %s (%.2fMB) → L1+L3+L4", name, size_mb)

    def _promote_to_l1(self, name: str, weight: torch.Tensor) -> None:
        """提升到L1显存"""
        size_mb = self.weight_metadata.get(name, {}).get("size_mb", 0)

        # 检查显存容量，LRU淘汰
        while self.l1_used_mb + size_mb > self.vram_capacity_mb and len(self.l1_vram) > 0:
            evicted_key, evicted_weight = self.l1_vram.cache.popitem(last=False)
            evicted_size = self.weight_metadata.get(evicted_key, {}).get("size_mb", 0)
            self.l1_used_mb -= evicted_size
            self.stats["evictions"] += 1
            # 降级到L2
            self._promote_to_l2(evicted_key, evicted_weight)
            logger.debug("L1→L2降级: %s (%.2fMB)", evicted_key, evicted_size)

        # 移动到目标设备
        weight_on_device = weight.to(self.device) if hasattr(weight, 'to') else weight
        self.l1_vram.put(name, weight_on_device)
        self.l1_used_mb += size_mb

    def _promote_to_l2(self, name: str, weight: torch.Tensor) -> None:
        """提升到L2内存"""
        size_mb = self.weight_metadata.get(name, {}).get("size_mb", 0)

        # 检查内存容量，LRU淘汰
        while self.l2_used_mb + size_mb > self.ram_capacity_mb and len(self.l2_ram) > 0:
            evicted_key, evicted_weight = self.l2_ram.cache.popitem(last=False)
            evicted_size = self.weight_metadata.get(evicted_key, {}).get("size_mb", 0)
            self.l2_used_mb -= evicted_size
            self.stats["evictions"] += 1
            # 降级到L3
            self._save_to_ssd(evicted_key, evicted_weight)
            logger.debug("L2→L3降级: %s (%.2fMB)", evicted_key, evicted_size)

        # 内存中用CPU张量
        weight_cpu = weight.cpu() if hasattr(weight, 'cpu') else weight
        self.l2_ram.put(name, weight_cpu)
        self.l2_used_mb += size_mb

    def _promote_to_l3(self, name: str, weight: torch.Tensor) -> None:
        """提升到L3 SSD（保存文件）"""
        self._save_to_ssd(name, weight)

    def _save_to_ssd(self, name: str, weight: torch.Tensor) -> None:
        """保存到L3 SSD"""
        try:
            ssd_file = os.path.join(self.ssd_path, f"{name}.pt")
            torch.save(weight.cpu() if hasattr(weight, 'cpu') else weight, ssd_file)
            if name in self.weight_metadata:
                self.weight_metadata[name]["location"] = "ssd"
        except Exception as e:
            logger.warning("L3 SSD保存失败 %s: %s", name, e)

    def _save_to_hdd(self, name: str, weight: torch.Tensor) -> None:
        """保存到L4 HDD"""
        try:
            hdd_file = os.path.join(self.hdd_path, f"{name}.pt")
            torch.save(weight.cpu() if hasattr(weight, 'cpu') else weight, hdd_file)
            if name in self.weight_metadata:
                self.weight_metadata[name]["location"] = "hdd"
        except Exception as e:
            logger.warning("L4 HDD保存失败 %s: %s", name, e)

    def preload_region(self, brain_region: str) -> int:
        """预加载某个脑区的所有权重（认知矩阵驱动）"""
        loaded = 0
        for name, meta in self.weight_metadata.items():
            if meta.get("brain_region") == brain_region:
                weight = self.get_weight(name)
                if weight is not None:
                    loaded += 1
        logger.info("预加载脑区[%s]: %d个权重", brain_region, loaded)
        return loaded

    def unload_region(self, brain_region: str) -> int:
        """卸载某个脑区的所有权重（释放资源）"""
        unloaded = 0
        for name in list(self.weight_metadata.keys()):
            meta = self.weight_metadata[name]
            if meta.get("brain_region") == brain_region:
                self.l1_vram.remove(name)
                self.l2_ram.remove(name)
                meta["location"] = "hdd"
                unloaded += 1
        logger.info("卸载脑区[%s]: %d个权重", brain_region, unloaded)
        return unloaded

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        total_l1 = self.stats["l1_hits"] + self.stats["l1_misses"]
        total_l2 = self.stats["l2_hits"] + self.stats["l2_misses"]
        total_l3 = self.stats["l3_hits"] + self.stats["l3_misses"]
        total_l4 = self.stats["l4_hits"] + self.stats["l4_misses"]

        return {
            "l1_vram_used_mb": self.l1_used_mb,
            "l1_vram_capacity_mb": self.vram_capacity_mb,
            "l1_items": len(self.l1_vram),
            "l1_hit_rate": self.stats["l1_hits"] / total_l1 if total_l1 > 0 else 0,
            "l2_ram_used_mb": self.l2_used_mb,
            "l2_ram_capacity_mb": self.ram_capacity_mb,
            "l2_items": len(self.l2_ram),
            "l2_hit_rate": self.stats["l2_hits"] / total_l2 if total_l2 > 0 else 0,
            "l3_hit_rate": self.stats["l3_hits"] / total_l3 if total_l3 > 0 else 0,
            "l4_hit_rate": self.stats["l4_hits"] / total_l4 if total_l4 > 0 else 0,
            "total_loads": self.stats["loads"],
            "total_evictions": self.stats["evictions"],
            "registered_weights": len(self.weight_metadata),
        }

    def get_activation_report(self) -> str:
        """获取激活报告"""
        stats = self.get_stats()
        lines = [
            "=" * 50,
            "四级存储调度器状态报告",
            "=" * 50,
            f"L1 显存: {stats['l1_vram_used_mb']:.0f}/{stats['l1_vram_capacity_mb']:.0f}MB "
            f"({stats['l1_items']}项, 命中率{stats['l1_hit_rate']:.1%})",
            f"L2 内存: {stats['l2_ram_used_mb']:.0f}/{stats['l2_ram_capacity_mb']:.0f}MB "
            f"({stats['l2_items']}项, 命中率{stats['l2_hit_rate']:.1%})",
            f"L3 SSD: 命中率{stats['l3_hit_rate']:.1%}",
            f"L4 HDD: 命中率{stats['l4_hit_rate']:.1%}",
            f"总加载: {stats['total_loads']}, 总淘汰: {stats['total_evictions']}",
            f"已注册权重: {stats['registered_weights']}",
            "=" * 50,
        ]
        return "\n".join(lines)

