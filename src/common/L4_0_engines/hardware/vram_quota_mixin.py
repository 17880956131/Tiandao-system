# -*- coding: utf-8 -*-
"""
显存配额门控 Mixin — VramQuotaMixin（P450 §三-C 缺陷落地）

背景（P450 §三-C，源码实测 2026-10-02）：
  全脑全量启动时，22 脑区多模态大模型 + 权重同时驻留，可能超出
  Intel Arc 130T 16GB 显存 / 31GB 内存而 OOM。防爆的"零件"都在
  （Memmap 流式、dormant 脑区、四级存储、分片、配额门控），但
  four_level_storage_scheduler 与分片加载器此前为**孤岛**，未接入
  装配/推理链路，缺少一条"显存吃紧→按级换出→爆显存回退"的运行期保护。

职责：
  1. 复用既有 FourLevelStorageScheduler（不新造），在装配阶段注册
     各脑区权重元数据（register_weight）。
  2. 装配加载完成后统计 L1 显存占用；逼近 vram_capacity 阈值时，
     自动把 dormant（休眠）脑区权重按级换出到 SSD/HDD（unload_region），
     释放显存，避免 OOM。
  3. 暴露 get_vram_quota_report() 供激活追踪/仪表盘观测。
  4. （P450 §三-C 方向②③）装配期显式统计 total_resident_params 并对齐
     硬件上限（16GB 显存 / 31GB 内存）；显存超限时多级换出，内存仍超时
     优雅降级/拒载（L8），而非直接 OOM。

设计约束：
  - 配置驱动：阈值从 _config（brain_assembler 段）读取，L8 缺省兜底
  - 复用不重造：调度逻辑全部委托 FourLevelStorageScheduler
  - Mixin 扩展（P168）：新增方法挂到 DynamicBrainAssembler，不动主类
  - 不新建独立模块 / 不写独立验证脚本（P145 合规）
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from common.L3_0_base.hardware.four_level_storage_scheduler import (
    FourLevelStorageScheduler,
)

logger = logging.getLogger("vram_quota_mixin")


class VramQuotaMixin:
    """显存配额门控 Mixin（挂到 DynamicBrainAssembler）"""

    # 默认缺省阈值（L8 兜底，配置可覆盖）
    DEFAULT_VRAM_MB = 12000       # 16GB 卡留 4GB 给系统/驱动
    DEFAULT_RAM_MB = 24000        # 31.4GB 内存留 ~7GB 给系统
    DEFAULT_EVICT_THRESHOLD = 0.90  # L1 占用达 90% 触发换出
    # 降级阶段：显存占用逐级逼近上限时依次执行的动作
    #   0=不限制(仅记录) 1=换出dormant脑区 2=换出baseline脑区 3=拒载新权重
    DEFAULT_DEGRADE_STAGES = {
        "stage1_ratio": 0.90,    # ≥90% → 换出 dormant
        "stage2_ratio": 0.97,    # ≥97% → 再换出 baseline
        "stage3_ratio": 0.995,   # ≥99.5% → 拒载新权重（优雅拒绝，不 OOM）
    }

    def _init_vram_quota(self) -> None:
        """初始化显存配额调度器（装配阶段调用一次）"""
        cfg = (self._config or {}).get("brain_assembler", {}).get(
            "vram_quota", {})
        vram_mb = int(cfg.get("vram_capacity_mb", self.DEFAULT_VRAM_MB))
        ram_mb = int(cfg.get("ram_capacity_mb", self.DEFAULT_RAM_MB))
        self._vram_quota = FourLevelStorageScheduler(
            vram_capacity_mb=vram_mb,
            ram_capacity_mb=ram_mb,
        )
        self._vram_evict_threshold = float(
            cfg.get("evict_threshold", self.DEFAULT_EVICT_THRESHOLD)
        )
        self._vram_degrade = {
            "stage1_ratio": float(cfg.get("stage1_ratio", self.DEFAULT_DEGRADE_STAGES["stage1_ratio"])),
            "stage2_ratio": float(cfg.get("stage2_ratio", self.DEFAULT_DEGRADE_STAGES["stage2_ratio"])),
            "stage3_ratio": float(cfg.get("stage3_ratio", self.DEFAULT_DEGRADE_STAGES["stage3_ratio"])),
        }
        self._vram_quota_report = {}   # 装配期驻留参数统计
        logger.info(
            "显存配额门控初始化: L1=%.0fMB, L2=%.0fMB, 换出阈值=%.0f%%, "
            "降级阶段=%s",
            vram_mb, ram_mb, self._vram_evict_threshold * 100,
            self._vram_degrade,
        )

    def _register_region_weights(self) -> int:
        """为各脑区组件注册权重元数据到四级存储（供换出时定位）"""
        if not hasattr(self, "_vram_quota"):
            self._init_vram_quota()
        registered = 0
        for region_name, region in getattr(self, "_regions", {}).items():
            for comp_name, component in region.components.items():
                sd_callable = getattr(component, "state_dict", None)
                if sd_callable is None:
                    continue
                # 估算参数规模（单位 MB, 按 4 字节/元素）
                total_bytes = 0
                try:
                    for p in sd_callable().values():
                        # 兼容 torch.Tensor / numpy.ndarray / 列表
                        if hasattr(p, "numel"):
                            total_bytes += int(p.numel()) * 4
                        elif hasattr(p, "size"):
                            import numpy as np
                            total_bytes += int(np.asarray(p).size) * 4
                        elif hasattr(p, "__len__"):
                            total_bytes += int(len(p)) * 4
                except Exception as e:  # noqa: BLE001 — 单个组件估算失败不影响整体
                    logger.warning("_register_region_weights 执行失败: %s", e)
                    continue
                size_mb = total_bytes / (1024 * 1024)
                if size_mb <= 0:
                    continue
                weight_name = f"{region_name}.{comp_name}"
                self._vram_quota.register_weight(
                    name=weight_name,
                    size_mb=size_mb,
                    brain_region=region_name,
                    initial_location="hdd",
                )
                registered += 1
        logger.info("显存配额: 已注册 %d 个脑区权重", registered)
        return registered

    def _count_resident_params(self) -> Dict[str, Any]:
        """统计各脑区实际驻留参数量，并对齐硬件上限（方向③）。

        遍历各脑区已实例化组件的 state_dict，统计：
          - 每脑区参数量（亿）
          - 估算显存占用（MB, float32 4字节）
          - 汇总总量 vs 显存/内存容量，给出占用比例
        """
        total_params = 0
        total_bytes = 0
        region_stats: Dict[str, Dict[str, Any]] = {}
        for region_name, region in getattr(self, "_regions", {}).items():
            region_params = 0
            region_bytes = 0
            for comp_name, component in region.components.items():
                sd_callable = getattr(component, "state_dict", None)
                if sd_callable is None:
                    continue
                try:
                    for p in sd_callable().values():
                        n = 0
                        if hasattr(p, "numel"):
                            n = int(p.numel())
                        elif hasattr(p, "size"):
                            import numpy as np
                            n = int(np.asarray(p).size)
                        elif hasattr(p, "__len__"):
                            n = int(len(p))
                        region_params += n
                        region_bytes += n * 4
                except Exception as e:  # noqa: BLE001 — 单组件统计失败不影响整体
                    logger.warning("_count_resident_params 执行失败: %s", e)
                    continue
            if region_params > 0:
                region_stats[region_name] = {
                    "params": region_params,
                    "params_yi": round(region_params / 1e8, 4),
                    "est_vram_mb": round(region_bytes / (1024 * 1024), 1),
                }
                total_params += region_params
                total_bytes += region_bytes

        vram_cap = getattr(self, "_vram_quota", None).vram_capacity_mb \
            if hasattr(self, "_vram_quota") else self.DEFAULT_VRAM_MB
        ram_cap = getattr(self, "_vram_quota", None).ram_capacity_mb \
            if hasattr(self, "_vram_quota") else self.DEFAULT_RAM_MB
        total_mb = total_bytes / (1024 * 1024)

        report = {
            "total_params": total_params,
            "total_params_yi": round(total_params / 1e8, 4),
            "total_est_vram_mb": round(total_mb, 1),
            "vram_capacity_mb": vram_cap,
            "ram_capacity_mb": ram_cap,
            "vram_usage_ratio": round(total_mb / vram_cap, 4) if vram_cap else 0,
            "ram_usage_ratio": round(total_mb / ram_cap, 4) if ram_cap else 0,
            "over_vram_capacity": total_mb > vram_cap,
            "over_ram_capacity": total_mb > ram_cap,
            "regions": region_stats,
        }
        self._vram_quota_report = report
        logger.info(
            "装配期驻留参数统计: 总参数 %.2f亿, 估算显存 %.1fMB/%.0fMB "
            "(%.1f%%)",
            report["total_params_yi"], report["total_est_vram_mb"],
            vram_cap, report["vram_usage_ratio"] * 100,
        )
        return report

    def _enforce_vram_quota(self) -> Dict[str, Any]:
        """显存配额门控：按降级阶段换出休眠/基线脑区（装配后调用）。

        降级链（复用 FourLevelStorageScheduler 多级存储）：
          stage1 (≥90%):   换出 dormant 脑区 → L3/L4
          stage2 (≥97%):   再换出 baseline 脑区 → L3/L4
          stage3 (≥99.5%): 拒载新权重（优雅拒绝，不 OOM）
        """
        if not hasattr(self, "_vram_quota"):
            return {"action": "noop", "reason": "scheduler_not_initialized"}

        # 统计当前实际驻留显存（L1 缓存 + 各脑区权重）
        used_mb = self._vram_quota.l1_used_mb
        capacity_mb = self._vram_quota.vram_capacity_mb
        ratio = used_mb / capacity_mb if capacity_mb else 0
        stages = self._vram_degrade

        evicted = []
        blocked = False

        # stage1: 换出 dormant
        if ratio >= stages["stage1_ratio"]:
            evicted.extend(self._evict_regions_by_level("dormant", "stage1"))
            # 重新统计
            used_mb = self._vram_quota.l1_used_mb
            ratio = used_mb / capacity_mb if capacity_mb else 0

        # stage2: 仍超 → 换出 baseline
        if ratio >= stages["stage2_ratio"]:
            evicted.extend(self._evict_regions_by_level("baseline", "stage2"))
            used_mb = self._vram_quota.l1_used_mb
            ratio = used_mb / capacity_mb if capacity_mb else 0

        # stage3: 仍逼近上限 → 拒载新权重（优雅拒绝，不 OOM）
        if ratio >= stages["stage3_ratio"]:
            blocked = True

        stats = self._vram_quota.get_stats()
        result = {
            "action": "blocked" if blocked else ("evicted" if evicted else "ok"),
            "used_mb": round(used_mb, 1),
            "capacity_mb": capacity_mb,
            "ratio": round(ratio, 4),
            "evicted": evicted,
            "blocked": blocked,
            "l1_vram_used_mb": stats.get("l1_vram_used_mb", 0),
            "l1_vram_capacity_mb": stats.get("l1_vram_capacity_mb", 0),
        }
        if blocked:
            logger.warning(
                "显存配额门控 stage3: 使用 %.0f/%.0fMB (%.1f%%), 拒载新权重防 OOM",
                used_mb, capacity_mb, ratio * 100,
            )
        elif evicted:
            logger.warning(
                "显存配额门控触发: 使用 %.0f/%.0fMB (%.1f%%), 换出 %d 个脑区",
                used_mb, capacity_mb, ratio * 100, len(evicted),
            )
        return result

    def _evict_regions_by_level(self, level: str, stage: str) -> List[Dict[str, Any]]:
        """换出指定激活级别（dormant/baseline）的脑区权重到 SSD/HDD"""
        evicted = []
        for region_name, region in getattr(self, "_regions", {}).items():
            lv = getattr(region, "level", None)
            if lv != level:
                continue
            n = self._vram_quota.unload_region(region_name)
            if n > 0:
                evicted.append({
                    "region": region_name, "weights": n, "stage": stage,
                })
                # 重新统计显存，达阈值内即停
                used = self._vram_quota.l1_used_mb
                cap = self._vram_quota.vram_capacity_mb
                if cap and used / cap <= self._vram_degrade["stage1_ratio"]:
                    break
        return evicted

    def get_vram_quota_report(self) -> Dict[str, Any]:
        """获取显存配额状态报告（供激活追踪/仪表盘）"""
        if not hasattr(self, "_vram_quota"):
            return {"initialized": False}
        report = self._vram_quota.get_stats()
        report["initialized"] = True
        report["evict_threshold"] = self._vram_evict_threshold
        report["resident_params"] = self._vram_quota_report
        return report

    # ── [P502] GPU 组队并发调度（显存预算内组队驻留，超限排队，防 OOM）──

    def _init_gpu_cohort_scheduler(self) -> None:
        """复用全局 GPU 组队调度器单例（P502 仓库管理员）。

        仓库管理员已在装配最前（SystemOrchestrator.initialize）开门，
        这里不重复建实例，直接取全局单例作为本组件的门控入口。
        """
        from common.L4_0_engines.hardware.gpu_cohort_scheduler import (
            get_gpu_cohort_scheduler,
        )
        self._gpu_cohort = get_gpu_cohort_scheduler()
        if self._gpu_cohort is not None:
            _r = self._gpu_cohort.get_report()
            logger.info(
                "[P502] 组件接入仓库管理员: 池=%dMB 可用=%dMB 组队上限=%d",
                _r["capacity_mb"], _r["available_mb"], _r["max_cohort_size"],
            )
        else:
            logger.info("[P502] GPU 组队调度器未启用（enabled=false 或未配置）")

    def _gpu_cohort_register_regions(self) -> int:
        """登记各脑区组件显存配额 → 组队驻留/排队（预算 + 组队双约束）。

        复用 _count_resident_params 的 state_dict 参数规模估算（4 字节/元素）。
        """
        if not hasattr(self, "_gpu_cohort") or self._gpu_cohort is None:
            return 0
        registered = 0
        resident = 0
        waiting = 0
        for region_name, region in getattr(self, "_regions", {}).items():
            for comp_name, component in region.components.items():
                sd_callable = getattr(component, "state_dict", None)
                if sd_callable is None:
                    continue
                total_bytes = 0
                try:
                    for p in sd_callable().values():
                        if hasattr(p, "numel"):
                            total_bytes += int(p.numel()) * 4
                        elif hasattr(p, "size"):
                            import numpy as np
                            total_bytes += int(np.asarray(p).size) * 4
                        elif hasattr(p, "__len__"):
                            total_bytes += int(len(p)) * 4
                except Exception as e:  # noqa: BLE001 — 单组件估算失败不影响整体
                    logger.warning("_gpu_cohort_register_regions 执行失败: %s", e)
                    continue
                size_mb = max(1, total_bytes // (1024 * 1024))
                name = f"{region_name}.{comp_name}"
                if self._gpu_cohort.acquire(name, size_mb):
                    resident += 1
                else:
                    waiting += 1
                registered += 1
        logger.info(
            "[P502] GPU 组队登记: %d 组件, 驻留%d 排队%d 使用%d/%dMB",
            registered, resident, waiting,
            self._gpu_cohort.used_mb(), self._gpu_cohort.available_mb(),
        )
        return registered
