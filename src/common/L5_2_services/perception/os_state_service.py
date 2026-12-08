# -*- coding: utf-8 -*-
"""
[P746] 系统状态感知源服务（OS 内核→智能体内核→模型内核——第四感知源）

职责：
- 复用 GenericOSAdapter 既有 scan 能力（_scan_cpu/_scan_memory/_scan_storage/_scan_network，
  Windows 走 ctypes/WMI——P515 去 psutil）：定时采集 → 结构化系统状态条目
  （CPU 利用率/内存可用/磁盘剩余/网络连通）。
- 滚动缓冲（max_entries 配置化）→ 训练批次 batch["os_state"]（P726 第四感知源，
  与屏幕帧/操作/网络文本并列；P743 memory_entries 同款注入模式）。
- 状态聚合健康度段数据源（AgentStateAggregator.summarize 读最近条目——数字人知道电脑自身状态）。

合规：
- P145：Singleton 服务（get_os_state_service），非独立训练器/验证脚本/补丁脚本。
- P363/P372 第二层配置：configs/services/perception/os_state.yaml（走配置路由）。
- 前台窗口/进程 Top：ProcessQueryMixin 不提供（仅进程存在/终止/命令行查询），
  如实降级为 cpu/memory/storage/network 四类采集（用户架构确认口径）。

创建时间：2026-10-16
所属包：common.L5_2_services.perception
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _load_cfg() -> Dict[str, Any]:
    """配置读取（P327 走配置路由——路由缺失兜底注册，P743 同款模式）"""
    try:
        from common.L2_0_tools.config.config_router import (
            add_config_route,
            load_yaml_config,
        )
        try:
            return load_yaml_config("os_state") or {}
        except Exception:
            add_config_route("os_state", "configs/services/perception/os_state.yaml")
            return load_yaml_config("os_state") or {}
    except Exception as _e:  # noqa: BLE001
        logger.debug("[P746] 配置加载兜底: %s", str(_e)[:80])
        return {}


class OsStateService:
    """系统状态采集服务（Singleton——滚动缓冲供批次注入与状态聚合读取）"""

    def __init__(self) -> None:
        self.cfg = _load_cfg()
        self.enabled = bool(self.cfg.get("enabled", True))
        self.interval_steps = int(self.cfg.get("interval_steps", 20))
        self.metrics_whitelist = list(
            self.cfg.get("metrics_whitelist",
                         ["cpu", "memory", "storage", "network"]))
        self.max_entries = int(self.cfg.get("max_entries", 5))
        self.aggregator_health = bool(self.cfg.get("aggregator_health", True))
        self._adapter = None
        self._recent: List[Dict[str, Any]] = []

    def _get_adapter(self):
        if self._adapter is None:
            from common.L3_0_base.os_abstraction.generic import GenericOSAdapter
            self._adapter = GenericOSAdapter()
        return self._adapter

    def collect_state(self) -> Optional[Dict[str, Any]]:
        """采集一次系统状态 → 结构化条目，追加滚动缓冲；全失败返回 None。

        注意：CPU 利用率为两次采样差值（Windows cpu_times delta），首次采集为预热值，
        后续条目反映采集间隔内的真实平均负载。
        """
        adapter = self._get_adapter()
        entry: Dict[str, Any] = {
            "timestamp": round(time.time(), 3),
            "source": "os_state",
        }
        wl = set(self.metrics_whitelist)
        if "cpu" in wl:
            try:
                cpu = adapter._scan_cpu()
                entry["cpu_usage_percent"] = round(float(cpu.usage_percent), 1)
                entry["cpu_cores"] = int(cpu.cores or 0)
            except Exception as e:  # noqa: BLE001
                logger.debug("[P746] cpu 采集失败: %s", str(e)[:80])
        if "memory" in wl:
            try:
                mem = adapter._scan_memory()
                entry["memory_total_gb"] = float(mem.total_gb)
                entry["memory_available_gb"] = float(mem.available_gb)
                entry["memory_used_percent"] = float(mem.used_percent)
            except Exception as e:  # noqa: BLE001
                logger.debug("[P746] memory 采集失败: %s", str(e)[:80])
        if "storage" in wl:
            try:
                disks = adapter._scan_storage() or []
                entry["disks_count"] = len(disks)
                primary = None
                for d in disks:
                    if str(d.path).rstrip("\\").rstrip("/").upper().endswith(":"):
                        primary = d
                        break
                primary = primary or (disks[0] if disks else None)
                if primary is not None:
                    entry["disk_path"] = str(primary.path)
                    entry["disk_total_gb"] = float(primary.total_gb)
                    entry["disk_free_gb"] = float(primary.free_gb)
            except Exception as e:  # noqa: BLE001
                logger.debug("[P746] storage 采集失败: %s", str(e)[:80])
        if "network" in wl:
            try:
                net = adapter._scan_network()
                entry["network_connected"] = bool(net.is_connected)
                entry["network_ip"] = str(net.ip_address or "")
            except Exception as e:  # noqa: BLE001
                logger.debug("[P746] network 采集失败: %s", str(e)[:80])

        if len(entry) <= 2:  # 仅 timestamp+source = 四类全失败
            return None
        self._recent.append(entry)
        if len(self._recent) > self.max_entries:
            self._recent = self._recent[-self.max_entries:]
        return entry

    def get_recent_entries(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        n = int(limit or self.max_entries)
        return list(self._recent[-n:])


_SERVICE: Optional[OsStateService] = None


def get_os_state_service() -> OsStateService:
    """[P746] 系统状态服务单例入口"""
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = OsStateService()
    return _SERVICE
