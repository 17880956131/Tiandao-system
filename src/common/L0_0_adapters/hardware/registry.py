# -*- coding: utf-8 -*-
"""
HardwareRegistry — 硬件注册表 (YAML驱动, 非硬编码)

设计原则:
  1. 所有设备定义从 configs/common/hardware/hardware_registry.yaml 读取, 不硬编码
  2. 自动扫描 → 探测可用设备 → 注册/注销 → 分配驱动
  3. 环境适配: nighttime模式下相机增益x2、麦克风降噪、扬声器限音量
  4. 驱动插件化: 每种设备类别有一组备选驱动, 自动选择最佳

与现有层的集成:
  - src/common/L0_0_adapters/hardware/core.py    HAL (已有) — 设备注册/注销
  - src/common/L0_0_adapters/hardware/camera.py  CameraInterface   — 摄像头桩
  - src/common/L0_0_adapters/hardware/audio.py   AudioInterface    — 音频桩
  - 本模块: HardwareRegistry 读取YAML, 调用自动扫描, 填充HAL

用法:
  reg = HardwareRegistry()
  reg.scan()                    # 自动扫描所有设备
  cam = reg.get("camera_front") # 获取摄像头驱动实例
  mic = reg.get("microphone")   # 按类别获取
  reg.set_profile("nighttime")  # 夜间模式: 调整增益/降噪
"""

from __future__ import annotations

import importlib
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml

from common.L0_0_adapters.hardware.core import L0HardwareHAL

logger = logging.getLogger("HardwareRegistry")


# ═══════════════════════════════════════════════════════════════
# 数据类
# ═══════════════════════════════════════════════════════════════

@dataclass
class DeviceEntry:
    device_id: str
    category: str
    driver: str
    status: str = "unknown"
    index: int = 0
    params: Dict[str, Any] = field(default_factory=dict)
    capabilities: List[str] = field(default_factory=list)
    hotplug: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)
    _driver_instance: Any = field(default=None, repr=False, init=False)
    _available: bool = field(default=False, init=False)


@dataclass
class DriverDef:
    description: str
    category: str
    module: str
    class_: Optional[str] = None
    init_args: List[Any] = field(default_factory=list)
    methods: Dict[str, str] = field(default_factory=dict)
    default_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProbeRule:
    device_id: str
    probe_module: str
    probe_call: str
    check: Optional[str] = None
    check_args: List[Any] = field(default_factory=list)
    probe_args: List[Any] = field(default_factory=list)
    on_found: Dict[str, str] = field(default_factory=dict)
    on_not_found: Dict[str, Any] = field(default_factory=dict)
    optional: bool = False


# ═══════════════════════════════════════════════════════════════
# HardwareRegistry
# ═══════════════════════════════════════════════════════════════

class HardwareRegistry:
    """硬件注册表 — YAML驱动, 自动扫描, 环境适配

    不硬编码任何设备。一切从 configs/common/hardware/hardware_registry.yaml 读取。
    """

    def __init__(self, config_path: str = None):
        # P327: 通过配置路由加载，不再硬编码路径
        if config_path is None:
            # 默认降级路径
            config_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(
                    os.path.dirname(os.path.abspath(__file__))))),
                "configs", "hardware_registry.yaml")
            try:
                from common.L3_0_base.config.config_router import get_config_path
                routed = get_config_path("hardware_registry", required=False)
                if routed:
                    config_path = routed
            except Exception as e:
                logger.debug("__init__ 操作失败: %s", e)

        self._config_path = config_path
        self._config: Dict = {}
        self._devices: Dict[str, DeviceEntry] = {}
        self._drivers: Dict[str, DriverDef] = {}
        self._probes: List[ProbeRule] = []
        self._profiles: Dict[str, Dict] = {}
        self._active_profile: Optional[str] = None
        self._scan_time: Optional[float] = None
        self._hal = None

        self._load_config()

    @property
    def hal(self):
        if self._hal is None:
            self._hal = L0HardwareHAL()
        return self._hal

    # ── 配置加载 ─────────────────────────────────────────────

    def _load_config(self):
        if not os.path.exists(self._config_path):
            logger.warning("硬件注册表配置不存在: %s, 使用空配置",
                           self._config_path)
            return

        with open(self._config_path, "r", encoding="utf-8") as f:
            self._config = yaml.safe_load(f) or {}

        # 解析驱动
        drivers_raw = self._config.get("drivers", {})
        for name, d in drivers_raw.items():
            self._drivers[name] = DriverDef(
                description=d.get("description", ""),
                category=d.get("category", ""),
                module=d.get("module", ""),
                class_=d.get("class"),
                init_args=d.get("init_args", []),
                methods=d.get("methods", {}),
                default_params=d.get("default_params", {}),
            )

        # 解析探测规则
        for p in self._config.get("probes", []):
            self._probes.append(ProbeRule(**p))

        # 解析环境配置
        self._profiles = self._config.get("profiles", {})

        # 解析已注册设备
        for d in self._config.get("devices", []):
            entry = DeviceEntry(
                device_id=d.get("device_id", ""),
                category=d.get("category", ""),
                driver=d.get("driver", ""),
                status=d.get("status", "unknown"),
                index=d.get("index", 0),
                params=d.get("params", {}),
                capabilities=d.get("capabilities", []),
                hotplug=d.get("hotplug", False),
                metadata=d.get("metadata", {}),
            )
            self._devices[entry.device_id] = entry

        logger.info("硬件注册表加载: %d设备, %d驱动, %d探测规则, %d环境配置",
                     len(self._devices), len(self._drivers),
                     len(self._probes), len(self._profiles))

    # ── 自动扫描 ─────────────────────────────────────────────

    def scan(self, force: bool = False) -> Dict[str, bool]:
        """自动扫描所有硬件设备

        对每个探测规则:
          1. 尝试导入探测模块
          2. 调用探测函数
          3. 检查结果
          4. 找到 → 注册设备 + 分配驱动
          5. 未找到 → 检查是否有可选标记 或 使用备用驱动
        """
        results: Dict[str, bool] = {}
        new_devices_count = 0

        for probe in self._probes:
            device_id = probe.device_id
            existing = self._devices.get(device_id)

            if existing and existing.status == "ready" and not force:
                results[device_id] = True
                continue

            found = self._run_probe(probe)

            if found:
                driver_name = probe.on_found.get("driver", "")
                self._register_or_update(device_id, probe, driver_name,
                                          status="ready")
                results[device_id] = True
                new_devices_count += 1
                logger.info("  探测到: %s (驱动=%s)", device_id, driver_name)
            else:
                fallback = probe.on_not_found.get("fallback")
                optional = probe.on_not_found.get("optional", False)
                if fallback:
                    self._register_or_update(device_id, probe, fallback,
                                              status="fallback")
                    results[device_id] = False
                    logger.info("  未找到 %s, 使用备用: %s", device_id, fallback)
                elif optional:
                    results[device_id] = False
                    logger.debug("  跳过可选设备: %s", device_id)
                else:
                    results[device_id] = False

        self._scan_time = time.time()
        logger.info("自动扫描完成: %d个设备, %d个新发现",
                     len(results), new_devices_count)
        return results

    def _run_probe(self, probe: ProbeRule) -> bool:
        try:
            mod = importlib.import_module(probe.probe_module)
        except ImportError:
            return False

        try:
            fn = getattr(mod, probe.probe_call)
        except Exception:
            return False

        try:
            args = [getattr(mod, a) if isinstance(a, str) and a.startswith("cv2.") else a
                     for a in probe.probe_args]
            result = fn(*args)
        except Exception:
            return False

        if probe.check:
            try:
                checker = getattr(result, probe.check)
                check_result = checker(*probe.check_args) if probe.check_args else checker()
                return bool(check_result)
            except Exception:
                return False

        return result is not None and result is not False

    def _register_or_update(self, device_id: str, probe: ProbeRule,
                              driver_name: str, status: str):
        driver_def = self._drivers.get(driver_name)
        params = {}
        if driver_def:
            params = dict(driver_def.default_params)

        if device_id in self._devices:
            entry = self._devices[device_id]
            entry.driver = driver_name
            entry.status = status
            if params:
                entry.params.update({k: v for k, v in params.items()
                                      if k not in entry.params})
        else:
            self._devices[device_id] = DeviceEntry(
                device_id=device_id,
                category=driver_def.category if driver_def else "unknown",
                driver=driver_name,
                status=status,
                params=params,
            )

        self.hal.register_device(device_id, {
            "category": self._devices[device_id].category,
            "driver": driver_name,
            "status": status,
            "params": self._devices[device_id].params,
        })

    # ── 环境配置切换 ─────────────────────────────────────────
    # [DEAD 2026-11-10] 昼夜切换真源已移至 UnifiedHardwarePool._check_schedule_switch()
    # （配置在 camera.schedule，system.yaml）。以下两个函数全仓 0 调用方，
    # 保留仅防外部引用断裂，不再作为切换决策入口。

    def set_profile(self, profile_name: str) -> Dict[str, Any]:
        """[DEAD] 切换到指定环境配置 (如 'nighttime') — 已由 pool camera.schedule 取代

        夜间模式:
          - 摄像头: gain x2, exposure x0.5, denoise
          - 麦克风: gain x1.5, noise_suppression
          - 扬声器: volume x0.65
        """
        profile = self._profiles.get(profile_name)
        if not profile:
            logger.warning("未知环境配置: %s", profile_name)
            return {}

        self._active_profile = profile_name
        adjustments = profile.get("adjustments", {})
        applied: Dict[str, Any] = {}

        for category, params in adjustments.items():
            devices = [d for d in self._devices.values()
                        if d.category == category]
            for dev in devices:
                dev.params.update(params)
                applied[dev.device_id] = params

        logger.info("环境配置切换: %s (%d个设备已调整)", profile_name,
                     len(applied))
        return applied

    def detect_environment(self) -> Optional[str]:
        """[DEAD] 自动检测当前环境条件并切换 — 已由 pool camera.schedule 取代

        根据当前时间判断:
          20:00 ~ 06:00 → "nighttime"
          06:00 ~ 20:00 → "daytime"
        """
        hour = time.localtime().tm_hour
        nighttime = self._profiles.get("nighttime", {})
        conditions = nighttime.get("conditions", {})
        hour_range = conditions.get("hour_range", [20, 6])

        if hour >= hour_range[0] or hour < hour_range[1]:
            return self.set_profile("nighttime") and "nighttime"
        return "daytime"

    # ── 设备获取 ─────────────────────────────────────────────

    def get(self, identifier: str) -> Any:
        """按 device_id 获取驱动的实际实例 (自动初始化)"""
        # 按名称
        entry = self._devices.get(identifier)
        # 按类别 (取第一个 ready 的)
        if not entry:
            for dev in self._devices.values():
                if dev.category == identifier and dev.status in ("ready", "probed"):
                    entry = dev
                    break
        if not entry:
            return None

        if entry._driver_instance is not None:
            return entry._driver_instance

        instance = self._instantiate_driver(entry)
        entry._driver_instance = instance
        entry._available = instance is not None
        return instance

    def get_all(self, category: str = None) -> List[DeviceEntry]:
        if category:
            return [d for d in self._devices.values()
                     if d.category == category]
        return list(self._devices.values())

    def _instantiate_driver(self, entry: DeviceEntry) -> Any:
        driver_def = self._drivers.get(entry.driver)
        if not driver_def or not driver_def.module:
            return None

        try:
            mod = importlib.import_module(driver_def.module)
        except ImportError:
            logger.debug("驱动模块不可用: %s", driver_def.module)
            return None

        if driver_def.class_ is None:
            return mod

        try:
            cls = mod
            for part in driver_def.class_.split("."):
                if isinstance(cls, dict):
                    cls = cls[part]
                else:
                    cls = getattr(cls, part, None)

            if cls is None:
                return None

            init_args = []
            for a in driver_def.init_args:
                if isinstance(a, str) and "." in a:
                    parts = a.split(".")
                    if parts[0] == driver_def.module:
                        resolved = mod
                        for p in parts[1:]:
                            resolved = getattr(resolved, p, None) if resolved else None
                    else:
                        resolved = mod
                        for p in parts:
                            resolved = getattr(resolved, p, None) if resolved else None
                    init_args.append(resolved if resolved is not None else a)
                else:
                    init_args.append(a)

            if callable(cls):
                instance = cls(*init_args)
            else:
                instance = cls

            # 应用参数
            if entry.params:
                for k, v in entry.params.items():
                    if hasattr(instance, k):
                        try:
                            setattr(instance, k, v)
                        except Exception as e:
                            logger.debug("_instantiate_driver 操作失败: %s", e)

            return instance
        except Exception as e:
            logger.debug("驱动实例化失败 %s: %s", entry.driver, str(e)[:60])
            return None

    # ── 设备管理 ─────────────────────────────────────────────

    def register(self, device_id: str, category: str, driver: str,
                  params: Dict = None) -> DeviceEntry:
        entry = DeviceEntry(
            device_id=device_id,
            category=category,
            driver=driver,
            status="manual",
            params=params or {},
        )
        self._devices[device_id] = entry
        self.hal.register_device(device_id, {
            "category": category, "driver": driver,
            "status": "manual",
        })
        logger.info("手动注册设备: %s (%s)", device_id, category)
        return entry

    def unregister(self, device_id: str) -> bool:
        if device_id not in self._devices:
            return False
        del self._devices[device_id]
        self.hal.unregister_device(device_id)
        logger.info("注销设备: %s", device_id)
        return True

    def status(self) -> Dict[str, Any]:
        return {
            "total_devices": len(self._devices),
            "ready": sum(1 for d in self._devices.values()
                          if d.status == "ready"),
            "fallback": sum(1 for d in self._devices.values()
                             if d.status == "fallback"),
            "optional": sum(1 for d in self._devices.values()
                            if d.status == "optional"),
            "profile": self._active_profile,
            "scan_time": self._scan_time,
            "devices": {k: {
                "category": v.category, "driver": v.driver,
                "status": v.status, "available": v._available,
            } for k, v in self._devices.items()},
        }

    def save_config(self):
        """将当前状态写回 hardware_registry.yaml"""
        devices_list = []
        for entry in self._devices.values():
            devices_list.append({
                "device_id": entry.device_id,
                "category": entry.category,
                "driver": entry.driver,
                "index": entry.index,
                "status": entry.status,
                "params": entry.params,
                "capabilities": entry.capabilities,
                "hotplug": entry.hotplug,
                "metadata": entry.metadata,
            })
        self._config["devices"] = devices_list
        self._config["meta"]["last_scan"] = time.strftime(
            "%Y-%m-%d %H:%M:%S")

        with open(self._config_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self._config, f, allow_unicode=True,
                           default_flow_style=False, sort_keys=False)
        logger.info("硬件注册表已保存: %d设备", len(devices_list))


__all__ = [
    "HardwareRegistry", "DeviceEntry", "DriverDef", "ProbeRule",
]
