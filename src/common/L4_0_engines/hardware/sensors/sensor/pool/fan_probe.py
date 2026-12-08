# -*- coding: utf-8 -*-
"""内感受（只读）— 风扇转速探测 fan_rpm()（P231 §5.1/§5.2-3，D3/D4 采集侧）

把整机风扇转速 rpm 作为最朴素的"呼吸速率"来源：
  [呼吸速率] = 风扇 rpm 归一化 ∈ [0,1]

途径（跨平台尽力而为，L8 优雅降级，失败即继续尝试下一途径）:
  - Windows: WMI OpenHardwareMonitor（SensorType='Fan'）/ WMI Win32_Fan.DesiredSpeed
  - Linux:   /sys/class/hwmon/hwmon*/fan*_input（rpm）

设计约束:
  - 严格只读：仅查询 OS 暴露的传感器接口，绝不下发任何控制/写操作（风扇主动控制属 D4 可选高风险项，本模块不做）。
  - 诚实标注：拿不到转速 → None，不伪造（无硬件就不该造数据）。
  - 默认关（Rule E）：是否接入由 configs/model/sensory/interoception.yaml 的 enabled 控制，默认 false（零回归）。
"""
from __future__ import annotations

import glob
import os
from typing import Any, Dict, Optional

from common.L1_0_definitions.brand import get_logger

logger = get_logger("interoception_fan")

DEFAULT_FAN_NORM_MAX_RPM = 6000.0


def _find_configs() -> str:
    """向上查找 configs 目录（至多 8 层），与 acquisition_registry 对齐。"""
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        cand = os.path.join(d, "configs")
        if os.path.isdir(cand):
            return cand
        d = os.path.dirname(d)
    return os.path.join(d, "configs")


def load_interoception_cfg() -> Dict[str, Any]:
    """读取 configs/model/sensory/interoception.yaml 的 interoception 段；异常 → {}（L8）。"""
    try:
        import yaml
        # [P327] 优先走配置路由（配置文件可能已迁移到子目录）；
        # 路由不可用时降级为向上查找（L8 自护，不崩）。
        cfg_path = ""
        try:
            from common.L3_0_base.config.config_router import (
                get_config_path as _get_cfg)
            cfg_path = _get_cfg("interoception", required=False) or ""
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时不阻断
            logger.debug("load_interoception_cfg 执行失败: %s", e)
            cfg_path = ""
        if not cfg_path:
            cfg_path = os.path.join(_find_configs(), "sensory", "interoception.yaml")
        data: Dict[str, Any] = {}
        if os.path.exists(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        return data.get("interoception", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("内感受配置读取失败（用缺省）: %s", str(e)[:80])
    return {}


def is_enabled() -> bool:
    """呼吸采集开关（默认 false，Rule E）。"""
    return bool(load_interoception_cfg().get("enabled", False))


def _fan_rpm_ohm(wmi_mod: Any) -> Optional[float]:
    """OpenHardwareMonitor 命名空间：取 SensorType='Fan' 的首个有效值。"""
    try:
        ohm = wmi_mod.WMI(namespace=r"root\OpenHardwareMonitor")
        for s in ohm.Sensor():
            try:
                if str(getattr(s, "SensorType", "")).lower() == "fan":
                    v = getattr(s, "Value", None)
                    if v is not None:
                        return float(v)
            except Exception as e:
                logger.warning("_fan_rpm_ohm 执行失败: %s", e)
                continue
    except Exception as e:
        logger.warning("_fan_rpm_ohm 执行失败: %s", e)
        return None
    return None


def _fan_rpm_windows() -> Optional[float]:
    """Windows 只读探测：OpenHardwareMonitor → Win32_Fan.DesiredSpeed。"""
    try:
        import wmi  # type: ignore
    except Exception as e:
        logger.warning("_fan_rpm_windows 执行失败: %s", e)
        wmi = None
    if wmi is not None:
        v = _fan_rpm_ohm(wmi)
        if v is not None:
            return v
        try:
            for fan in wmi.WMI().Win32_Fan():
                v = getattr(fan, "DesiredSpeed", None)
                if v:
                    return float(v)
        except Exception as e:
            logger.warning("_fan_rpm_windows 执行失败: %s", e)
    try:
        import win32com.client  # type: ignore
        locator = win32com.client.Dispatch("WbemScripting.SWbemLocator")
        svc = locator.ConnectServer(".", r"root\OpenHardwareMonitor")
        for s in svc.ExecQuery("SELECT SensorType,Value FROM Sensor"):
            try:
                if str(s.SensorType).lower() == "fan" and s.Value is not None:
                    return float(s.Value)
            except Exception as e:
                logger.warning("_fan_rpm_windows 执行失败: %s", e)
                continue
    except Exception as e:
        logger.warning("_fan_rpm_windows 执行失败: %s", e)
    return None


def _fan_rpm_linux() -> Optional[float]:
    """Linux 只读探测：/sys/class/hwmon/hwmon*/fan*_input（取最大有效值）。"""
    best: Optional[float] = None
    for path in glob.glob("/sys/class/hwmon/hwmon*/fan*_input"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                v = float(f.read().strip())
        except Exception as e:
            logger.warning("_fan_rpm_linux 执行失败: %s", e)
            continue
        if v >= 0 and (best is None or v > best):
            best = v
    return best


def fan_rpm() -> Optional[float]:
    """只读探测风扇转速（rpm）；不可用/失败 → None（诚实标注，不伪造）。"""
    probes = (_fan_rpm_windows, _fan_rpm_linux) if os.name == "nt" else (_fan_rpm_linux, _fan_rpm_windows)
    for probe in probes:
        try:
            v = probe()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("fan_rpm 执行失败: %s", e)
            v = None
        if v is not None and v >= 0:
            return float(v)
    return None


def fan_norm(rpm: Optional[float], max_rpm: Optional[float] = None) -> Optional[float]:
    """风扇 rpm → 归一化 [0,1]；None/非法 → None（诚实标注）。"""
    if rpm is None:
        return None
    try:
        r = float(rpm)
    except (TypeError, ValueError) as e:
        logger.warning("fan_norm 执行失败: %s", e)
        return None
    if r < 0:
        return None
    try:
        mx = float(max_rpm) if max_rpm else DEFAULT_FAN_NORM_MAX_RPM
    except (TypeError, ValueError) as e:
        logger.warning("fan_norm 执行失败: %s", e)
        mx = DEFAULT_FAN_NORM_MAX_RPM
    if mx <= 0:
        mx = DEFAULT_FAN_NORM_MAX_RPM
    return max(0.0, min(1.0, r / mx))


__all__ = [
    "DEFAULT_FAN_NORM_MAX_RPM",
    "fan_rpm",
    "fan_norm",
    "is_enabled",
    "load_interoception_cfg",
]
