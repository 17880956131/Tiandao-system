# -*- coding: utf-8 -*-
"""
P45-P0 传感器采集器注册表（Sensor Acquisition Registry）

机器狗二开教训映射：加传感器要大改整套代码 = 采集执行层硬编码。
本项目审计：设备/驱动/订阅/传输层已配置驱动，采集执行层
（UnifiedHardwarePool 手写 _capture_* 方法）仍硬编码——"加一个传感器"
要碰 pool.py 采集方法 + SensorType 枚举 + 编码器。

本补丁把采集执行层配置驱动化（configs/model/sensory/sensor_acquisition.yaml）：
  - builtin 传感器 = 原采集循环驱动（登记/审计用，零回归，不额外起线程）
  - virtual 传感器 = 内置 mock 采集器（RandomSensorDriver，_simulated 标注 L10）
  - module  传感器 = 动态导入第三方采集器（对象实现 read() -> 数据）→ 独立线程

**加传感器 = 新增一行配置 + 提供 read() 采集器模块，核心零改动。**
L8：注册表禁用/加载失败/采集器缺失 → 不启动，原采集循环不受影响。
"""

from __future__ import annotations

import importlib
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("sensor_acquisition_registry")

_CFG_ATTR = "_sensor_acq_cfg"
_THREADS_ATTR = "_sensor_registry_threads"
_TYPE_MAP_ATTR = "_sensor_type_map"


def _find_configs() -> str:
    """向上查找 configs 目录（与项目配置路径约定一致）"""
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        cand = os.path.join(d, "configs")
        if os.path.isdir(cand):
            return cand
        d = os.path.dirname(d)
    return os.path.join(d, "configs")


def load_sensor_acquisition_cfg() -> Dict[str, Any]:
    """读取 configs/model/sensory/sensor_acquisition.yaml（L8：失败 → 空配置）"""
    try:
        import yaml
        # [P327] 优先走配置路由（配置文件可能已迁移到子目录）；
        # 路由不可用时降级为向上查找（L8 自护，不崩）。
        cfg_path = ""
        try:
            from common.L3_0_base.config.config_router import (
                get_config_path as _get_cfg)
            cfg_path = _get_cfg("sensor_acquisition", required=False) or ""
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时不阻断
            logger.debug("load_sensor_acquisition_cfg 执行失败: %s", e)
            cfg_path = ""
        if not cfg_path:
            cfg_path = os.path.join(_find_configs(), "sensory", "sensor_acquisition.yaml")
        if os.path.exists(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("sensor_acquisition", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("P45 注册表配置读取失败: %s", str(e)[:80])
    return {}


class RandomSensorDriver:
    """内置虚拟采集器：按 data_type/shape 生成随机帧（mock，_simulated 标注 L10）"""

    def __init__(self, data_type: str = "image", shape: Optional[List[int]] = None,
                 seed: int = 0):
        self.data_type = data_type
        self.shape = tuple(int(x) for x in (shape or [64]))
        self._rng = np.random.RandomState(seed)

    def read(self) -> Any:
        if self.data_type == "image":
            return self._rng.randint(0, 255, self.shape, dtype=np.uint8)
        if self.data_type == "audio":
            return (self._rng.randn(*self.shape) * 0.1).astype(np.float32)
        return self._rng.randn(*self.shape).astype(np.float32)


def _build_module_driver(acq: Dict[str, Any]) -> Any:
    """动态导入采集器模块 → factory() 返回 read() 对象"""
    module_path = acq.get("module") or ""
    factory = acq.get("factory") or ""
    if not module_path or not factory:
        raise ValueError("module 模式需配置 module+factory")
    mod = importlib.import_module(module_path)
    fn = getattr(mod, factory)
    return fn()


def _build_driver(sc: Dict[str, Any]) -> tuple:
    """构建采集器驱动：返回 (driver, simulated) 或 (None, False)（L8 跳过）"""
    acq = sc.get("acquisition", {}) or {}
    mode = acq.get("mode", "virtual")
    if mode == "module":
        try:
            return _build_module_driver(acq), False
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("P45 采集器 %s 模块加载失败(跳过): %s",
                           sc.get("sensor_id", "?"), str(e)[:80])
            return None, False
    try:
        return RandomSensorDriver(
            data_type=sc.get("data_type", "image"),
            shape=sc.get("shape", [64])), True
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_build_driver 执行失败: %s", e)
        return None, False


def _resolve_sensor_type(pool: Any, name: str) -> Any:
    """解析 sensor_type（已有枚举成员或 CUSTOM；映射缓存到 pool）"""
    type_map = getattr(pool, _TYPE_MAP_ATTR, None)
    if type_map is None:
        type_map = {}
        setattr(pool, _TYPE_MAP_ATTR, type_map)
    if name in type_map:
        return type_map[name]
    st = None
    try:
        from common.L4_0_engines.hardware.sensors.sensor.pool._types import SensorType
        st = SensorType(name)
    except Exception as e:  # noqa: BLE001 — 新类型 → CUSTOM
        logger.debug("_resolve_sensor_type 执行失败: %s", e)
        try:
            from common.L4_0_engines.hardware.sensors.sensor.pool._types import SensorType
            st = SensorType.CUSTOM
        except Exception as e:  # noqa: BLE001 — 极端降级
            logger.debug("_resolve_sensor_type 执行失败: %s", e)
            st = None
    type_map[name] = st
    return st


class RegistryCollector:
    """注册表采集器：独立线程 read → push（L8：异常降级/跳过不 crash）"""

    def __init__(self, pool: Any, sensor_id: str, topic: str,
                 rate_hz: float, driver: Any, simulated: bool = False,
                 fallback: Optional[str] = None, sensor_type: Any = None):
        self.pool = pool
        self.sensor_id = sensor_id
        self.topic = topic
        self.rate_hz = max(float(rate_hz), 0.1)
        self.driver = driver
        self.simulated = simulated
        self.fallback = fallback
        self.sensor_type = sensor_type
        self._stop = False
        self._thread: Optional[threading.Thread] = None
        self.push_count = 0
        self.error_count = 0

    def start(self):
        self._stop = False
        self._thread = threading.Thread(
            target=self._loop, daemon=True,
            name=f"sensor-acq:{self.sensor_id}")
        self._thread.start()
        logger.info("[P45] 注册表采集器 %s 启动 topic=%s @%.1fHz%s",
                    self.sensor_id, self.topic, self.rate_hz,
                    "(virtual)" if self.simulated else "")

    def stop(self):
        self._stop = True
        if self._thread is not None:
            try:
                self._thread.join(timeout=3)
            except Exception as e:  # noqa: BLE001
                logger.warning("stop 执行失败: %s", e)

    def _loop(self):
        interval = 1.0 / self.rate_hz
        while not self._stop and getattr(self.pool, "_running", False):
            t0 = time.time()
            try:
                data = self.driver.read()
                if data is not None and self.pool._pool is not None:
                    md = {"sensor": self.sensor_id}
                    if self.simulated:
                        md["_simulated"] = True  # L10 mock 标注纪律
                    self.pool._pool.push(
                        self.topic, data,
                        source=f"sensor-acquisition:{self.sensor_id}",
                        metadata=md, sensor_type=self.sensor_type)
                    self.push_count += 1
            except Exception as e:  # noqa: BLE001 — L8 单次失败不 crash
                self.error_count += 1
                if self.error_count <= 3:
                    logger.warning("[P45] 采集器 %s 读取异常: %s",
                                   self.sensor_id, str(e)[:80])
            time.sleep(max(interval - (time.time() - t0), 0.001))


def start_registry_acquisition(pool: Any) -> int:
    """启动注册表驱动的非内置采集器线程（L8：禁用/失败 → 0 不启动）

    Returns:
        启动的采集器线程数（builtin 不计数）
    """
    try:
        cfg = load_sensor_acquisition_cfg()
        if not cfg.get("enabled", True):
            return 0
        setattr(pool, _CFG_ATTR, cfg)
        threads = getattr(pool, _THREADS_ATTR, None)
        if threads is None:
            threads = {}
            setattr(pool, _THREADS_ATTR, threads)
        sensors = cfg.get("sensors", {}) or {}
        started = 0
        for sid, sc in sensors.items():
            if sc.get("builtin", False):
                continue  # 原采集循环驱动（零回归）
            topic = sc.get("topic", "")
            if not topic:
                continue
            driver, simulated = _build_driver(sc)
            if driver is None:
                continue  # L8 跳过（模块缺失/构建失败）
            col = RegistryCollector(
                pool, sid, topic,
                rate_hz=float(sc.get("rate_hz", 5)),
                driver=driver, simulated=simulated,
                fallback=sc.get("fallback"),
                sensor_type=_resolve_sensor_type(pool, sc.get("sensor_type", "")))
            threads[sid] = col
            col.start()
            started += 1
        if started:
            logger.info("[P45] 采集器注册表启动 %d 个新传感器采集线程", started)
        return started
    except Exception as e:  # noqa: BLE001 — L8 回退原采集
        logger.warning("[P45] 注册表采集启动失败(L8 回退原采集): %s", str(e)[:80])
        return 0


def stop_registry_acquisition(pool: Any) -> None:
    """停止注册表采集线程"""
    threads = getattr(pool, _THREADS_ATTR, None)
    if not threads:
        return
    for col in threads.values():
        try:
            col.stop()
        except Exception as e:  # noqa: BLE001
            logger.warning("stop_registry_acquisition 执行失败: %s", e)
    threads.clear()


def registry_status(pool: Any) -> Dict[str, Any]:
    """注册表状态（L13 审计）"""
    cfg = getattr(pool, _CFG_ATTR, None) or {}
    threads = getattr(pool, _THREADS_ATTR, None) or {}
    sensors = cfg.get("sensors", {}) or {}
    builtin = [sid for sid, sc in sensors.items() if sc.get("builtin", False)]
    return {
        "enabled": bool(cfg.get("enabled", False)),
        "registered": len(sensors),
        "builtin": builtin,
        "active_collectors": [
            {"sensor_id": sid, "topic": c.topic, "push_count": c.push_count,
             "error_count": c.error_count, "simulated": c.simulated}
            for sid, c in threads.items()],
    }


__all__ = ["load_sensor_acquisition_cfg", "start_registry_acquisition",
           "stop_registry_acquisition", "registry_status",
           "RegistryCollector", "RandomSensorDriver"]
