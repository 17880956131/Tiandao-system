# -*- coding: utf-8 -*-
"""
传感器接口 - HAL层（L0_0_adapters/hardware/sensor.py）

实现实际的传感器读取功能，使用psutil库。
支持电池、CPU、内存、磁盘、网络、温度等系统传感器。
对于没有硬件的传感器（陀螺仪、加速度计），提供模拟数据——[规则R 2026-10-08]
此属「设计即模拟」（无硬件时的传感器仿真），显式声明 mode: simulation；
返回数据带 simulated=True 标记，调用方可见，不伪装真实输出。

架构：
    操作系统内核（传感器数据） → HAL(sensor.py) → 持续感知引擎 → 全脑模型
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# 延迟导入psutil
_psutil = None


def _get_psutil():
    """延迟导入psutil"""
    global _psutil
    if _psutil is None:
        try:
            import psutil
            _psutil = psutil
        except ImportError:
            logger.warning("psutil未安装，系统传感器功能受限")
            _psutil = False
    return _psutil if _psutil is not False else None


class SensorManager:
    """传感器管理器（HAL层）

    统一的传感器访问接口，支持系统传感器和模拟传感器。
    """

    # 传感器类型常量
    SENSOR_BATTERY = "battery"
    SENSOR_CPU = "cpu"
    SENSOR_MEMORY = "memory"
    SENSOR_DISK = "disk"
    SENSOR_NETWORK = "network"
    SENSOR_TEMPERATURE = "temperature"
    SENSOR_ACCELEROMETER = "accelerometer"
    SENSOR_GYROSCOPE = "gyroscope"
    SENSOR_MAGNETOMETER = "magnetometer"
    SENSOR_TOUCHSCREEN = "touchscreen"
    SENSOR_TOUCHPAD = "touchpad"
    SENSOR_LIGHT = "light"
    SENSOR_PROXIMITY = "proximity"

    def __init__(self):
        self.sensors: Dict[str, Dict[str, Any]] = {}
        self.readings: Dict[str, Dict[str, Any]] = {}
        self._simulation_enabled = True  # [规则R] 无硬件时启用模拟（mode: simulation，数据带 simulated 标记）
        self._simulation_time = 0.0

        # 自动注册可用的系统传感器
        self._auto_register_system_sensors()

        logger.info("传感器管理器初始化完成: %d个传感器", len(self.sensors))

    def _auto_register_system_sensors(self):
        """自动注册可用的系统传感器"""
        psutil = _get_psutil()

        # 电池传感器
        if psutil is not None:
            try:
                battery = psutil.sensors_battery()
                if battery is not None:
                    self.register_sensor("battery", self.SENSOR_BATTERY, source="system")
                    logger.info("注册电池传感器")
            except Exception as e:
                logger.debug("系统传感器注册失败: %s", e)

            # CPU传感器
            try:
                self.register_sensor("cpu", self.SENSOR_CPU, source="system")
                logger.info("注册CPU传感器")
            except Exception as e:
                logger.debug("系统传感器注册失败: %s", e)

            # 内存传感器
            try:
                self.register_sensor("memory", self.SENSOR_MEMORY, source="system")
                logger.info("注册内存传感器")
            except Exception as e:
                logger.debug("系统传感器注册失败: %s", e)

            # 磁盘传感器
            try:
                self.register_sensor("disk", self.SENSOR_DISK, source="system")
                logger.info("注册磁盘传感器")
            except Exception as e:
                logger.debug("系统传感器注册失败: %s", e)

            # 网络传感器
            try:
                self.register_sensor("network", self.SENSOR_NETWORK, source="system")
                logger.info("注册网络传感器")
            except Exception as e:
                logger.debug("系统传感器注册失败: %s", e)

            # 温度传感器
            try:
                temps = psutil.sensors_temperatures()
                if temps:
                    self.register_sensor("temperature", self.SENSOR_TEMPERATURE, source="system")
                    logger.info("注册温度传感器")
            except Exception as e:
                logger.debug("系统传感器注册失败: %s", e)

        # 模拟传感器（无硬件时）
        if self._simulation_enabled:
            simulated_sensors = [
                ("accelerometer", self.SENSOR_ACCELEROMETER),
                ("gyroscope", self.SENSOR_GYROSCOPE),
                ("magnetometer", self.SENSOR_MAGNETOMETER),
                ("light", self.SENSOR_LIGHT),
                ("proximity", self.SENSOR_PROXIMITY),
            ]
            for sid, stype in simulated_sensors:
                self.register_sensor(sid, stype, source="simulated")
                logger.debug("注册模拟传感器: %s", sid)

    def register_sensor(
        self,
        sensor_id: str,
        sensor_type: str,
        source: str = "unknown",
    ) -> bool:
        """注册传感器

        Args:
            sensor_id: 传感器ID
            sensor_type: 传感器类型
            source: 数据来源（system/simulated/external）

        Returns:
            bool: 是否成功
        """
        self.sensors[sensor_id] = {
            'type': sensor_type,
            'source': source,
            'status': 'ready',
            'last_reading': None,
            'read_count': 0,
        }
        logger.info("注册传感器: %s (%s, source=%s)", sensor_id, sensor_type, source)
        return True

    def unregister_sensor(self, sensor_id: str):
        """注销传感器"""
        if sensor_id in self.sensors:
            del self.sensors[sensor_id]
            if sensor_id in self.readings:
                del self.readings[sensor_id]
            logger.info("注销传感器: %s", sensor_id)

    def read_sensor(self, sensor_id: str) -> Optional[Dict[str, Any]]:
        """读取传感器数据

        Args:
            sensor_id: 传感器ID

        Returns:
            Optional[Dict]: 传感器读数
        """
        if sensor_id not in self.sensors:
            return None

        sensor_info = self.sensors[sensor_id]
        sensor_type = sensor_info['type']
        source = sensor_info['source']

        if source == "system":
            reading = self._read_system_sensor(sensor_id, sensor_type)
        elif source == "simulated":
            reading = self._read_simulated_sensor(sensor_id, sensor_type)
        else:
            reading = self._read_external_sensor(sensor_id, sensor_type)

        if reading is not None:
            reading['sensor_id'] = sensor_id
            reading['type'] = sensor_type
            reading['source'] = source
            reading['timestamp'] = time.time()

            self.readings[sensor_id] = reading
            self.sensors[sensor_id]['last_reading'] = reading
            self.sensors[sensor_id]['read_count'] += 1

        return reading

    def _read_system_sensor(
        self, sensor_id: str, sensor_type: str
    ) -> Optional[Dict[str, Any]]:
        """读取系统传感器（psutil）"""
        psutil = _get_psutil()
        if psutil is None:
            return None

        try:
            if sensor_type == self.SENSOR_BATTERY:
                battery = psutil.sensors_battery()
                if battery is None:
                    return None
                return {
                    'percent': battery.percent,
                    'power_plugged': battery.power_plugged,
                    'secs_left': battery.secsleft if hasattr(battery, 'secsleft') else None,
                    'unit': 'percent',
                }

            elif sensor_type == self.SENSOR_CPU:
                cpu_percent = psutil.cpu_percent(interval=0.1)
                cpu_freq = psutil.cpu_freq()
                cpu_count = psutil.cpu_count()
                return {
                    'percent': cpu_percent,
                    'frequency_mhz': cpu_freq.current if cpu_freq else 0,
                    'core_count': cpu_count,
                    'unit': 'percent',
                }

            elif sensor_type == self.SENSOR_MEMORY:
                mem = psutil.virtual_memory()
                return {
                    'total_gb': round(mem.total / (1024**3), 2),
                    'used_gb': round(mem.used / (1024**3), 2),
                    'available_gb': round(mem.available / (1024**3), 2),
                    'percent': mem.percent,
                    'unit': 'percent',
                }

            elif sensor_type == self.SENSOR_DISK:
                disk = psutil.disk_usage('/')
                return {
                    'total_gb': round(disk.total / (1024**3), 2),
                    'used_gb': round(disk.used / (1024**3), 2),
                    'free_gb': round(disk.free / (1024**3), 2),
                    'percent': disk.percent,
                    'unit': 'percent',
                }

            elif sensor_type == self.SENSOR_NETWORK:
                net = psutil.net_io_counters()
                return {
                    'bytes_sent': net.bytes_sent,
                    'bytes_recv': net.bytes_recv,
                    'packets_sent': net.packets_sent,
                    'packets_recv': net.packets_recv,
                    'unit': 'bytes',
                }

            elif sensor_type == self.SENSOR_TEMPERATURE:
                temps = psutil.sensors_temperatures()
                if not temps:
                    return None
                result = {}
                for name, entries in temps.items():
                    result[name] = [
                        {'label': e.label, 'current': e.current, 'high': e.high, 'critical': e.critical}
                        for e in entries
                    ]
                return {'temperatures': result, 'unit': 'celsius'}

        except Exception as e:
            logger.debug("读取系统传感器失败 %s: %s", sensor_id, e)

        return None

    def _read_simulated_sensor(
        self, sensor_id: str, sensor_type: str
    ) -> Optional[Dict[str, Any]]:
        """读取模拟传感器数据（[规则R] 设计即模拟：无硬件传感器仿真，数据带 simulated 标记）"""
        self._simulation_time += 0.1
        t = self._simulation_time

        try:
            if sensor_type == self.SENSOR_ACCELEROMETER:
                # 模拟重力+轻微运动
                return {
                    'x': np.sin(t) * 0.1,
                    'y': np.cos(t) * 0.1,
                    'z': 9.8 + np.sin(t * 2) * 0.05,
                    'unit': 'm/s^2',
                    'simulated': True,
                }

            elif sensor_type == self.SENSOR_GYROSCOPE:
                return {
                    'x': np.sin(t * 1.5) * 0.01,
                    'y': np.cos(t * 1.5) * 0.01,
                    'z': np.sin(t) * 0.02,
                    'unit': 'rad/s',
                    'simulated': True,
                }

            elif sensor_type == self.SENSOR_MAGNETOMETER:
                return {
                    'x': 20 + np.sin(t) * 5,
                    'y': 30 + np.cos(t) * 5,
                    'z': 40 + np.sin(t * 0.5) * 3,
                    'unit': 'uT',
                    'simulated': True,
                }

            elif sensor_type == self.SENSOR_LIGHT:
                return {
                    'lux': 200 + np.sin(t * 0.3) * 100,
                    'unit': 'lux',
                    'simulated': True,
                }

            elif sensor_type == self.SENSOR_PROXIMITY:
                return {
                    'distance_cm': 10 + np.abs(np.sin(t * 0.5)) * 20,
                    'unit': 'cm',
                    'simulated': True,
                }

        except Exception as e:
            logger.debug("读取模拟传感器失败 %s: %s", sensor_id, e)

        return None

    def _read_external_sensor(
        self, sensor_id: str, sensor_type: str
    ) -> Optional[Dict[str, Any]]:
        """读取外部传感器数据（预留接口）"""
        # 预留：未来可接入外部硬件传感器
        return {'value': 0.0, 'unit': 'raw', 'simulated': False}

    def read_all(self) -> Dict[str, Dict[str, Any]]:
        """读取所有传感器数据"""
        results = {}
        for sid in self.sensors:
            reading = self.read_sensor(sid)
            if reading is not None:
                results[sid] = reading
        return results

    def read_by_type(self, sensor_type: str) -> List[Dict[str, Any]]:
        """按类型读取传感器数据"""
        results = []
        for sid, info in self.sensors.items():
            if info['type'] == sensor_type:
                reading = self.read_sensor(sid)
                if reading is not None:
                    results.append(reading)
        return results

    def list_sensors(self) -> List[str]:
        """列出所有传感器ID"""
        return list(self.sensors.keys())

    def list_sensor_types(self) -> List[str]:
        """列出所有传感器类型"""
        return list(set(info['type'] for info in self.sensors.values()))

    def get_sensor_info(self, sensor_id: str) -> Optional[Dict[str, Any]]:
        """获取传感器信息"""
        return self.sensors.get(sensor_id)

    def get_reading_history(self, sensor_id: str) -> List[Dict]:
        """获取读数历史（当前只保留最新一条）"""
        if sensor_id in self.sensors:
            last = self.sensors[sensor_id].get('last_reading')
            return [last] if last else []
        return []

    def get_status(self) -> Dict[str, Any]:
        """获取传感器管理器状态"""
        system_count = sum(
            1 for info in self.sensors.values() if info['source'] == 'system'
        )
        simulated_count = sum(
            1 for info in self.sensors.values() if info['source'] == 'simulated'
        )
        return {
            'sensor_count': len(self.sensors),
            'system_sensors': system_count,
            'simulated_sensors': simulated_count,
            'sensor_ids': self.list_sensors(),
            'sensor_types': self.list_sensor_types(),
            'reading_count': len(self.readings),
            'psutil_available': _get_psutil() is not None,
        }

    def get_summary(self) -> str:
        """获取传感器摘要（用于日志/显示）"""
        status = self.get_status()
        lines = [
            "=" * 50,
            "传感器管理器状态",
            "=" * 50,
            f"总传感器数: {status['sensor_count']}",
            f"  系统传感器: {status['system_sensors']}",
            f"  模拟传感器: {status['simulated_sensors']}",
            f"传感器类型: {', '.join(status['sensor_types'])}",
            f"psutil可用: {status['psutil_available']}",
            "-" * 50,
        ]

        # 读取关键传感器
        for sid in ['battery', 'cpu', 'memory']:
            if sid in self.sensors:
                reading = self.read_sensor(sid)
                if reading:
                    if sid == 'battery':
                        lines.append(f"电池: {reading['percent']}% (插电={reading['power_plugged']})")
                    elif sid == 'cpu':
                        lines.append(f"CPU: {reading['percent']}% ({reading['core_count']}核)")
                    elif sid == 'memory':
                        lines.append(f"内存: {reading['used_gb']}/{reading['total_gb']}GB ({reading['percent']}%)")

        lines.append("=" * 50)
        return "\n".join(lines)


def create_sensor_manager() -> SensorManager:
    """创建传感器管理器实例（工厂函数）"""
    return SensorManager()


# [P988] 模块级全局单例——生产装配链路懒加载入口。
# 背景：SensorManager 此前为普通类，全 src/ 无任何生产实例化点（register_sensor
# 注册了 cpu/mem/disk/net/battery/temperature + 5 个模拟传感器，但从未被装配到
# 全脑感知链路）。本单例让 information_flow_mixin 构造 state["_perception"] 时
# 能拿到真实 psutil 硬件读数并注入感知帧，修"真通道假死"断点。
# 与 BaseSingleton 不同：本类在 __init__ 里跑 psutil 探测，模块级缓存避免重复注册。
_global_sensor_manager: Optional[SensorManager] = None
_global_sensor_manager_ts: float = 0.0


def get_global_sensor_manager() -> SensorManager:
    """获取全局 SensorManager 单例（懒加载，首次调用才跑 psutil 探测）。

    生产装配链路唯一合法实例化入口；调用方不要自行 new SensorManager()。
    """
    global _global_sensor_manager, _global_sensor_manager_ts
    if _global_sensor_manager is None:
        _global_sensor_manager = SensorManager()
        _global_sensor_manager_ts = time.time()
    return _global_sensor_manager


__all__ = ['SensorManager', 'create_sensor_manager', 'get_global_sensor_manager']
