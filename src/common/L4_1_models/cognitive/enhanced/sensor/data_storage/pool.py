#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强型传感器数据池
用于存储和管理从摄像头等传感器获取的数据
解决多模块调用硬件冲突问题
"""

import threading
from typing import Dict, Any, List, Optional, Callable

from common.L3_0_base import BaseModule
from ._types import SensorData


class EnhancedSensorDataPool(BaseModule):
    """.. deprecated:: P363
        此独立传感器数据池已迁移到全脑统一数据缓冲区：
        `src/common/L4_0_engines/training/whole_brain/whole_brain_data_buffer.py`
        请使用 WholeBrainDataBuffer。
        本类仅作为算法参考保留，不要再使用。
    """
    """
    增强型传感器数据池
    """

    def __init__(self, max_size: int = 1000):
        """
        初始化数据池

        Args:
            max_size: 数据池最大容量
        """
        self.data = []
        self.max_size = max_size
        self.lock = threading.RLock()
        self.hardware_locks = {}
        self.permissions = {}
        self.data_processors = {}
        self.subscribers = {}

    def add_data(self, data: SensorData):
        """
        添加数据

        Args:
            data: 传感器数据
        """
        with self.lock:
            self.data.append(data)
            if len(self.data) > self.max_size:
                self.data.pop(0)
            self._notify_subscribers(data)

    def get_latest_data(self, count: int = 10) -> List[SensorData]:
        """
        获取最新数据

        Args:
            count: 获取数据的数量

        Returns:
            List[SensorData]: 最新的数据列表
        """
        with self.lock:
            return self.data[-count:]

    def get_data_by_type(self, data_type: str, count: int = 10) -> List[SensorData]:
        """
        根据数据类型获取数据

        Args:
            data_type: 数据类型
            count: 获取数据的数量

        Returns:
            List[SensorData]: 符合条件的数据列表
        """
        with self.lock:
            filtered_data = [d for d in self.data if d.data_type == data_type]
            return filtered_data[-count:]

    def get_data_by_source(self, source: str, count: int = 10) -> List[SensorData]:
        """
        根据数据来源获取数据

        Args:
            source: 数据来源
            count: 获取数据的数量

        Returns:
            List[SensorData]: 符合条件的数据列表
        """
        with self.lock:
            filtered_data = [d for d in self.data if d.source == source]
            return filtered_data[-count:]

    def clear(self):
        """
        清空数据
        """
        with self.lock:
            self.data = []

    def get_stats(self) -> Dict[str, Any]:
        """
        获取数据池统计信息

        Returns:
            Dict[str, Any]: 统计信息
        """
        with self.lock:
            data_types = {},
            sources = {}

            for d in self.data:
                if d.data_type not in data_types:
                    data_types[d.data_type] = 0
                data_types[d.data_type] += 1

                if d.source not in sources:
                    sources[d.source] = 0
                sources[d.source] += 1

            return {
                "total_data": len(self.data),
                "max_size": self.max_size,
                "data_types": data_types,
                "sources": sources,
                "latest_timestamp": self.data[-1].timestamp if self.data else None,
                "hardware_devices": list(self.hardware_locks.keys()),
                "subscribers": list(self.subscribers.keys())
            }

    def acquire_hardware(self, hardware_id: str, module_id: str, timeout: float = 5.0) -> bool:
        """
        获取硬件设备的使用权

        Args:
            hardware_id: 硬件设备ID
            module_id: 模块ID
            timeout: 超时时间(秒)

        Returns:
            bool: 是否成功获取
        """
        if not self._check_permission(module_id, hardware_id):
            return False

        if hardware_id not in self.hardware_locks:
            with self.lock:
                if hardware_id not in self.hardware_locks:
                    self.hardware_locks[hardware_id] = threading.RLock()

        lock = self.hardware_locks[hardware_id]
        return lock.acquire(timeout=timeout)

    def release_hardware(self, hardware_id: str):
        """
        释放硬件设备的使用权

        Args:
            hardware_id: 硬件设备ID
        """
        if hardware_id in self.hardware_locks:
            lock = self.hardware_locks[hardware_id]
            if lock._is_owned():
                lock.release()

    def set_permission(self, module_id: str, hardware_id: str, permission: bool):
        """
        设置模块对硬件的权限

        Args:
            module_id: 模块ID
            hardware_id: 硬件设备ID
            permission: 是否允许访问
        """
        with self.lock:
            if module_id not in self.permissions:
                self.permissions[module_id] = {}
            self.permissions[module_id][hardware_id] = permission

    def _check_permission(self, module_id: str, hardware_id: str) -> bool:
        """
        检查模块是否有硬件访问权限

        Args:
            module_id: 模块ID
            hardware_id: 硬件设备ID

        Returns:
            bool: 是否有权限
        """
        with self.lock:
            if module_id not in self.permissions:
                return True
            if hardware_id not in self.permissions[module_id]:
                return True
            return self.permissions[module_id][hardware_id]

    def register_data_processor(self, data_type: str, processor: Callable[[SensorData], SensorData]):
        """
        注册数据处理器

        Args:
            data_type: 数据类型
            processor: 数据处理函数
        """
        with self.lock:
            self.data_processors[data_type] = processor

    def process_data(self, data: SensorData) -> SensorData:
        """
        处理数据

        Args:
            data: 原始数据

        Returns:
            SensorData: 处理后的数据
        """
        with self.lock:
            if data.data_type in self.data_processors:
                return self.data_processors[data.data_type](data)
            return data

    def subscribe(self, subscriber_id: str, callback: Callable[[SensorData], None], data_type: Optional[str] = None):
        """
        订阅数据

        Args:
            subscriber_id: 订阅者ID
            callback: 回调函数
            data_type: 数据类型(可选)
        """
        with self.lock:
            if subscriber_id not in self.subscribers:
                self.subscribers[subscriber_id] = []
            self.subscribers[subscriber_id].append((callback, data_type))

    def unsubscribe(self, subscriber_id: str):
        """
        取消订阅

        Args:
            subscriber_id: 订阅者ID
        """
        with self.lock:
            if subscriber_id in self.subscribers:
                del self.subscribers[subscriber_id]

    def _notify_subscribers(self, data: SensorData):
        """
        通知订阅者

        Args:
            data: 新数据
        """
        for subscriber_id, callbacks in self.subscribers.items():
            for callback, data_type in callbacks:
                if data_type is None or data.data_type == data_type:
                    try:
                        callback(data)
                    except Exception as e:
                        print(
                            f"Error notifying subscriber {subscriber_id}: {e}")


class ChineseEnhancedSensorDataPool(EnhancedSensorDataPool):
    """
    支持中文处理的增强型传感器数据池
    """

    def __init__(self, max_size: int = 1000):
        """
        初始化中文增强型数据池

        Args:
            max_size: 数据池最大容量
        """
        super().__init__(max_size)
        self._register_chinese_processors()

    def _register_chinese_processors(self):
        """
        注册中文处理相关的数据处理器
        """
        def process_chinese_text(data: SensorData) -> SensorData:
            """处理中文文本数据"""
            if isinstance(data.data, str):
                data.metadata['is_chinese'] = self._is_chinese_text(data.data)
            return data

        def process_chinese_ocr(data: SensorData) -> SensorData:
            """处理中文OCR结果"""
            if isinstance(data.data, dict) and 'text' in data.data:
                text = data.data['text']
                data.metadata['is_chinese'] = self._is_chinese_text(text)
                data.metadata['chinese_char_count'] = self._count_chinese_chars(
                    text)
            return data

        self.register_data_processor('text', process_chinese_text)
        self.register_data_processor('ocr', process_chinese_ocr)

    def _is_chinese_text(self, text: str) -> bool:
        """
        判断文本是否包含中文

        Args:
            text: 文本

        Returns:
            bool: 是否包含中文
        """
        for char in text:
            if '\u4e00' <= char <= '\u9fff':
                return True
        return False

    def _count_chinese_chars(self, text: str) -> int:
        """
        统计文本中的中文字符数量

        Args:
            text: 文本

        Returns:
            int: 中文字符数量
        """
        count = 0
        for char in text:
            if '\u4e00' <= char <= '\u9fff':
                count += 1
        return count

    def get_chinese_data(self, count: int = 10) -> List[SensorData]:
        """
        获取包含中文的数据

        Args:
            count: 获取数据的数量

        Returns:
            List[SensorData]: 包含中文的数据列表
        """
        with self.lock:
            chinese_data = []
            for d in reversed(self.data):
                if len(chinese_data) >= count:
                    break
                if d.metadata.get('is_chinese', False):
                    chinese_data.append(d)
            return list(reversed(chinese_data))


def create_enhanced_sensor_data_pool(max_size: int = 1000) -> EnhancedSensorDataPool:
    """
    创建增强型传感器数据池实例

    Args:
        max_size: 数据池最大容量

    Returns:
        EnhancedSensorDataPool: 增强型传感器数据池实例
    """
    return EnhancedSensorDataPool(max_size)


def create_chinese_enhanced_sensor_data_pool(max_size: int = 1000) -> ChineseEnhancedSensorDataPool:
    """
    创建支持中文处理的增强型传感器数据池实例

    Args:
        max_size: 数据池最大容量

    Returns:
        ChineseEnhancedSensorDataPool: 支持中文处理的增强型传感器数据池实例
    """
    return ChineseEnhancedSensorDataPool(max_size)
