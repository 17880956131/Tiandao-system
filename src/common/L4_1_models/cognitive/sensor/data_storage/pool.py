#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
传感器数据池
用于存储和管理从摄像头等传感器获取的数据
"""

import time
from typing import Dict, Any, List

from common.L3_0_base import BaseModule
from ._types import SensorData


class SensorDataPool(BaseModule):
    """.. deprecated:: P363
        此独立传感器数据池已迁移到全脑统一数据缓冲区：
        `src/common/L4_0_engines/training/whole_brain/whole_brain_data_buffer.py`
        请使用 WholeBrainDataBuffer。
        本类仅作为算法参考保留，不要再使用。
    """
    """
    传感器数据池
    """

    def __init__(self, max_size: int = 1000):
        """
        初始化数据池

        Args:
          max_size: 数据池最大容量
        """
        self.data = []
        self.max_size = max_size
        self.lock = None  # 可以添加线程锁以支持多线程

    def add_data(self, data: SensorData):
        """
        添加数据

        Args:
          data: 传感器数据
        """
        self.data.append(data)
        if len(self.data) > self.max_size:
            self.data.pop(0)

    def get_latest_data(self, count: int = 10) -> List[SensorData]:
        """
        获取最新数据

        Args:
          count: 获取数据的数量

        Returns:
          List[SensorData]: 最新的数据列表
        """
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
        filtered_data = [d for d in self.data if d.source == source]
        return filtered_data[-count:]

    def clear(self):
        """
        清空数据
        """
        self.data = []

    def get_stats(self) -> Dict[str, Any]:
        """
        获取数据池统计信息

        Returns:
          Dict[str, Any]: 统计信息
        """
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
            "latest_timestamp": self.data[-1].timestamp if self.data else None
        }


def create_sensor_data_pool(max_size: int = 1000) -> SensorDataPool:
    """
    创建传感器数据池实例

    Args:
      max_size: 数据池最大容量

    Returns:
      SensorDataPool: 传感器数据池实例
    """
    return SensorDataPool(max_size)
