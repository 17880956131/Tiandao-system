# -*- coding: utf-8 -*-
"""
天道系统 — 数据清洗器
================================================
DataCleaner: 数据清洗管道

P349 系统全链路数据采集与清洗训练专项
创建时间：2026-09-20
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

_logger = logging.getLogger("DataCleaner")


class DataCleaner:
    """数据清洗器

    清洗管道：
    1. 去噪 — 去除异常值 / 平滑滤波
    2. 归一化 — 标准化到 [0, 1] 或 Z-score
    3. 缺失值填充 — 用前向填充或插值填充
    4. 特征工程 — 滑动窗口特征 / 统计特征
    """

    def __init__(self, config: Dict[str, Any] = None):
        """初始化数据清洗器

        Args:
            config: 清洗配置
        """
        self.config = config or {}
        self._enable_denoise = self.config.get('denoise', True)
        self._enable_normalize = self.config.get('normalize', True)
        self._enable_fill_missing = self.config.get('fill_missing', True)
        self._enable_feature_engineering = self.config.get('feature_engineering', True)

        # 统计信息（用于归一化）
        self._stats: Dict[str, Dict[str, float]] = {}

        _logger.info(
            "[DataCleaner] 初始化完成: denoise=%s, normalize=%s, fill_missing=%s, feature_engineering=%s",
            self._enable_denoise,
            self._enable_normalize,
            self._enable_fill_missing,
            self._enable_feature_engineering,
        )

    def denoise(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """去噪 — 去除异常值

        Args:
            data: 原始数据

        Returns:
            去噪后的数据
        """
        if not self._enable_denoise:
            return data

        # 简单的异常值检测：如果值超出 [0, 100]，则认为是异常值
        # 这里只做简单处理，后续可以用更复杂的算法
        cleaned = data.copy()

        # CPU 使用率去噪
        if 'hardware' in cleaned and 'cpu' in cleaned['hardware']:
            cpu = cleaned['hardware']['cpu']
            if 'usage_percent' in cpu:
                usage = cpu['usage_percent']
                if usage < 0 or usage > 100:
                    cpu['usage_percent'] = max(0, min(100, usage))

        return cleaned

    def normalize(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """归一化 — 标准化到 [0, 1]

        Args:
            data: 原始数据

        Returns:
            归一化后的数据
        """
        if not self._enable_normalize:
            return data

        normalized = data.copy()

        # CPU 使用率已经是 [0, 100]，不需要归一化
        # 这里只做简单处理，后续可以用 Z-score 归一化

        return normalized

    def fill_missing(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """缺失值填充 — 用默认值填充

        Args:
            data: 原始数据

        Returns:
            填充后的数据
        """
        if not self._enable_fill_missing:
            return data

        filled = data.copy()

        # 确保所有关键字段都存在
        if 'hardware' not in filled:
            filled['hardware'] = {}

        if 'application' not in filled:
            filled['application'] = {}

        if 'business' not in filled:
            filled['business'] = {}

        return filled

    def feature_engineering(self, data: Dict[str, Any], history: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """特征工程 — 计算滑动窗口特征

        Args:
            data: 当前数据
            history: 历史数据

        Returns:
            添加了特征的数据
        """
        if not self._enable_feature_engineering:
            return data

        featured = data.copy()
        featured['features'] = {}

        # 计算滑动窗口统计特征
        if history and len(history) > 0:
            # CPU 使用率的滑动窗口统计
            cpu_usages = []
            for h in history[-10:]:  # 最近 10 个数据点
                if 'hardware' in h and 'cpu' in h['hardware']:
                    cpu_usages.append(h['hardware']['cpu'].get('usage_percent', 0))

            if cpu_usages:
                featured['features']['cpu_usage_mean'] = sum(cpu_usages) / len(cpu_usages)
                featured['features']['cpu_usage_max'] = max(cpu_usages)
                featured['features']['cpu_usage_min'] = min(cpu_usages)

        return featured

    def clean(self, data: Dict[str, Any], history: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """完整清洗管道

        Args:
            data: 原始数据
            history: 历史数据（用于特征工程）

        Returns:
            清洗后的数据
        """
        if not data:
            return {}

        # 1. 去噪
        data = self.denoise(data)

        # 2. 缺失值填充
        data = self.fill_missing(data)

        # 3. 归一化
        data = self.normalize(data)

        # 4. 特征工程
        data = self.feature_engineering(data, history)

        return data
