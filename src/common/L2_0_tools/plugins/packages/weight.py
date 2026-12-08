# -*- coding: utf-8 -*-
"""
权重管理模块 - tiandao.packages.weight

提供模型权重的元数据定义。

注意：实际权重管理实现位于 foundation.L2_0_tools.modeling.weights.core.manager.WeightManager
（带版本控制 + diff 追踪 + 线程安全）。
本模块仅保留数据类（WeightFormat/WeightStatus/WeightMetadata/WeightEntry），
历史死代码 WeightManager/WeightSynchronizer/WeightOptimizer 已删除（从未被外部导入）。
"""

import logging
from typing import Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class WeightFormat(str, Enum):
    """权重格式"""
    PICKLE = "pickle"
    JSON = "json"
    HDF5 = "hdf5"
    TORCH = "pt"
    TENSORFLOW = "h5"


class WeightStatus(str, Enum):
    """权重状态"""
    NEW = "new"
    LOADED = "loaded"
    MODIFIED = "modified"
    SAVED = "saved"
    SYNCED = "synced"


@dataclass
class WeightMetadata:
    """权重元数据"""
    model_id: str
    version: str = "1.0.0"
    format: WeightFormat = WeightFormat.PICKLE
    created_at: float = 0.0
    updated_at: float = 0.0
    size_bytes: int = 0
    checksum: Optional[str] = None
    description: str = ""


@dataclass
class WeightEntry:
    """权重条目"""
    model_id: str
    weights: Dict[str, Any]
    metadata: WeightMetadata
    status: WeightStatus = WeightStatus.NEW


__all__ = [
    "WeightFormat",
    "WeightStatus",
    "WeightMetadata",
    "WeightEntry",
]
