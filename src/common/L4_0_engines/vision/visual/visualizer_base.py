# -*- coding: utf-8 -*-
"""
可视化插件基类 — 架构层通用协议

[2026-07-31 阶段6] 架构-品牌分离
从 systems.tianyan.visualizer 提取通用基类到架构层,
品牌层保留具体实现,架构层依赖此协议而非品牌实现。

使用方式:
  from common.L4_0_engines.vision.visual.visualizer_base import (
      VisualizerPlugin, VisualizerConfig, VisualizerOutput, PluginCategory,
  )

  # 品牌层实现
  from systems.tianyan.visualizer import MatrixVisualizer  # 继承自 VisualizerPlugin
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

import numpy as np


class PluginCategory(Enum):
    """插件类别 — 架构层通用分类"""
    MATRIX = "matrix"
    GRAPH = "graph"
    PIPELINE = "pipeline"
    GAUGE = "gauge"
    BAR = "bar"
    WORLD_MODEL = "world_model"
    CUSTOM = "custom"


@dataclass
class VisualizerConfig:
    """可视化插件配置 — 对标 Claude HUD config.json"""
    width: int = 20
    height: int = 10
    refresh_hz: float = 3.0
    color_scheme: str = "auto"
    show_labels: bool = True
    show_values: bool = True
    show_legend: bool = False
    max_data_points: int = 100
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "width": self.width, "height": self.height,
            "refresh_hz": self.refresh_hz, "color_scheme": self.color_scheme,
            "show_labels": self.show_labels, "show_values": self.show_values,
            "show_legend": self.show_legend,
            "max_data_points": self.max_data_points,
            "min_value": self.min_value, "max_value": self.max_value,
            **self.extra,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "VisualizerConfig":
        extra = {k: v for k, v in d.items()
                 if k not in cls.__dataclass_fields__}
        fields = {k: v for k, v in d.items()
                  if k in cls.__dataclass_fields__}
        return cls(**fields, extra=extra)


@dataclass
class VisualizerOutput:
    """可视化输出 — 统一渲染格式"""
    plugin_id: str = ""
    plugin_type: str = ""
    data_type: str = "bar"
    title: str = ""
    values: List[float] = field(default_factory=list)
    labels: List[str] = field(default_factory=list)
    grid: Optional[np.ndarray] = None
    text_lines: List[str] = field(default_factory=list)
    threshold_warnings: List[Dict] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class VisualizerPlugin(ABC):
    """可视化插件抽象基类 — 架构层通用协议

    所有可视化插件必须实现此接口,不论品牌。
    生命周期: __init__ → update(state) → render() → reset()
    """

    plugin_type: PluginCategory = PluginCategory.CUSTOM
    plugin_id: str = "unnamed"
    plugin_name: str = "未命名插件"

    def __init__(self, config: Optional[Dict] = None):
        self.config = VisualizerConfig.from_dict(config or {})
        self._update_count = 0
        self._last_state: Optional[Dict] = None

    @abstractmethod
    def update(self, state: Dict[str, Any]) -> None:
        """接收子系统状态快照"""
        ...

    @abstractmethod
    def render(self) -> VisualizerOutput:
        """生成可视化输出"""
        ...

    def reset(self) -> None:
        """重置插件状态"""
        self._update_count = 0
        self._last_state = None

    def get_config(self) -> Dict:
        return self.config.to_dict()

    def update_config(self, config: Dict):
        for key, value in config.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)

    def to_json(self) -> str:
        output = self.render()
        return json.dumps({
            "plugin_id": output.plugin_id,
            "plugin_type": output.plugin_type,
            "data_type": output.data_type,
            "title": output.title,
            "values": output.values,
            "labels": output.labels,
            "text_lines": output.text_lines,
            "metadata": output.metadata,
        }, ensure_ascii=False)

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} id={self.plugin_id} type={self.plugin_type.value}>"


__all__ = [
    "PluginCategory",
    "VisualizerConfig",
    "VisualizerOutput",
    "VisualizerPlugin",
]
