# -*- coding: utf-8 -*-
"""
可视化插件协议 — 天眼动态视图系统的标准接口
===============================================

[2026-07-31 阶段6] 架构-品牌分离:
  通用基类 (PluginCategory/VisualizerConfig/VisualizerOutput/VisualizerPlugin)
  已提取到 common.L4_0_engines.vision.visual.visualizer_base,
  本文件导入并扩展,保留 BaseModule 集成。

  架构层应使用 common 路径,品牌层使用本文件的完整实现。

对标 Claude HUD 的插件化设计哲学:

  Claude HUD:
    "Claude Code → stdin JSON → claude-hud → stdout → terminal"

  Tiandao 增强:
    子系统状态 → VisualizerPlugin.update() → render_data → HUD渲染
    ↑ 标准化 input/output/update 三方法协议

用法:
  # 架构层 (类型引用):
  from common.L4_0_engines.vision.visual.visualizer_base import VisualizerPlugin

  # 品牌层 (完整实现):
  from systems.tianyan.visualizer import VisualizerPlugin, VisualizerRegistry
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import json
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

# [阶段6] 从架构层导入通用基类,品牌层扩展 BaseModule 集成
from common.L4_0_engines.vision.visual.visualizer_base import (
    PluginCategory,
    VisualizerConfig,
    VisualizerOutput,
    VisualizerPlugin as _BaseVisualizerPlugin,
)


# ════════════════════════════════════════
#  插件注册表 + 类型定义
# ════════════════════════════════════════
# [阶段6] 通用基类已从 common.visualizer_base 导入,上方导入语句

# VisualizerPlugin 扩展: 叠加 BaseModule 集成
class VisualizerPlugin(_BaseVisualizerPlugin, BaseModule):
    """可视化插件抽象基类 (品牌层实现)

    在 common.VisualizerPlugin 协议基础上叠加 BaseModule,
    提供日志、元数据注册等品牌层能力。

    所有"天眼"可视化插件必须实现此接口。
    """

    plugin_type: PluginCategory = PluginCategory.CUSTOM
    plugin_id: str = "unnamed"
    plugin_name: str = "未命名插件"

    def __init__(self, config: Optional[Dict] = None):
        BaseModule.__init__(self, name="tianyan_visualizer")
        _BaseVisualizerPlugin.__init__(self, config=config)

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "plugin_id": self.plugin_id,
            "plugin_type": self.plugin_type.value,
            "plugin_name": self.plugin_name,
            "update_count": self._update_count,
            "config": self.config.to_dict(),
        }


# ════════════════════════════════════════
#  插件注册表
# ════════════════════════════════════════

class VisualizerRegistry(BaseModule):
    """可视化插件注册表 — 对标 Claude HUD 的插件市场

    管理所有已注册的可视化插件实例。
    支持按类型/ID查询、批量渲染、配置持久化。
    """
    _tiandao_meta = {
        "name": "visualizer_registry",
        "brain_region": "posterior_parietal_visualizer",
        "brain_function": "后顶叶皮层 — 神经活动可视化与插件管理",
        "role": "auxiliary",
        "trainable": False,
        "call_method": "render_snapshot",
        "description": "可视化插件注册表与渲染管理",
    }

    def __init__(self):
        self._plugins: Dict[str, VisualizerPlugin] = {}
        self._by_type: Dict[PluginCategory, List[str]] = {
            cat: [] for cat in PluginCategory
        }

    def register(self, plugin: VisualizerPlugin) -> None:
        """注册插件"""
        pid = plugin.plugin_id
        self._plugins[pid] = plugin
        self._by_type[plugin.plugin_type].append(pid)

    def unregister(self, plugin_id: str) -> bool:
        if plugin_id not in self._plugins:
            return False
        plugin = self._plugins.pop(plugin_id)
        self._by_type[plugin.plugin_type].remove(plugin_id)
        return True

    def get(self, plugin_id: str) -> Optional[VisualizerPlugin]:
        return self._plugins.get(plugin_id)

    def list_by_type(self, category: PluginCategory) -> List[str]:
        return self._by_type.get(category, [])

    def list_all(self) -> List[str]:
        return list(self._plugins.keys())

    def update_all(self, states: Dict[str, Dict]) -> None:
        """批量更新所有插件"""
        for pid, plugin in self._plugins.items():
            state = states.get(pid, {})
            plugin.update(state)

    def render_all(self) -> Dict[str, VisualizerOutput]:
        """批量渲染所有插件"""
        return {
            pid: plugin.render()
            for pid, plugin in self._plugins.items()
        }

    def render_by_type(self, category: PluginCategory) -> Dict[str, VisualizerOutput]:
        pids = self._by_type.get(category, [])
        return {
            pid: self._plugins[pid].render() for pid in pids
        }

    def reset_all(self) -> None:
        for plugin in self._plugins.values():
            plugin.reset()

    def save_configs(self, path: str) -> None:
        configs = {
            pid: plugin.get_config()
            for pid, plugin in self._plugins.items()
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(configs, f, indent=2, ensure_ascii=False)

    def load_configs(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            configs = json.load(f)
        for pid, cfg in configs.items():
            if pid in self._plugins:
                self._plugins[pid].update_config(cfg)

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_plugins": len(self._plugins),
            "by_type": {
                cat.value: len(pids)
                for cat, pids in self._by_type.items()
            },
        }


__all__ = [
    "VisualizerPlugin", "VisualizerRegistry", "VisualizerConfig",
    "VisualizerOutput", "PluginCategory",
]
