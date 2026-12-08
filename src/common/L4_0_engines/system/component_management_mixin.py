# -*- coding: utf-8 -*-
"""
DynamicBrainAssembler - 组件管理Mixin

从 dynamic.py 中分离，遵循单文件不超过1000行的规则。

包含组件管理相关的方法：
- inject_core: 注入外部核心实例
- inject_component: 注入任意组件
- get_core: 获取已注入的核心实例
- get_active_regions: 获取激活的脑区列表
- get_active_components: 获取激活的所有组件
- get_component: 获取单个组件
- current_mode: 获取当前模式
- list_regions: 列出所有脑区及其激活状态
- get_health_report: 获取完整健康度报告
- collect_trainables: 收集全脑可训练模块

[2026-09-03 创建] 代码长度治理专项
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

# [P462 修复] P168 拆分 dynamic.py 时漏导入：本 Mixin 的 inject_core/inject_component
# 使用 RegionActivation（_data_models），未导入 → BrainSoul.awaken 装配脑区时
# NameError: name 'RegionActivation' is not defined → 觉醒失败 → 自主认知空转。
# [P506 修复] RegionActivation 实际定义在 whole_brain/assembler/_data_models.py
# （unified_bridge 已用正确路径）；此前用错误相对路径 ._data_models 导入 →
# No module named 'common.L4_0_engines.system._data_models' → BrainSoul 觉醒失败。
# [N10 清理] 原 try/except 兜底 `from ._data_models import RegionActivation`
#   为死路径（同目录无该模块，兜底必失败），已删除；保留唯一正确导入，
#   失败时直接抛出真实 ModuleNotFoundError 而不是被兜底的二次异常掩盖。
from whole_brain.assembler._data_models import RegionActivation


_logger = logging.getLogger(__name__)


class ComponentManagementMixin:
    """组件管理Mixin

    提供组件管理相关的方法。
    依赖主类的以下实例变量和方法：
    - self._regions: 脑区字典
    - self._reg: 组件注册表
    - self._current_mode: 当前模式
    - self._preload_report: 预加载报告
    - self._auto_trainables: 自动训练组件字典
    - self._learnable_defaults: 可学习默认值
    - self._count_active: 统计激活脑区数量的方法
    - self._count_components_in_region: 统计脑区组件数量的方法
    - self._auto_collect_trainables: 自动收集可训练组件的方法
    """

    def inject_core(self, core_instance: Any):
        """注入外部 CognitiveMatrixCore 实例"""
        matrix_region = self._regions.get("matrix_core")
        if matrix_region is None:
            matrix_region = RegionActivation(region="matrix_core", level="core", intensity=1.0)
            self._regions["matrix_core"] = matrix_region
        matrix_region.components["cognitive_matrix_core"] = core_instance
        _logger.info("核心注入: CognitiveMatrixCore → matrix_core 脑区")

    def inject_component(self, region_name: str, component_name: str,
                         instance: Any):
        """注入任意组件到指定脑区（用于系统启动时外部模块注入）"""
        region = self._regions.get(region_name)
        if region is None:
            region = RegionActivation(region=region_name, level="core", intensity=1.0)
            self._regions[region_name] = region
        region.components[component_name] = instance
        _logger.info("组件注入: %s → %s 脑区", component_name, region_name)

    def get_core(self) -> Optional[Any]:
        """获取已注入的核心实例"""
        matrix_region = self._regions.get("matrix_core")
        if matrix_region:
            return matrix_region.components.get("cognitive_matrix_core")
        return None

    def get_active_regions(self, min_level: str = "baseline") -> List[str]:
        """获取激活级别 >= min_level 的脑区列表"""
        threshold = ACTIVATION_LEVELS.index(min_level)
        result = []
        for r, act in self._regions.items():
            idx = ACTIVATION_LEVELS.index(act.level) if act.level in ACTIVATION_LEVELS else 99
            if idx <= threshold:
                result.append(r)
        return result

    def get_active_components(self, min_level: str = "baseline") -> Dict[str, Any]:
        """获取激活级别 >= min_level 的所有组件（懒加载）"""
        threshold = ACTIVATION_LEVELS.index(min_level)
        result = {}
        all_components = self._reg.list_all()

        for name, info in all_components.items():
            if getattr(info, 'declaration_only', False):
                continue
            region = info.category or info.brain_region
            if not region:
                continue

            act = self._regions.get(region)
            if not act:
                continue

            level_idx = ACTIVATION_LEVELS.index(act.level) if act.level in ACTIVATION_LEVELS else 99
            if level_idx > threshold:
                continue

            # 懒加载：只有激活的组件才实例化
            if name not in act.components:
                instance = self._reg.create_instance(name)
                if instance is not None:
                    act.components[name] = instance
                else:
                    continue

            result[name] = act.components[name]

        return result

    def get_component(self, name: str) -> Optional[Any]:
        """获取单个组件（如果其所在脑区激活）"""
        info = self._reg.get(name)
        if not info:
            return None

        region = info.category or info.brain_region
        act = self._regions.get(region)
        if not act or not act.is_active():
            _logger.debug("组件 %s 所在脑区 %s 未激活", name, region)
            return None

        if name not in act.components:
            instance = self._reg.create_instance(name)
            if instance is not None:
                act.components[name] = instance
            else:
                return None

        return act.components[name]

    def current_mode(self) -> Optional[str]:
        return self._current_mode

    def list_regions(self) -> Dict[str, Dict[str, Any]]:
        """列出所有脑区及其激活状态（含预加载健康度）"""
        result = {}
        health = self._reg.health_report()
        region_health = health.get("by_brain_region", {})

        for r, act in self._regions.items():
            comp_count = len(act.components)
            total_comp = self._count_components_in_region(r)
            rh = region_health.get(r, {})
            result[r] = {
                'level': act.level,
                'intensity': act.intensity,
                'loaded_components': comp_count,
                'total_components': total_comp,
                'active': act.is_active(),
                'preloaded_ok': rh.get("ok", 0),
                'preloaded_failed': rh.get("failed", 0),
            }
        return result

    def get_health_report(self) -> Dict[str, Any]:
        """获取完整健康度报告（注册表 + 装配器）"""
        report = self._reg.health_report()
        report["preload_summary"] = self._preload_report
        report["assembler"] = {
            "mode": self._current_mode,
            "active_regions": self._count_active(),
            "total_regions": len(self._regions),
        }
        return report

    def collect_trainables(self) -> list:
        """收集全脑可训练模块 — 公共接口，供训练系统调用

        收集范围:
          1. self._auto_trainables（已由 _auto_collect_trainables 或 _init_consciousness_state 填充）
          2. 脑区组件中声明 trainable=True 的模块
          3. _learnable_defaults 自身的参数

        Returns:
            [(name, module), ...] 列表
        """
        import torch
        from torch import nn

        result = []
        seen_ids = set()

        def _safe_add(name, mod):
            if mod is None or not hasattr(mod, 'parameters'):
                return
            mod_id = id(mod)
            if mod_id in seen_ids:
                return
            params = list(mod.parameters())
            if not params or not any(p.requires_grad for p in params):
                return
            seen_ids.add(mod_id)
            result.append((name, mod))

        # 1. 从 _auto_trainables 收集（优先，因为已由 _auto_collect_trainables 填充）
        auto_trainables = getattr(self, "_auto_trainables", {})
        if auto_trainables:
            for name, info in auto_trainables.items():
                if isinstance(info, dict):
                    mod = info.get("instance") or info.get("module")
                else:
                    mod = info
                _safe_add(name, mod)

        # 2. 从脑区组件中扫描 trainable 模块
        for region_name, region in self._regions.items():
            for comp_name, comp in region.components.items():
                meta = getattr(comp, "_tiandao_meta", {})
                if meta.get("trainable", False):
                    _safe_add(f"{region_name}.{comp_name}", comp)
                elif isinstance(comp, nn.Module):
                    has_grad = any(p.requires_grad for p in comp.parameters())
                    if has_grad and len(list(comp.parameters())) > 0:
                        _safe_add(f"{region_name}.{comp_name}", comp)

        # 3. 收集装配器自身的可训练模块（_learnable_defaults 等）
        for attr_name in dir(self):
            if not attr_name.startswith("_") or attr_name.startswith("__"):
                continue
            try:
                attr = getattr(self, attr_name, None)
            except Exception as e:
                _logger.warning("collect_trainables 执行失败: %s", e)
                continue
            if isinstance(attr, nn.Module) and attr is not self:
                _safe_add(attr_name.lstrip("_"), attr)

        # 4. 如果 _auto_trainables 为空（首次调用），触发一次自动收集
        if not auto_trainables:
            self._auto_collect_trainables()
            auto_trainables = getattr(self, "_auto_trainables", {})
            for name, info in auto_trainables.items():
                if isinstance(info, dict):
                    mod = info.get("instance") or info.get("module")
                else:
                    mod = info
                _safe_add(name, mod)

        _logger.info("collect_trainables: %d 个可训练模块", len(result))
        return result

