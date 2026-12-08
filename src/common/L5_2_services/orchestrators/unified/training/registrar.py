# -*- coding: utf-8 -*-
"""
统一训练组件注册器 — 配置驱动 v5.0

组件规格由 configs/services/training/unified_training.yaml → training_components_register 段定义。
新增组件只需在 YAML 中添加一行，无需修改此文件。
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional
from common.L1_0_definitions.strict_init import handle_init_error

_logger = logging.getLogger("UnifiedTrainingRegistrar")


def _load_component_spec_from_yaml() -> Dict[str, Dict[str, Any]]:
    """从 unified_training.yaml 加载组件注册规格

    Returns:
        {attr_name: {module_path, class_name, init_kwargs, is_nn_module}}
    """
    spec: Dict[str, Dict[str, Any]] = {}

    # 走 config_router 统一路由（不硬编码路径）
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        cfg = load_yaml_config(
            "services_training_unified_unified_training", required=False)
    except Exception as e:  # noqa: BLE001
        handle_init_error("unified_training_registrar", e, logger=_logger)
        _logger.error("[UTRegistrar] 配置读取失败: %s", e)
        cfg = None
    if not cfg:
        _logger.warning("[UTRegistrar] 配置不可用，返回空注册表")
        return spec

    register_section = cfg.get("training_components_register", {})
    if not register_section:
        _logger.warning("[UTRegistrar] training_components_register 段为空")
        return spec

    for attr_name, entry in register_section.items():
        if not isinstance(entry, dict):
            continue
        spec[attr_name] = {
            "module_path": entry.get("module_path", ""),
            "class_name": entry.get("class_name", ""),
            "init_kwargs": entry.get("init_kwargs", {}),
            "is_nn_module": entry.get("is_nn_module", False),
        }

    _logger.info("[UTRegistrar] 从配置加载 %d 个组件规格", len(spec))
    return spec


def _vc_bridge_factory() -> Any:
    """vc_bridge 工厂 — 从 get_visual_cognitive_bridge() 提取 vc_bridge 属性"""
    from common.L4_1_models.cognitive.visual.cognitive.bridge import get_visual_cognitive_bridge
    ns = get_visual_cognitive_bridge()
    return ns.vc_bridge if hasattr(ns, 'vc_bridge') else ns


def register_unified_training_components(
    system_instance: Any = None,
    enabled_only: Optional[list] = None,
) -> Dict[str, Any]:
    """
    批量实例化并挂载统一训练组件到 WholeBrainSystem 实例（配置驱动）。

    组件规格从 configs/services/training/unified_training.yaml → training_components_register 读取。

    Args:
        system_instance: WholeBrainSystem 实例（可选，None时自动获取）
        enabled_only: 可选，仅注册指定组件列表

    Returns:
        已注册组件的 {attr_name → instance} 字典
    """
    import importlib

    if system_instance is None:
        try:
            from common.L5_1_system.whole_brain_system import WholeBrainSystem
            system_instance = WholeBrainSystem.get_instance()
        except Exception as e:  # noqa: BLE001
            handle_init_error("unified_training_registrar", e, logger=_logger)
            _logger.error("[UTRegistrar] 无法获取 WholeBrainSystem 实例: %s", e)
            return {}

    # 配置驱动：从 YAML 加载组件规格
    component_spec = _load_component_spec_from_yaml()
    if not component_spec:
        _logger.warning("[UTRegistrar] 组件规格为空，跳过注册")
        return {}

    registered = {}
    failed = []

    for attr_name, spec in component_spec.items():
        if enabled_only and attr_name not in enabled_only:
            continue

        # 跳过已存在的属性
        if hasattr(system_instance, attr_name) and getattr(system_instance, attr_name, None) is not None:
            _logger.debug("[UTRegistrar] %s 已存在，跳过", attr_name)
            continue

        module_path = spec["module_path"]
        class_name = spec["class_name"]
        init_kwargs = spec.get("init_kwargs", {})
        is_nn = spec.get("is_nn_module", False)

        try:
            if class_name == "_vc_bridge_factory":
                instance = _vc_bridge_factory()
            else:
                mod = importlib.import_module(module_path)
                cls = getattr(mod, class_name)
                instance = cls(**init_kwargs) if init_kwargs else cls()

            setattr(system_instance, attr_name, instance)
            registered[attr_name] = instance

            # 如果是 nn.Module，标记一下
            import torch.nn as nn
            if isinstance(instance, nn.Module):
                n_params = sum(p.numel() for p in instance.parameters() if p.requires_grad)
                _logger.info(
                    "[UTRegistrar] ✅ %s = %s (nn.Module, %d 可训练参数)",
                    attr_name, class_name, n_params
                )
            else:
                _logger.info(
                    "[UTRegistrar] ✅ %s = %s (BaseModule, 非可训练)",
                    attr_name, class_name
                )

        except Exception as e:  # noqa: BLE001
            handle_init_error("unified_training_registrar", e, logger=_logger)
            _logger.warning("[UTRegistrar] ❌ %s 注册失败: %s", attr_name, e)
            failed.append(attr_name)

    _logger.info(
        "[UTRegistrar] 完成: %d/%d 注册成功, %d 失败",
        len(registered), len(component_spec), len(failed)
    )

    return registered
