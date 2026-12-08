# -*- coding: utf-8 -*-
"""
配置驱动注册入口 — 从 YAML/JSON 配置统一加载所有注册项

衔接点：
  - 输入: cognitive_matrix_assembly.yaml / orchestration.yaml 等配置文件
  - 输出: 注册到 CentralRegistry + DependencyManager
  - 被调: system_orchestrator.py 在启动时调用
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional
from common.L1_0_definitions.strict_init import handle_init_error

logger = logging.getLogger(__name__)


def register_from_config(config_path: Optional[str] = None,
                         central_registry=None,
                         dependency_manager=None) -> Dict[str, int]:
    """从配置文件统一加载并注册所有组件

    支持的数据源（按优先级）：
      1. whole_brain: cognitive_matrix_assembly.yaml（82 个认知组件）
      2. model_registry: model_registry_config.yaml（模型配置）
      3. 自定义配置文件（通过 config_path 传入）

    Args:
        config_path: 可选的自定义配置文件路径
        central_registry: CentralRegistry 实例（默认获取单例）
        dependency_manager: DependencyManager 实例（默认新建）

    Returns:
        统计信息: {"components": N, "models": N, "tools": N, "services": N}
    """
    stats = {"components": 0, "models": 0, "tools": 0, "services": 0}

    # 延迟导入避免循环依赖
    from .central_registry import get_central_registry
    from .dependency_manager import DependencyManager

    cr = central_registry or get_central_registry()
    dm = dependency_manager or DependencyManager()

    # ── 1. 加载 whole_brain 认知组件配置 ──
    try:
        _load_cognitive_components(cr, dm, stats)
    except Exception as e:  # noqa: BLE001
        handle_init_error("registry_config_loader", e, logger=logger)
        logger.error("加载认知组件配置失败: %s", e)

    # ── 2. 加载模型配置 ──
    try:
        _load_model_configs(cr, dm, stats)
    except Exception as e:  # noqa: BLE001
        handle_init_error("registry_config_loader", e, logger=logger)
        logger.error("加载模型配置失败: %s", e)

    # ── 3. 加载自定义配置（如果提供）──
    if config_path and os.path.exists(config_path):
        try:
            _load_custom_config(config_path, cr, dm, stats)
        except Exception as e:  # noqa: BLE001
            handle_init_error("registry_config_loader", e, logger=logger)
            logger.error("加载自定义配置失败: %s", e)

    logger.info("配置驱动注册完成: %s", stats)
    return stats


def _load_cognitive_components(cr, dm, stats):
    """加载 whole_brain 认知矩阵组件配置"""
    import yaml

    config_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "..", "..",
        "configs", "cognitive_matrix_assembly.yaml"
    )
    config_path = os.path.abspath(config_path)

    # P327 路由优先：优先经配置路由解析装配配置，失败回退 L8 旧路径
    try:
        from common.L3_0_base.config.config_router import get_config_path
        _routed = get_config_path("cognitive_matrix_assembly", required=False)
        if _routed and os.path.exists(_routed):
            config_path = _routed
    except Exception as e:  # noqa: BLE001
        handle_init_error("registry_config_loader", e, logger=logger)
        logger.warning("_load_cognitive_components 操作失败: %s", e)

    if not os.path.exists(config_path):
        logger.warning("认知组件配置文件不存在: %s", config_path)
        return

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not cfg:
        return

    known_meta_keys = {
        'version', 'description', 'matrix_core', 'corpus_callosum',
        'brain_fluid_orchestrator', 'dynamic_activation', 'information_flow',
    }
    brain_groups = [k for k in cfg.keys()
                    if k not in known_meta_keys
                    and isinstance(cfg.get(k), dict)
                    and cfg[k].get('components') is not None]

    for group_name in brain_groups:
        group = cfg[group_name]
        components = group.get("components", [])
        for comp in components:
            if not comp.get("enabled", True):
                continue

            name = comp["name"]
            category = comp.get("role", group_name)
            class_path = comp.get("class_path", "")

            try:
                cr.register_component(name, type(name, (), {}))
                stats["components"] += 1
            except Exception as e:  # noqa: BLE001
                handle_init_error("registry_config_loader", e, logger=logger)
                logger.warning("_load_cognitive_components 操作失败: %s", e)

            deps = comp.get("dependencies", [])
            if deps:
                formatted_deps = [f"component:{d}" for d in deps]
                dm.add_node(f"component:{name}",
                           depends_on=formatted_deps,
                           category=category)
            else:
                dm.add_node(f"component:{name}", category=category)

    logger.info("已加载 %d 个认知组件", stats["components"])


def _load_model_configs(cr, dm, stats):
    """加载模型注册配置"""
    try:
        from common.L4_1_models.base.registry.model_registry import (
            register_models_from_config,
        )
        # 模型注册已在 model_registry 中完成，同步到 CentralRegistry
        # model_factory.py 的桥接逻辑会自动同步
        logger.info("模型配置已由 model_registry 加载")
    except Exception as e:  # noqa: BLE001
        handle_init_error("registry_config_loader", e, logger=logger)
        logger.warning("模型配置加载跳过: %s", e)


def _load_custom_config(config_path: str, cr, dm, stats):
    """加载自定义配置文件"""
    import yaml

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not cfg:
        return

    # 注册服务
    for svc in cfg.get("services", []):
        name = svc["name"]
        provider = svc.get("provider")
        if provider:
            cr.register_service(name, lambda p=provider: p)
            stats["services"] += 1
            dm.add_node(f"service:{name}", category="service")

    # 注册工具
    for tool in cfg.get("tools", []):
        name = tool["name"]
        # 工具实例需要动态导入，这里只做标记
        dm.add_node(f"tool:{name}", category="tool")
        stats["tools"] += 1

    logger.info("自定义配置加载完成: %s", config_path)


def get_orchestration_plan(config_path: Optional[str] = None) -> Dict:
    """获取完整的编排计划（启动顺序 + 并行分组）

    Returns:
        {
            "start_order": [...],       # 按依赖顺序排列的节点列表
            "parallel_groups": [...],   # 可并行启动的分组
            "stats": {...},             # 注册统计
            "cycle_detected": bool,     # 是否检测到循环依赖
        }
    """
    from .central_registry import get_central_registry
    from .dependency_manager import DependencyManager

    cr = get_central_registry()
    dm = DependencyManager()

    # 加载配置
    stats = register_from_config(config_path, cr, dm)

    # 从 CentralRegistry 补充未在配置中声明依赖的节点
    dm.load_from_central_registry()

    # 生成编排计划
    result = {
        "stats": stats,
        "cycle_detected": dm.detect_cycle() is not None,
    }

    if result["cycle_detected"]:
        cycle = dm.detect_cycle()
        logger.error("检测到循环依赖，无法生成启动顺序: %s", cycle)
        result["cycle"] = cycle
        return result

    try:
        result["start_order"] = dm.get_start_order()
        result["parallel_groups"] = dm.get_parallel_groups()
    except RuntimeError as e:
        logger.error("生成启动顺序失败: %s", e)
        result["start_order"] = []
        result["parallel_groups"] = []

    return result
