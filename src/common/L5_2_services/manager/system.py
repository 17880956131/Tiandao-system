# -*- coding: utf-8 -*-
"""SystemManager — 系统生命周期管理器

负责: 初始化→运行→关闭 的全生命周期编排。
依赖 config_manager (init_priority=2) 提前加载配置。
通过 module_integration.yaml 的 init_priority=5 在启动序列中早期加载。

[2026-07-31 阶段6] 架构-品牌分离:
  ConfigManager 从品牌层动态加载,不硬编码 systems.tianshu。
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import importlib
import logging
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from common.L1_0_definitions.brand import get_c4_brand_path
from ._types import SystemState, SystemStatus

logger = logging.getLogger("SystemManager")


def _load_config_manager_cls():
    """[阶段6] 动态加载 ConfigManager,不硬编码品牌路径"""
    path = get_c4_brand_path("KnowledgeEngine")
    if not path:
        logger.warning("KnowledgeEngine brand_path 未配置")
        return None
    try:
        mod = importlib.import_module(f"{path}.config")
        return getattr(mod, "ConfigManager", None)
    except ImportError:
        logger.warning("KnowledgeEngine config not available at %s", path)
        return None


class SystemManager(BaseModule):
    def __init__(self, project_root: str = "."):
        self._root = Path(project_root)
        self._status = SystemStatus()
        self._components: Dict[str, Any] = {}
        self._init_hooks: List[Tuple[int, Callable]] = []
        self._shutdown_hooks: List[Callable] = []
        self._running = False

    def initialize(self, init_order: List[str] = None) -> bool:
        self._status.state = SystemState.INITIALIZING

        try:
            ConfigManager = _load_config_manager_cls()
            if ConfigManager is None:
                raise ImportError("ConfigManager not available")
            config_mgr = ConfigManager(str(self._root))
            config_mgr.load_all()
            self._components["config_manager"] = config_mgr
            logger.info("配置管理器已加载")
        except Exception as e:
            logger.warning("配置管理器加载跳过: %s", str(e)[:60])

        if init_order:
            for module_name in init_order:
                try:
                    self._init_component(module_name)
                except Exception as e:
                    logger.debug("模块 %s 初始化跳过: %s",
                                  module_name, str(e)[:60])

        for priority, hook in sorted(self._init_hooks):
            try:
                hook(self)
            except Exception as e:
                logger.debug("初始化钩子跳过: %s", str(e)[:60])

        self._status.state = SystemState.RUNNING
        self._status.start_time = time.time()
        self._status.component_count = len(self._components)
        self._running = True

        signal.signal(signal.SIGINT, self._sigint_handler)
        signal.signal(signal.SIGTERM, self._sigterm_handler)

        logger.info("系统管理器初始化完成: %d 组件", len(self._components))
        return True

    def _init_component(self, module_name: str):
        try:
            mod = __import__(module_name, fromlist=["*"])
            self._components[module_name] = mod
        except ImportError as e:
            logger.debug("_init_component 操作失败: %s", e)

    def register_init_hook(self, hook: Callable, priority: int = 50):
        self._init_hooks.append((priority, hook))

    def register_shutdown_hook(self, hook: Callable):
        self._shutdown_hooks.append(hook)

    def register_component(self, name: str, instance: Any):
        self._components[name] = instance

    def get_component(self, name: str) -> Optional[Any]:
        return self._components.get(name)

    @property
    def status(self) -> SystemStatus:
        if self._running:
            self._status.uptime_seconds = (
                time.time() - self._status.start_time)
        return self._status

    def _sigint_handler(self, signum, frame):
        logger.info("收到 SIGINT, 准备关闭...")
        self.shutdown()

    def _sigterm_handler(self, signum, frame):
        logger.info("收到 SIGTERM, 准备关闭...")
        self.shutdown()

    def shutdown(self) -> bool:
        self._status.state = SystemState.SHUTTING_DOWN
        self._running = False

        for hook in reversed(self._shutdown_hooks):
            try:
                hook()
            except Exception as e:
                logger.debug("shutdown 操作失败: %s", e)

        self._status.state = SystemState.STOPPED
        logger.info("系统已关闭: %.1fs",
                     time.time() - self._status.start_time)
        return True

    def pause(self):
        if self._running:
            self._status.state = SystemState.PAUSED
            self._running = False

    def resume(self):
        if self._status.state == SystemState.PAUSED:
            self._status.state = SystemState.RUNNING
            self._running = True

    def is_running(self) -> bool:
        return self._running


def create_system_manager(
    project_root: str = ".",
    init_order: List[str] = None,
) -> SystemManager:
    mgr = SystemManager(project_root)

    try:
        ConfigManager = _load_config_manager_cls()
        if ConfigManager is None:
            raise ImportError("ConfigManager not available")
        config = ConfigManager(project_root)
        config.load_all()

        mod_cfg = config.get("module_integration.yaml")
        if mod_cfg and not init_order:
            init_order = mod_cfg.get("init_order", [])
    except Exception as e:
        logger.debug("create_system_manager 操作失败: %s", e)

    mgr.initialize(init_order)
    return mgr


__all__ = ["SystemManager", "SystemState", "SystemStatus",
           "create_system_manager"]
