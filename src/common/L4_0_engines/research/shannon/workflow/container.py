# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
"""Shannon Workflow Container — 工作流级 DI 容器

Shannon (Keygraph) 设计:
  - 每个 workflow 一个 Container 实例
  - AuditSession 不存储在容器中 (并行安全)
  - Factory 注入自定义 Provider
  - NoOpProvider 默认实现

Tiandao 适配:
  - register: 注册服务工厂
  - resolve: 延迟构建所有服务
"""
from typing import Any, Callable, Dict, Optional


class WorkflowContainer(BaseModule):
    """Shannon Container — 工作流级 DI 容器"""

    def __init__(self):
        self._services: Dict[str, Any] = {}
        self._factories: Dict[str, Callable] = {}
        self._built = False

    def register(self, name: str, factory: Callable):
        self._factories[name] = factory

    def register_value(self, name: str, value: Any):
        self._services[name] = value

    def get(self, name: str) -> Optional[Any]:
        if name not in self._services and name in self._factories:
            self._services[name] = self._factories[name](self)
        return self._services.get(name)

    def build(self):
        """构建所有服务"""
        if self._built:
            return
        for name in list(self._factories.keys()):
            if name not in self._services:
                self._services[name] = self._factories[name](self)
        self._built = True

    def new_scope(self) -> 'WorkflowContainer':
        """创建子容器 (继承 + 覆盖)"""
        child = WorkflowContainer()
        child._services = dict(self._services)
        child._factories = dict(self._factories)
        return child

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "services": len(self._services),
            "factories": len(self._factories),
            "built": self._built,
        }
