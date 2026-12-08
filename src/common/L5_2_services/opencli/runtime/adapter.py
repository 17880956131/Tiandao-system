# -*- coding: utf-8 -*-
"""OpenCLI Dual-Mode Adapter — YAML配置 + Python函数双模式

OpenCLI (Chrome DevTools CLI 框架) 核心可迁移设计模式:
  - YAML模式: 声明式管道 (无需编程)
  - TS模式: func(page, kwargs) 编程式 (完整能力)
  - 运行时透明: 两者通过统一接口调用
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import os
import re
import threading
import yaml
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from common.L1_0_definitions.types.opencli.runtime.errors import AdapterLoadError
from common.L1_0_definitions.types.opencli.adapter_types import ModuleDef


from common.L1_0_definitions.types.opencli.runtime.types import ModuleMode


class DualModeAdapter(BaseModule):
    """OpenCLI 双模式适配器 — YAML配置 + Python函数"""

    def __init__(self):
        self._modules: Dict[str, ModuleDef] = {}
        self._lazy_modules: Dict[str, str] = {}
        self._lock = threading.Lock()

    def register(self, module: ModuleDef):
        with self._lock:
            self._modules[module.name] = module
            if module.module_path and module.mode == ModuleMode.PYTHON and not module.func:
                self._lazy_modules[module.name] = module.module_path

    def register_yaml(self, yaml_path: str):
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        module = ModuleDef(
            name=data.get("name", os.path.splitext(os.path.basename(yaml_path))[0]),
            description=data.get("description", ""),
            mode=ModuleMode.YAML,
            yaml_path=yaml_path,
            pipeline=data.get("pipeline", []),
            args=data.get("args", []),
            category=data.get("category", "general"),
            timeout_s=data.get("timeout_s", 30.0),
            tags=data.get("tags", []),
        )
        self.register(module)
        return module

    def register_python(self, name: str, func: Callable = None,
                        module_path: str = "", **kwargs):
        kwargs.setdefault("mode", ModuleMode.PYTHON)
        module = ModuleDef(
            name=name,
            func=func,
            module_path=module_path,
            **kwargs,
        )
        self.register(module)
        return module

    def get(self, name: str) -> Optional[ModuleDef]:
        return self._modules.get(name)

    def list_by_category(self) -> Dict[str, List[str]]:
        result = defaultdict(list)
        for mod in self._modules.values():
            result[mod.category].append(mod.name)
        return dict(result)

    def execute(self, name: str, **kwargs) -> Any:
        module = self._modules.get(name)
        if not module:
            raise AdapterLoadError(name, "Module not found")

        if name in self._lazy_modules:
            self._load_lazy(name)

        if module.mode == ModuleMode.PYTHON:
            if module.func is None:
                raise AdapterLoadError(name, "func is None")
            return module.func(**kwargs)
        else:
            return self._execute_yaml_pipeline(module.pipeline, **kwargs)

    def _load_lazy(self, name: str):
        module = self._modules[name]
        path = self._lazy_modules.pop(name, "")

        try:
            spec = __import__(path, fromlist=['__all__'])
            if hasattr(spec, 'execute'):
                module.func = spec.execute
            elif hasattr(spec, 'main'):
                module.func = spec.main
            else:
                module.func = lambda **kw: {"error": f"No 'execute' or 'main' in {path}"}
        except ImportError as e:
            raise AdapterLoadError(name, str(e))

    def _execute_yaml_pipeline(self, pipeline: List[dict], **kwargs) -> dict:
        context = dict(kwargs)
        for step in pipeline:
            for step_name, step_config in step.items():
                context = self._resolve_template(context, step_config)
                try:
                    result = self._execute_pipeline_step(step_name, context, step_config)
                    if result is not None:
                        context["_result"] = result
                except Exception as e:
                    context["_error"] = str(e)
                    context["_failed_step"] = step_name
                    break
        return context

    def _resolve_template(self, context: dict, config: Any) -> Any:
        if isinstance(config, str) and "${{" in config:
            return re.sub(
                r'\$\{\{\s*([^}]+)\s*\}\}',
                lambda m: self._eval_expr(m.group(1), context),
                config,
            )
        elif isinstance(config, dict):
            return {k: self._resolve_template(context, v) for k, v in config.items()}
        elif isinstance(config, list):
            return [self._resolve_template(context, v) for v in config]
        return config

    def _eval_expr(self, expr: str, context: dict) -> str:
        parts = expr.strip().split('.')
        val = context
        for p in parts:
            if isinstance(val, dict):
                val = val.get(p, "")
            else:
                return ""
        return str(val)

    def _execute_pipeline_step(self, step_name: str,
                                context: dict, config: dict) -> Any:
        step_handlers = {
            "fetch": lambda: context.get("url", ""),
            "select": lambda: context.get(config.get("select", "_result"), context),
            "map": lambda: context,
            "limit": lambda: context,
            "filter": lambda: context,
            "sort": lambda: context,
        }
        handler = step_handlers.get(step_name, lambda: context)
        return handler()

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "total_modules": len(self._modules),
            "yaml_modules": sum(1 for m in self._modules.values() if m.mode == ModuleMode.YAML),
            "python_modules": sum(1 for m in self._modules.values() if m.mode == ModuleMode.PYTHON),
            "lazy_pending": len(self._lazy_modules),
            "categories": len(self.list_by_category()),
        }
