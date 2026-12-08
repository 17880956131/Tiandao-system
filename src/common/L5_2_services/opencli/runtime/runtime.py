# -*- coding: utf-8 -*-
"""天道模块运行时架构 — OpenCLI 核心模式整合

OpenCLI (Chrome DevTools CLI 框架, 60+站点适配器) 核心可迁移设计模式:

1. Typed Errors + Unix Exit Codes (errors.ts — 9类结构化错误)
2. Dual-Mode Adapter (YAML配置 + TS函数 双模式)
3. Manifest Precompilation (cli-manifest.json 预编译)
4. Hooks 生命周期系统 (onStartup/onBeforeExecute/onAfterExecute)
5. Multi-Format Output (table/json/yaml/md/csv 6种格式)
6. Plugin Architecture

模块拆分:
- opencli_runtime_types.py: 类型定义 (TypedError, ExitCode, ModuleDef 等)
- opencli_runtime_core.py: 核心运行时 (DualModeAdapter, ManifestCache, LifecycleHookBus, OutputFormatter)
- opencli_runtime.py: OpenCLIPatternsEngine 主类 + 全局实例

用法:
    from common.L5_2_services.opencli.runtime.runtime import (
        OpenCLIPatternsEngine, get_opencli_engine,
        # 类型定义
        TypedError, ExitCode, ModuleDef, ModuleMode,
        HookEvent, OutputFormat, CommandExecutionError,
        # 核心类
        DualModeAdapter, ManifestCache, LifecycleHookBus, OutputFormatter,
    )
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

from typing import Any, Dict, List, Optional

from common.L1_0_definitions.types.opencli.runtime.errors import (
    AdapterLoadError,
    CommandExecutionError,
    EmptyOutputError,
    ErrorSeverity,
    ExitCode,
    ModuleAuthError,
    ModuleConnectError,
    TimeoutError,
    TypedError,
)
from common.L1_0_definitions.types.opencli.runtime.types import (
    OutputFormat,
    SEVERITY_EMOJI,
)
from .adapter import ModuleDef, ModuleMode, DualModeAdapter
from .hooks import HookEvent, LifecycleHookBus
from .core import ManifestCache, OutputFormatter


# ═══════════════════════════════════════════════════════
# 6. OpenCLI 模式总管
# ═══════════════════════════════════════════════════════


class OpenCLIPatternsEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。OpenCLIPatternsEngine是OpenCLI核心模式整合引擎(L5)，适配器+Manifest+钩子+输出+错误处理的CLI运行时。)

    OpenCLI 核心模式整合 — 适配器+Manifest+钩子+输出+错误"""

    def __init__(self):
        self.adapter = DualModeAdapter()
        self.manifest = ManifestCache()
        self.hooks = LifecycleHookBus.get_instance()
        self.formatter = OutputFormatter()
        self.manifest.load()

    def register_and_cache(self, module: ModuleDef):
        """OpenCLI: 注册→缓存→触发钩子"""
        self.adapter.register(module)
        if module.mode == ModuleMode.YAML and module.pipeline:
            self.manifest.add(module.name, yaml_data={"pipeline": module.pipeline},
                            mode="yaml")
        else:
            self.manifest.add(module.name, python_path=module.module_path,
                            mode="python")

    def execute_with_hooks(self, name: str, **kwargs) -> Any:
        """OpenCLI: executeCommand + hooks"""
        if not self.hooks.emit_before(name, **kwargs):
            raise TypedError(f"Execution aborted by before-hook", code="HOOK_ABORT")

        try:
            result = self.adapter.execute(name, **kwargs)
        except TypedError:
            raise
        except Exception as e:
            raise CommandExecutionError(name, str(e))

        self.hooks.emit_after(name, result=result, **kwargs)
        return result

    def save_manifest(self):
        self.manifest.save()

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "adapter": self.adapter.stats,
            "manifest": self.manifest.stats,
            "hooks": self.hooks.stats,
            "output": self.formatter.stats,
        }


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════

_default_cli: Optional[OpenCLIPatternsEngine] = None


def get_opencli_engine() -> OpenCLIPatternsEngine:
    """获取全局 OpenCLIPatternsEngine 单例"""
    global _default_cli
    if _default_cli is None:
        _default_cli = OpenCLIPatternsEngine()
    return _default_cli


__all__ = [
    # 主类
    "OpenCLIPatternsEngine",
    # 全局函数
    "get_opencli_engine",
    # 类型定义
    "TypedError",
    "ExitCode",
    "ErrorSeverity",
    "SEVERITY_EMOJI",
    "ModuleDef",
    "ModuleMode",
    "HookEvent",
    "OutputFormat",
    "CommandExecutionError",
    "ModuleConnectError",
    "ModuleAuthError",
    "EmptyOutputError",
    "TimeoutError",
    "AdapterLoadError",
    # 核心运行时
    "DualModeAdapter",
    "ManifestCache",
    "LifecycleHookBus",
    "OutputFormatter",
    # Agent 相关
    "AgentRuntime",
    "IterationBudget",
    "ContextCompressor",
    "ParallelToolExecutor",
    "ToolSafetyClassification",
    "SubAgentOrchestrator",
    "ProviderFallbackChain",
]


from common.L4_0_engines.agents.runtime.manager import AgentRuntime as _BaseAgentRuntime
from common.L4_0_engines.agents.integration import (
    IterationBudget as _BaseIterationBudget,
    ContextCompressor as _BaseContextCompressor,
    ParallelToolExecutor as _BaseParallelToolExecutor,
    ToolSafetyClassification as _BaseToolSafetyClassification,
    SubAgentOrchestrator as _BaseSubAgentOrchestrator,
    ProviderFallbackChain as _BaseProviderFallbackChain,
)

from common.L4_0_engines.agents.runtime.manager import AgentRuntime
from common.L4_0_engines.agents.runtime.executor import IterationBudget
from common.L4_0_engines.agents.runtime.manager import ContextCompressor
from common.L4_0_engines.agents.runtime.executor import ParallelToolExecutor
from common.L1_0_definitions.types.agent.runtime.types import ToolSafetyClassification
from common.L4_0_engines.agents.runtime.executor import SubAgentOrchestrator
from common.L4_0_engines.agents.runtime.manager import ProviderFallbackChain


def get_agent_runtime():
    return AgentRuntime()


def create_runtime_with_real_tools():
    return AgentRuntime()
