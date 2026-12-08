"""核心模块导入测试"""
import importlib.util
import os
import pytest


def test_import_base_module():
    from tiandao.foundation import BaseModule
    assert BaseModule is not None


def test_import_unified_training():
    from tiandao.foundation import UnifiedTrainingLoop, ModalityConfig
    assert UnifiedTrainingLoop is not None
    assert ModalityConfig is not None


def test_import_reinforcement_learning():
    from tiandao.engines.modeling.models.reinforcement_learning import (
        UnifiedRLSystem, UnifiedRLConfig,
    )
    assert UnifiedRLSystem is not None
    assert UnifiedRLConfig is not None


def test_import_license_compliance():
    from tiandao.toolkit.licensing.compliance import (
        LicenseCompliance, LicenseInfo, ComplianceResult,
    )
    assert LicenseCompliance is not None
    assert LicenseInfo is not None
    assert ComplianceResult is not None


def test_import_agent_tool_registry():
    from tiandao.toolkit.agent_tool_registry import (
        AgentToolRegistry, ToolDef, CommandDef, ToolCategory,
    )
    assert AgentToolRegistry is not None
    assert ToolDef is not None
    assert CommandDef is not None
    assert ToolCategory is not None


def test_import_flash_attention_mixin():
    # [Phase 6.5 P3 P4 T1b] 旧路径 tiandao/engines/modeling/... 已废弃，
    # 模块迁移到 common/L4_1_models/transformer/flash/attention/mixin.py
    src = os.path.join(os.path.dirname(__file__), '..', 'src')
    fa_path = os.path.join(
        src, 'common', 'L4_1_models', 'transformer',
        'flash', 'attention', 'mixin.py',
    )
    spec = importlib.util.spec_from_file_location(
        "flash_attention_mixin", fa_path,
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.is_flash_available)
    assert callable(mod.causal_attention)
    assert callable(mod.get_optimizer_info)
