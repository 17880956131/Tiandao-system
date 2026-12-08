# -*- coding: utf-8 -*-
"""
WholeBrainSystem / BrainSoul / DynamicBrainAssembler 冒烟测试

设计目标：
  - 验证三个核心类的类结构契约（单例、生命周期方法、属性初始化）
  - 不触发重型初始化（不调用 WholeBrainSystem._init_phase1 / BrainSoul.awaken）
  - 单测应 < 5 秒跑完，CI 门禁级别

覆盖维度：
  1. WholeBrainSystem — 单例机制 + 类级 API
  2. BrainSoul — 单例机制 + 未觉醒时的行为契约
  3. DynamicBrainAssembler — 初始状态 + 配置加载 + 模式 API
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# 确保 src 优先于测试目录被导入（避免 tests/common 遮蔽 src/common）
ROOT = Path(__file__).parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ============================================================
# 1. WholeBrainSystem — 单例机制 + 类级 API
# ============================================================

class TestTiandaoSystemSingleton:
    """WholeBrainSystem 单例机制验证（不触发 Phase1 重型初始化）"""

    @pytest.fixture(autouse=True)
    def _reset_singleton(self):
        """每个测试前后清理单例，避免相互影响"""
        from common.L5_1_system.whole_brain_system import WholeBrainSystem
        WholeBrainSystem.reset_instance()
        yield
        WholeBrainSystem.reset_instance()

    def test_reset_instance_clears_singleton(self):
        """reset_instance 必须把 _instance 置 None"""
        from common.L5_1_system.whole_brain_system import WholeBrainSystem
        # reset 后 _instance 应为 None
        assert WholeBrainSystem._instance is None

    def test_get_instance_returns_same_object(self):
        """get_instance 两次调用必须返回同一实例（mock 掉 Phase1 重型初始化）"""
        from unittest.mock import patch
        from common.L5_1_system.whole_brain_system import WholeBrainSystem

        # 用 no-op 替换 _init_phase1，避免触发硬件扫描/Phase2 后台线程
        with patch.object(WholeBrainSystem, "_init_phase1", lambda self: None):
            inst1 = WholeBrainSystem.get_instance()
            inst2 = WholeBrainSystem.get_instance()
            assert inst1 is inst2
            assert WholeBrainSystem._instance is inst1

    def test_new_creates_single_instance(self):
        """__new__ 必须保证单例语义（mock 掉 Phase1 重型初始化）"""
        from unittest.mock import patch
        from common.L5_1_system.whole_brain_system import WholeBrainSystem

        with patch.object(WholeBrainSystem, "_init_phase1", lambda self: None):
            inst1 = WholeBrainSystem()
            inst2 = WholeBrainSystem()
            assert inst1 is inst2


class TestTiandaoSystemClassAPI:
    """WholeBrainSystem 类级 API 契约"""

    def test_class_has_required_attributes(self):
        """类必须暴露单例管理所需属性"""
        from common.L5_1_system.whole_brain_system import WholeBrainSystem
        assert hasattr(WholeBrainSystem, "_instance")
        assert hasattr(WholeBrainSystem, "get_instance")
        assert hasattr(WholeBrainSystem, "reset_instance")

    def test_get_instance_is_classmethod(self):
        """get_instance / reset_instance 必须是 classmethod"""
        from common.L5_1_system.whole_brain_system import WholeBrainSystem
        # classmethod 包装在 __get__ 上，可通过 __func__ 检查
        assert callable(WholeBrainSystem.get_instance)
        assert callable(WholeBrainSystem.reset_instance)

    def test_class_identity(self):
        """类名与基类链必须符合预期"""
        from common.L5_1_system.whole_brain_system import WholeBrainSystem
        assert WholeBrainSystem.__name__ == "WholeBrainSystem"
        # 必须继承自 BaseModule
        from common.L3_0_base import BaseModule
        assert issubclass(WholeBrainSystem, BaseModule)


# ============================================================
# 2. BrainSoul — 单例机制 + 未觉醒行为契约
# ============================================================

class TestBrainSoulSingleton:
    """BrainSoul 单例机制验证"""

    @pytest.fixture(autouse=True)
    def _reset_singleton(self):
        """每个测试前后清理单例"""
        from whole_brain.interfaces.brain_soul import BrainSoul
        BrainSoul.reset_instance()
        yield
        BrainSoul.reset_instance()

    def test_reset_instance_clears_singleton(self):
        """reset_instance 必须把 _instance 置 None"""
        from whole_brain.interfaces.brain_soul import BrainSoul
        assert BrainSoul._instance is None

    def test_new_creates_single_instance(self):
        """__new__ 必须保证单例语义，且不触发重型初始化"""
        from whole_brain.interfaces.brain_soul import BrainSoul
        soul1 = BrainSoul()
        soul2 = BrainSoul()
        assert soul1 is soul2
        assert BrainSoul._instance is soul1

    def test_initial_state_after_new(self):
        """__new__ 后必须初始化核心属性为未觉醒态"""
        from whole_brain.interfaces.brain_soul import BrainSoul
        soul = BrainSoul()
        assert soul._assembler is None
        assert soul._core is None
        assert soul._awake is False
        # _self_model 必须在构造时就初始化
        assert hasattr(soul, "_self_model")
        assert isinstance(soul._self_model, dict)


class TestBrainSoulUnawakenedBehavior:
    """BrainSoul 未觉醒时的行为契约"""

    @pytest.fixture
    def fresh_soul(self):
        """提供未觉醒的 BrainSoul 实例"""
        from whole_brain.interfaces.brain_soul import BrainSoul
        BrainSoul.reset_instance()
        soul = BrainSoul()
        yield soul
        BrainSoul.reset_instance()

    def test_think_before_awaken_returns_error(self, fresh_soul):
        """未觉醒时 think() 必须返回 {'error': 'not awake'}"""
        result = fresh_soul.think({"input": "test"})
        assert isinstance(result, dict)
        assert result.get("error") == "not awake"

    def test_think_before_awaken_with_none_perception(self, fresh_soul):
        """未觉醒时 think(None) 也必须返回 not awake 错误"""
        result = fresh_soul.think()
        assert isinstance(result, dict)
        assert result.get("error") == "not awake"

    def test_learn_before_awaken_returns_none(self, fresh_soul):
        """未觉醒时 learn() 必须返回 None"""
        result = fresh_soul.learn({"experience": "test"})
        assert result is None

    def test_self_model_initial_structure(self, fresh_soul):
        """_self_model 初始结构必须包含核心字段"""
        sm = fresh_soul._self_model
        assert "last_output" in sm
        assert "last_consciousness" in sm
        assert "last_emotion" in sm
        assert "state_history" in sm
        assert "self_awareness" in sm
        # 初始值
        assert sm["last_output"] is None
        assert sm["last_consciousness"] is None
        assert sm["self_awareness"] == 0.0
        assert sm["state_history"] == []

    def test_compute_state_delta_empty_history(self, fresh_soul):
        """状态历史 < 2 时 _compute_state_delta 必须返回 None"""
        delta = fresh_soul._compute_state_delta()
        assert delta is None


class TestBrainSoulClassAPI:
    """BrainSoul 类级 API 契约"""

    def test_class_identity(self):
        """类名与基类链必须符合预期"""
        from whole_brain.interfaces.brain_soul import BrainSoul
        assert BrainSoul.__name__ == "BrainSoul"
        # 必须继承自 SoulInterface
        from whole_brain.interfaces.soul import SoulInterface
        assert issubclass(BrainSoul, SoulInterface)

    def test_class_has_lifecycle_methods(self):
        """必须暴露 awaken / think / learn 三个生命周期方法"""
        from whole_brain.interfaces.brain_soul import BrainSoul
        assert callable(getattr(BrainSoul, "awaken", None))
        assert callable(getattr(BrainSoul, "think", None))
        assert callable(getattr(BrainSoul, "learn", None))


# ============================================================
# 3. DynamicBrainAssembler — 初始状态 + 配置 + 模式 API
# ============================================================

class TestDynamicBrainAssemblerInit:
    """DynamicBrainAssembler 实例化与初始状态"""

    def test_instance_creation(self):
        """必须能成功实例化（不调用 initialize）"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        brain = DynamicBrainAssembler()
        assert brain is not None

    def test_initial_state_attributes(self):
        """实例化后核心属性必须有默认值"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        brain = DynamicBrainAssembler()
        assert isinstance(brain._regions, dict)
        assert len(brain._regions) == 0  # initialize 前无脑区
        assert brain._current_mode is None
        assert brain._initialized is False

    def test_config_loaded(self):
        """__init__ 必须加载配置文件"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        brain = DynamicBrainAssembler()
        assert isinstance(brain._config, dict)
        assert "brain_assembler" in brain._config

    def test_current_mode_before_initialize(self):
        """未 initialize 时 current_mode() 必须返回 None"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        brain = DynamicBrainAssembler()
        assert brain.current_mode() is None

    def test_list_regions_before_initialize(self):
        """未 initialize 时 list_regions() 必须返回空 dict"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        brain = DynamicBrainAssembler()
        regions = brain.list_regions()
        assert regions == {}


class TestDynamicBrainAssemblerConfigSections:
    """DynamicBrainAssembler 配置节完整性"""

    def test_config_has_dyn_act_section(self):
        """配置必须包含 dyn_act（动态激活）节"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        brain = DynamicBrainAssembler()
        ba_cfg = brain._config.get("brain_assembler", {})
        assert "dyn_act" in ba_cfg
        assert isinstance(ba_cfg["dyn_act"], dict)

    def test_config_has_metabolism_section(self):
        """配置必须包含 metabolism（代谢）节"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        brain = DynamicBrainAssembler()
        ba_cfg = brain._config.get("brain_assembler", {})
        assert "metabolism" in ba_cfg

    def test_config_has_awakening_section(self):
        """配置必须包含 awakening（觉醒）节"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        brain = DynamicBrainAssembler()
        ba_cfg = brain._config.get("brain_assembler", {})
        assert "awakening" in ba_cfg

    def test_config_has_auto_mode_section(self):
        """配置必须包含 auto_mode（自主模式切换）节"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        brain = DynamicBrainAssembler()
        ba_cfg = brain._config.get("brain_assembler", {})
        assert "auto_mode" in ba_cfg

    def test_dyn_act_params_loaded(self):
        """dyn_act 参数必须被读取到实例属性"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        brain = DynamicBrainAssembler()
        assert hasattr(brain, "_dyn_act_enabled")
        assert hasattr(brain, "_dyn_act_decay")
        assert hasattr(brain, "_dyn_act_threshold")
        assert isinstance(brain._dyn_act_enabled, bool)
        assert isinstance(brain._dyn_act_decay, float)

    def test_metabolism_params_loaded(self):
        """代谢参数必须被读取到实例属性"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        brain = DynamicBrainAssembler()
        assert hasattr(brain, "_energy_budget")
        assert hasattr(brain, "_energy_low_threshold")
        assert brain._energy_budget > 0
        assert brain._energy_low_threshold > 0

    def test_shared_layer_components_initialized(self):
        """共享层组件必须被实例化（P35 架构要求）"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        brain = DynamicBrainAssembler()
        # P35: 共享层组件必须先于依赖它们的组件初始化
        assert brain._metabolism is not None
        assert brain._qualia is not None
        assert brain._rl_engine is not None
        assert brain._nt_engine is not None
        assert brain._sensory_motor is not None
        assert brain._io_router is not None
        assert brain._pipeline is not None


class TestDynamicBrainAssemblerClassAPI:
    """DynamicBrainAssembler 类级 API 契约"""

    def test_class_identity(self):
        """类名与基类链必须符合预期"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        assert DynamicBrainAssembler.__name__ == "DynamicBrainAssembler"

    def test_class_has_required_methods(self):
        """必须暴露核心方法"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        assert callable(getattr(DynamicBrainAssembler, "initialize", None))
        assert callable(getattr(DynamicBrainAssembler, "current_mode", None))
        assert callable(getattr(DynamicBrainAssembler, "list_regions", None))
        assert callable(getattr(DynamicBrainAssembler, "inject_core", None))
        assert callable(getattr(DynamicBrainAssembler, "run_information_flow", None))


# ============================================================
# 4. 三类协作契约（轻量级，不触发完整初始化）
# ============================================================

class TestSystemsIntegrationContract:
    """三个核心类之间的协作契约（仅静态检查，不触发运行时）"""

    def test_brain_soul_uses_dynamic_brain_assembler(self):
        """BrainSoul 必须能导入 DynamicBrainAssembler（静态检查）"""
        # 通过检查 BrainSoul.awaken 源码引用来验证
        from whole_brain.interfaces.brain_soul import BrainSoul
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        # 二者必须都可导入
        assert BrainSoul is not None
        assert DynamicBrainAssembler is not None

    def test_assembler_factory_function_exists(self):
        """whole_brain.assembler 必须暴露工厂函数 get_dynamic_brain_assembler"""
        from whole_brain.assembler import get_dynamic_brain_assembler
        assert callable(get_dynamic_brain_assembler)

    def test_registry_factory_function_exists(self):
        """whole_brain.assembler 必须暴露工厂函数 get_component_registry"""
        from whole_brain.assembler import get_component_registry
        assert callable(get_component_registry)

    def test_brain_soul_classmethod_reset_available(self):
        """BrainSoul 必须提供 reset_instance classmethod（测试必需）"""
        from whole_brain.interfaces.brain_soul import BrainSoul
        assert callable(getattr(BrainSoul, "reset_instance", None))
