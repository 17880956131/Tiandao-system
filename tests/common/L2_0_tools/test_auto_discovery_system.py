# -*- coding: utf-8 -*-
"""
模块自动接入系统测试 — 覆盖核心系统的零测试缺口

测试范围:
  1. ModuleAutoDiscovery — _tiandao_meta 解析
  2. AutoBaseModuleMeta / @auto_base — 自动基类继承
  3. ConfigAutoGenerator — 配置自动生成
  4. RuntimeCallOrchestrator — was_executed 去重保护
  5. AutoRegistrationEngine — existence 检查
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path

# 确保项目根目录在 path 中
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC_ROOT = os.path.join(_PROJECT_ROOT, "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)


class TestModuleAutoDiscovery(unittest.TestCase):
    """测试 ModuleAutoDiscovery 的 _tiandao_meta 解析"""

    def setUp(self):
        from common.L2_0_tools.module_auto_discovery import ModuleAutoDiscovery
        self.DiscoveryClass = ModuleAutoDiscovery

    def test_parse_file_with_tiandao_meta(self):
        """测试解析含 _tiandao_meta 的文件"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src_dir = os.path.join(tmpdir, "src")
            os.makedirs(src_dir, exist_ok=True)
            test_file = os.path.join(src_dir, "test_module.py")
            with open(test_file, "w", encoding="utf-8") as f:
                f.write('''
class TestModule:
    _tiandao_meta = {
        "name": "test_module",
        "brain_region": "prefrontal_cortex",
        "brain_function": "测试模块",
        "capabilities": ["test"],
        "call_site": "cognitive_post",
        "call_method": "process",
    }
    def process(self, state):
        return state
''')

            discoverer = self.DiscoveryClass(project_root=tmpdir)
            discoverer.src_root = src_dir
            modules = discoverer.discover_all()

            self.assertEqual(len(modules), 1)
            self.assertEqual(modules[0]["name"], "test_module")
            self.assertEqual(modules[0]["_class_name"], "TestModule")
            self.assertEqual(modules[0]["brain_region"], "prefrontal_cortex")

    def test_parse_file_without_meta(self):
        """测试不含 _tiandao_meta 的文件应被忽略"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src_dir = os.path.join(tmpdir, "src")
            os.makedirs(src_dir, exist_ok=True)
            test_file = os.path.join(src_dir, "plain_module.py")
            with open(test_file, "w", encoding="utf-8") as f:
                f.write('''
class PlainModule:
    def __init__(self):
        pass
''')

            discoverer = self.DiscoveryClass(project_root=tmpdir)
            discoverer.src_root = src_dir
            modules = discoverer.discover_all()

            self.assertEqual(len(modules), 0)

    def test_default_meta_merged(self):
        """测试默认元数据是否被正确合并"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src_dir = os.path.join(tmpdir, "src")
            os.makedirs(src_dir, exist_ok=True)
            test_file = os.path.join(src_dir, "min_module.py")
            with open(test_file, "w", encoding="utf-8") as f:
                f.write('''
class MinModule:
    _tiandao_meta = {
        "name": "min_module",
    }
''')

            discoverer = self.DiscoveryClass(project_root=tmpdir)
            discoverer.src_root = src_dir
            modules = discoverer.discover_all()

            self.assertEqual(len(modules), 1)
            meta = modules[0]
            self.assertEqual(meta["name"], "min_module")
            self.assertEqual(meta["call_site"], "aux_post")  # 默认值
            self.assertEqual(meta["priority"], 100)  # 默认值
            self.assertTrue(meta["enabled"])  # 默认值


class TestAutoBaseModule(unittest.TestCase):
    """测试 AutoBaseModuleMeta 和 @auto_base"""

    def test_metaclass_auto_inherits_base_module(self):
        """测试元类自动继承 BaseModule"""
        from common.L2_0_tools.module_auto_base import AutoBaseModuleMeta
        from common.L3_0_base import BaseModule

        class TestAutoModule(metaclass=AutoBaseModuleMeta):
            _tiandao_meta = {
                "name": "test_auto_module",
                "brain_region": "prefrontal_cortex",
                "brain_function": "测试自动继承",
            }

        self.assertTrue(issubclass(TestAutoModule, BaseModule))
        self.assertTrue(hasattr(TestAutoModule, "initialize"))
        self.assertTrue(hasattr(TestAutoModule, "shutdown"))
        self.assertTrue(hasattr(TestAutoModule, "reset"))

    def test_auto_base_decorator(self):
        """测试 @auto_base 装饰器"""
        from common.L2_0_tools.module_auto_base import auto_base
        from common.L3_0_base import BaseModule

        @auto_base
        class DecoratedTestModule:
            _tiandao_meta = {
                "name": "decorated_test",
                "brain_region": "hippocampus",
                "brain_function": "装饰器测试",
            }

        self.assertTrue(issubclass(DecoratedTestModule, BaseModule))
        self.assertTrue(hasattr(DecoratedTestModule, "initialize"))

    def test_class_without_meta_not_affected(self):
        """不含 _tiandao_meta 的类不应被元类处理"""
        from common.L2_0_tools.module_auto_base import AutoBaseModuleMeta

        class PlainModule(metaclass=AutoBaseModuleMeta):
            pass

        self.assertNotIn("_tiandao_meta", PlainModule.__dict__)

    def test_layer_assignment(self):
        """测试脑区到金字塔层次的映射"""
        from common.L2_0_tools.module_auto_base import get_layer_for_brain_region

        self.assertEqual(get_layer_for_brain_region("prefrontal_cortex"), "L4_1_models/cognitive")
        self.assertEqual(get_layer_for_brain_region("hippocampus"), "L4_1_models/memory")
        self.assertEqual(get_layer_for_brain_region("thalamus"), "L4_1_models/neural")
        self.assertEqual(get_layer_for_brain_region("motor_cortex"), "L4_1_models/neural/special")
        self.assertEqual(get_layer_for_brain_region("unknown_region"), "L4_1_models/cognitive")  # 默认


class TestRuntimeOrchestratorDedup(unittest.TestCase):
    """测试 RuntimeCallOrchestrator 的去重保护机制"""

    def setUp(self):
        from common.L2_0_tools.connectors.runtime_orchestrator import RuntimeCallOrchestrator
        self.OrchestratorClass = RuntimeCallOrchestrator

    def test_executed_this_step_tracking(self):
        """测试 _executed_this_step 字典记录"""
        orch = self.OrchestratorClass({}, orchestrator_ref=None)

        # 初始状态应为空
        self.assertEqual(len(orch._executed_this_step), 0)

        # 模拟记录执行
        orch._executed_this_step["test_module"] = "forward_core"
        self.assertTrue(orch.was_executed("test_module"))
        self.assertFalse(orch.was_executed("other_module"))

    def test_set_step_context_clears_history(self):
        """测试 set_step_context 清空历史记录"""
        orch = self.OrchestratorClass({}, orchestrator_ref=None)
        orch._executed_this_step["module_a"] = "encode_pre"
        self.assertEqual(len(orch._executed_this_step), 1)

        # set_step_context 应清空记录
        orch.set_step_context(step=1, phase_name="test", compute_aux=True)
        self.assertEqual(len(orch._executed_this_step), 0)

    def test_was_executed_returns_false_for_unknown(self):
        """测试未知模块返回 False"""
        orch = self.OrchestratorClass({}, orchestrator_ref=None)
        self.assertFalse(orch.was_executed("nonexistent"))


class TestConfigAutoGenerator(unittest.TestCase):
    """测试 ConfigAutoGenerator 配置生成"""

    def test_generate_wiring_rule(self):
        """测试 wiring_rule 生成"""
        from common.L2_0_tools.module_auto_discovery import ConfigAutoGenerator

        gen = ConfigAutoGenerator()
        meta = {
            "name": "test_gen_module",
            "_import_path": "common.L4_1_models.cognitive.test",
            "_class_name": "TestGenModule",
            "brain_region": "prefrontal_cortex",
            "brain_function": "测试生成",
            "priority": 120,
            "pyramid_direction": "down",
            "target_system": "metacognition_system",
            "init_args": {"dim": 64},
        }

        configs = gen.generate_for_module(meta)
        wiring = configs["wiring_rule"]

        self.assertEqual(wiring["id"], "bootstrap_test_gen_module")
        self.assertEqual(wiring["priority"], 120)
        self.assertEqual(wiring["component"]["import_path"], "common.L4_1_models.cognitive.test")
        self.assertEqual(wiring["component"]["class_name"], "TestGenModule")
        self.assertEqual(wiring["component"]["target_key"], "test_gen_module")
        self.assertEqual(wiring["component"]["init_args"], {"dim": 64})

    def test_generate_call_spec(self):
        """测试 call_spec 生成"""
        from common.L2_0_tools.module_auto_discovery import ConfigAutoGenerator

        gen = ConfigAutoGenerator()
        meta = {
            "name": "test_call_module",
            "_import_path": "common.test",
            "_class_name": "TestCall",
            "brain_region": "prefrontal_cortex",
            "call_site": "cognitive_post",
            "call_method": "process",
            "call_interval": 5,
            "priority": 80,
            "requires": ["other_module"],
        }

        configs = gen.generate_for_module(meta)
        call_spec = configs["call_spec"]

        self.assertIn("test_call_module", call_spec)
        spec = call_spec["test_call_module"][0]
        self.assertEqual(spec["call_site"], "cognitive_post")
        self.assertEqual(spec["call_method"], "process")
        self.assertEqual(spec["call_condition"]["interval"], 5)
        self.assertEqual(spec["call_condition"]["requires"], ["other_module"])

    def test_generate_assembly_entry(self):
        """测试 assembly_entry 生成"""
        from common.L2_0_tools.module_auto_discovery import ConfigAutoGenerator

        gen = ConfigAutoGenerator()
        meta = {
            "name": "test_asm_module",
            "_import_path": "common.test",
            "_class_name": "TestAsm",
            "brain_region": "thalamus",
            "brain_function": "测试 assembly",
            "capabilities": ["sensory_gating"],
            "priority": 25,
            "role": "auxiliary",
        }

        configs = gen.generate_for_module(meta)
        asm = configs["assembly_entry"]

        self.assertEqual(asm["name"], "test_asm_module")
        self.assertEqual(asm["brain_region"], "thalamus")
        self.assertEqual(asm["capabilities"], ["sensory_gating"])
        self.assertEqual(asm["priority"], 25)
        self.assertTrue(asm["enabled"])


class TestAutoRegistrationExistenceCheck(unittest.TestCase):
    """测试 AutoRegistrationEngine 的 existence 检查"""

    def test_register_skips_existing(self):
        """测试已存在的模块不会被覆盖"""
        from common.L2_0_tools.module_auto_discovery import AutoRegistrationEngine

        mock_orch = MagicMock()
        existing_instance = MagicMock()
        mock_orch._extension_modules = {"existing_module": existing_instance}

        engine = AutoRegistrationEngine(orchestrator_ref=mock_orch)
        meta = {
            "name": "existing_module",
            "_import_path": "common.test",
            "_class_name": "TestClass",
            "init_args": {},
        }

        # 调用 _register_module
        engine._register_module(meta)

        # 应保留原实例，不覆盖
        self.assertIs(mock_orch._extension_modules["existing_module"], existing_instance)

    def test_register_new_module(self):
        """测试新模块能被正确注册"""
        from common.L2_0_tools.module_auto_discovery import AutoRegistrationEngine

        mock_orch = MagicMock()
        mock_orch._extension_modules = {}

        engine = AutoRegistrationEngine(orchestrator_ref=mock_orch)

        # 使用一个确定存在的可导入类
        meta = {
            "name": "brand_new_module",
            "_import_path": "collections",
            "_class_name": "OrderedDict",
            "init_args": {},
        }

        engine._register_module(meta)
        self.assertIn("brand_new_module", mock_orch._extension_modules)


class TestPyramidHierarchyMapping(unittest.TestCase):
    """测试金字塔层次映射完整性"""

    def test_all_brain_regions_mapped(self):
        """测试所有主要脑区都有层次映射"""
        from common.L2_0_tools.module_auto_base import BRAIN_REGION_TO_LAYER

        required_regions = [
            "prefrontal_cortex", "hippocampus", "thalamus",
            "basal_ganglia", "cerebellum", "motor_cortex",
            "parietal_lobe", "occipital_lobe", "hilbert_space",
        ]
        for region in required_regions:
            self.assertIn(region, BRAIN_REGION_TO_LAYER, f"缺少脑区映射: {region}")

    def test_layer_prefix_valid(self):
        """测试所有层次路径都有 L0-L5 前缀"""
        from common.L2_0_tools.module_auto_base import BRAIN_REGION_TO_LAYER

        for region, layer in BRAIN_REGION_TO_LAYER.items():
            if region == "default":
                continue
            self.assertTrue(
                any(layer.startswith(f"L{i}") for i in range(6)),
                f"层次路径 {layer} 缺少 L0-L5 前缀"
            )


if __name__ == "__main__":
    unittest.main()
