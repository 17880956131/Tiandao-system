# -*- coding: utf-8 -*-
"""P2-D4: 系统-模型分离验证测试

验证:
  1. 系统层不直接导入模型层模块
  2. 桥接器单例保证
  3. BaseBusinessSystem.bridge 属性可访问
"""

import sys
import os
import glob

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest


# ── 测试1: 系统层不直接导入模型层模块 ──

FORBIDDEN_PATTERNS = [
    'L4_0_engines.modeling',
    'L4_1_models',
    'self.assembling.model',
]

# 允许的例外（桥接器本身位于 L4_0_engines 下，需要排除）
ALLOWED_FILES_EXEMPT = [
    # bridge 模块自身 —— 这是允许的模型访问入口
    'model_system_bridge.py',
    # L4 引擎层内部文件不属于系统层
    'L4_0_engines',
    'L4_1_models',
    # tiandao 系统是框架编排器 (Bootstrap)，负责组装模型与系统，必须引用双方
    'systems' + os.sep + 'tiandao' + os.sep,
]


def _collect_system_files():
    """收集 systems/ 和 c4/ 下的所有 .py 文件"""
    base = os.path.dirname(os.path.dirname(__file__))
    src_dir = os.path.join(base, 'src')
    patterns = [
        os.path.join(src_dir, 'systems', '**', '*.py'),
        os.path.join(src_dir, 'common', 'L5_2_services', 'c4', '**', '*.py'),
    ]
    files = []
    for pattern in patterns:
        files.extend(glob.glob(pattern, recursive=True))
    return files


def _is_exempt(filepath: str) -> bool:
    """检查文件是否在豁免列表中"""
    for exempt in ALLOWED_FILES_EXEMPT:
        if exempt in filepath:
            return True
    return False


class TestSystemsDontImportModel:
    """测试: 系统层不直接导入模型层模块"""

    def test_system_files_dont_import_model_directly(self):
        """systems/ 和 c4/ 目录下的 .py 文件不包含直接模型导入"""
        files = _collect_system_files()
        violations = []

        for filepath in files:
            if _is_exempt(filepath):
                continue

            try:
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
            except Exception:
                continue

            for pattern in FORBIDDEN_PATTERNS:
                if pattern in content:
                    violations.append(f"{filepath} 直接引用了模型层: {pattern}")

        if violations:
            msg = "以下文件违反了系统-模型分离原则:\n" + "\n".join(violations)
            pytest.fail(msg)

    def test_bridge_import_is_allowed(self):
        """桥接器导入是被允许的 —— systems/ 和 c4/ 应该通过 import bridge 访问模型"""
        files = _collect_system_files()
        bridge_imports = []

        for filepath in files:
            if _is_exempt(filepath):
                continue
            try:
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
            except Exception:
                continue

            # 检查是否从 bridge 导入
            if 'from common.L4_0_engines.bridge' in content:
                bridge_imports.append(filepath)
            elif 'get_model_system_bridge' in content:
                bridge_imports.append(filepath)

        # 至少 tianji、consciousness/loop.py、desktop/loop.py 应该使用 bridge
        assert len(bridge_imports) >= 1, \
            "至少应有一个系统文件通过 bridge 访问模型"


# ── 测试2: 桥接器单例验证 ──

class TestBridgeIsSingleton:
    """测试: ModelSystemBridge 是单例"""

    def test_get_model_system_bridge_returns_same_instance(self):
        """多次调用 get_model_system_bridge() 返回同一实例"""
        from common.L4_0_engines.bridge.model_system_bridge import (
            get_model_system_bridge,
            ModelSystemBridge,
        )

        b1 = get_model_system_bridge()
        b2 = get_model_system_bridge()
        b3 = get_model_system_bridge()

        assert b1 is b2, "get_model_system_bridge() 应返回同一实例"
        assert b1 is b3, "get_model_system_bridge() 应返回同一实例"
        assert isinstance(b1, ModelSystemBridge), \
            "返回的应是 ModelSystemBridge 实例"

    def test_bridge_has_expected_interface(self):
        """桥接器提供预期的推理/训练/状态查询接口"""
        from common.L4_0_engines.bridge.model_system_bridge import get_model_system_bridge

        bridge = get_model_system_bridge()

        # 推理接口
        assert hasattr(bridge, 'infer') and callable(bridge.infer)
        assert hasattr(bridge, 'infer_batch') and callable(bridge.infer_batch)

        # 训练接口
        assert hasattr(bridge, 'train_step') and callable(bridge.train_step)

        # 状态查询
        assert hasattr(bridge, 'get_cognitive_state') and callable(bridge.get_cognitive_state)
        assert hasattr(bridge, 'get_brain_activity') and callable(bridge.get_brain_activity)
        assert hasattr(bridge, 'get_memory_snapshot') and callable(bridge.get_memory_snapshot)

        # 生命周期
        assert hasattr(bridge, 'bind') and callable(bridge.bind)
        assert hasattr(bridge, 'unbind') and callable(bridge.unbind)
        assert hasattr(bridge, 'is_ready')

        # 单例函数
        assert hasattr(bridge, 'get_metrics') and callable(bridge.get_metrics)


class TestBaseBusinessSystemBridge:
    """测试: BaseBusinessSystem 提供 bridge 属性"""

    def test_base_business_system_has_bridge_property(self):
        """BaseBusinessSystem 应暴露 self.bridge 属性"""
        from common.L3_0_base.base.business.system import BaseBusinessSystem

        sys_inst = BaseBusinessSystem(name="test_system")

        assert hasattr(sys_inst, 'bridge'), \
            "BaseBusinessSystem 应有 bridge 属性"

        bridge = sys_inst.bridge
        assert bridge is not None, "bridge 不应为 None"

        from common.L4_0_engines.bridge.model_system_bridge import ModelSystemBridge
        assert isinstance(bridge, ModelSystemBridge), \
            f"bridge 应为 ModelSystemBridge 实例, 实际为 {type(bridge)}"

    def test_bridge_is_lazy_initialized(self):
        """bridge 属性应为懒初始化"""
        from common.L3_0_base.base.business.system import BaseBusinessSystem

        sys_inst = BaseBusinessSystem(name="test_lazy")
        # 构造后 _bridge 应为 None（懒加载）
        assert sys_inst._bridge is None, \
            "_bridge 应在构造后保持 None（懒初始化）"

        # 首次访问触发初始化
        b = sys_inst.bridge
        assert b is not None
        assert sys_inst._bridge is b, "bridge 属性应缓存实例"

    def test_bridge_is_singleton_across_systems(self):
        """不同 BaseBusinessSystem 实例共享同一个 bridge 单例"""
        from common.L3_0_base.base.business.system import BaseBusinessSystem

        s1 = BaseBusinessSystem(name="sys_1")
        s2 = BaseBusinessSystem(name="sys_2")

        assert s1.bridge is s2.bridge, \
            "不同系统实例应共享同一个 bridge 单例"


# ── 测试3: 新建系统文件包含 @system_boundary 注释 ──

class TestSystemBoundaryAnnotations:
    """测试: 新建/修改的系统文件包含 @system_boundary 注释"""

    def test_tianji_has_boundary_annotation(self):
        """天机系统应有 @system_boundary 注释"""
        base = os.path.dirname(os.path.dirname(__file__))
        tianji_path = os.path.join(base, 'src', 'systems', 'tianji', '__init__.py')
        assert os.path.exists(tianji_path), f"文件不存在: {tianji_path}"
        with open(tianji_path, 'r', encoding='utf-8') as f:
            content = f.read()
        assert '@system_boundary' in content, \
            "tianji/__init__.py 应包含 @system_boundary 注释"
        assert 'bridge = get_model_system_bridge()' in content, \
            "tianji/__init__.py 应获取 bridge 实例"

    def test_consciousness_loop_has_boundary_annotation(self):
        """意识循环应有 @system_boundary 注释"""
        base = os.path.dirname(os.path.dirname(__file__))
        loop_path = os.path.join(base, 'src', 'common', 'L5_2_services',
                                 'c4', 'consciousness', 'loop.py')
        assert os.path.exists(loop_path), f"文件不存在: {loop_path}"
        with open(loop_path, 'r', encoding='utf-8') as f:
            content = f.read()
        assert '@system_boundary' in content, \
            "consciousness/loop.py 应包含 @system_boundary 注释"

    def test_desktop_loop_has_boundary_annotation(self):
        """桌面循环应有 @system_boundary 注释"""
        base = os.path.dirname(os.path.dirname(__file__))
        loop_path = os.path.join(base, 'src', 'common', 'L5_2_services',
                                 'c4', 'desktop', 'loop.py')
        assert os.path.exists(loop_path), f"文件不存在: {loop_path}"
        with open(loop_path, 'r', encoding='utf-8') as f:
            content = f.read()
        assert '@system_boundary' in content, \
            "desktop/loop.py 应包含 @system_boundary 注释"

    def test_c4_security_chain_has_boundary_annotation(self):
        """安全链应有 @system_boundary 注释"""
        base = os.path.dirname(os.path.dirname(__file__))
        chain_path = os.path.join(base, 'src', 'common', 'L5_2_services',
                                  'c4', 'security', 'chain.py')
        assert os.path.exists(chain_path), f"文件不存在: {chain_path}"
        with open(chain_path, 'r', encoding='utf-8') as f:
            content = f.read()
        assert '@system_boundary' in content, \
            "security/chain.py 应包含 @system_boundary 注释"
        assert 'uses_model=False' in content, \
            "security/chain.py 应标注 uses_model=False"
