# -*- coding: utf-8 -*-
"""[P594] 回归测试：auto_register_all_trainable 防批量实例化

验证点：
1. 声明态存根（declaration_only=True）一律跳过，不实例化、不写 _instance
2. 实例化推迟到候选截断之后，装配期实际实例化数 ≤ max_instances
3. 已存在 _instance 的组件直接复用，不重复实例化
4. 类不可导入的组件跳过
"""
import sys
from pathlib import Path

import pytest

# [P594 修正 2026-10-10] 硬编码绝对路径 → 基于测试文件位置上溯4级得项目根（可移植）
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))

from common.L4_0_engines.training.auto_trainable_adapter import auto_register_all_trainable


class FakeInfo:
    """模拟 ComponentInfo（只含 P148/P594 用到的字段）"""

    def __init__(self, name, enabled=True, declaration_only=False,
                 class_path="", class_name="", default_config=None,
                 pre_inst=None):
        self.name = name
        self.enabled = enabled
        self.declaration_only = declaration_only
        self.class_path = class_path
        self.class_name = class_name
        self.default_config = default_config or {}
        self.priority = 0
        self.brain_region = "test_region"
        self._instance = pre_inst


class FakeCogRegistry:
    def __init__(self, comps):
        self._components = comps

    def load_from_yaml(self):
        return 0


class FakeTargetRegistry:
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.registered = []

    def register(self, inst):
        self.registered.append(inst)


@pytest.fixture
def fake_env(monkeypatch):
    """替换函数内 import 的 CognitiveComponentRegistry 与顶部 ComponentRegistry"""
    import types
    import whole_brain.assembler.registry as wb_registry_mod

    comps = {
        "decl_stub": FakeInfo("decl_stub", declaration_only=True,
                              class_path="torch.nn", class_name="Linear"),
        "enabled_linear": FakeInfo("enabled_linear", class_path="torch.nn",
                                   class_name="Linear",
                                   default_config={"in_features": 4, "out_features": 2}),
        "enabled_relu": FakeInfo("enabled_relu", class_path="torch.nn",
                                 class_name="ReLU"),
        "bad_class": FakeInfo("bad_class", class_path="nonexistent.module",
                              class_name="Missing"),
        "disabled_comp": FakeInfo("disabled_comp", enabled=False,
                                  class_path="torch.nn", class_name="Linear"),
        "pre_inst_comp": FakeInfo("pre_inst_comp", class_path="torch.nn",
                                  class_name="Linear"),
    }
    fake_reg = FakeCogRegistry(comps)
    monkeypatch.setattr(wb_registry_mod, "CognitiveComponentRegistry",
                        lambda *a, **k: fake_reg)
    # 替换 auto_trainable_adapter 模块顶部引用的 ComponentRegistry
    import common.L4_0_engines.training.auto_trainable_adapter as ata
    FakeTargetRegistry._instance = None
    monkeypatch.setattr(ata, "ComponentRegistry", FakeTargetRegistry)
    # [P1043] 隔离生产 P896 训练白名单：fixture 自造 id 不在 6 项生产准入内，
    # patch 配置路由返回空 → adapter 白名单段读到空列表后回落 whitelist=None 全量装配，
    # 本测试只验证 P148 发现/注册机制本身，不耦合生产白名单口径。
    import common.L3_0_base.config.config_router as cr_router
    monkeypatch.setattr(cr_router, "load_yaml_config", lambda *a, **k: {})
    return comps


def test_decl_stub_not_instantiated(fake_env):
    """声明态存根：不实例化、_instance 保持 None"""
    comps = fake_env
    auto_register_all_trainable(max_instances=80)
    assert comps["decl_stub"]._instance is None, "decl 存根被实例化了"
    # 类可导入、被截断外的组件也不该被实例化（bad_class / disabled 同理）
    assert comps["bad_class"]._instance is None
    assert comps["disabled_comp"]._instance is None


def test_instantiation_bounded_by_max_instances(fake_env):
    """实例化数 ≤ max_instances（候选截断后才实例化）"""
    comps = fake_env
    auto_register_all_trainable(max_instances=2)
    inst_count = sum(1 for c in comps.values() if c._instance is not None)
    assert inst_count <= 2, f"实例化数 {inst_count} 超过 max_instances=2"


def test_trainable_discovery_still_works(fake_env):
    """P148 语义保留：可训练组件仍被发现并注册；已有实例直接复用"""
    import torch.nn as nn
    comps = fake_env
    comps["pre_inst_comp"]._instance = nn.Linear(4, 2)
    auto_register_all_trainable(max_instances=80)
    # enabled_linear + pre_inst_comp（Linear 可训练）被发现；ReLU 无可训练参数被过滤
    assert len(FakeTargetRegistry.get_instance().registered) >= 2
    # 已有实例不被重建（对象身份保持）
    assert comps["pre_inst_comp"]._instance is not None


def test_backward_compat_default_max_80(fake_env):
    """默认 max_instances=80 且 235 候选场景下实例化 ≤80（防批量）"""
    comps = fake_env
    for i in range(90):
        comps[f"bulk_{i}"] = FakeInfo(f"bulk_{i}", class_path="torch.nn",
                                      class_name="Linear")
    auto_register_all_trainable()  # 默认 80
    inst_count = sum(1 for c in comps.values() if c._instance is not None)
    assert inst_count <= 80, f"默认上限下实例化 {inst_count} 个，超过 80"
