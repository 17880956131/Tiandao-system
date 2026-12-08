# -*- coding: utf-8 -*-
"""P594 装配 verify_only 预加载模式 — 回归测试

覆盖：
- preload_all(instantiate=False)：只验证导入（_verify_ok），不实例化（_instance 恒 None）
- preload_all(instantiate=True)：全量实例化（旧行为，向后兼容）
- 导入失败组件在 verify_only 下仍记为 failed（验证能力不丢）
"""
import types

import pytest

from common.L4_0_engines.system.component_registry import (
    CognitiveComponentRegistry,
)


def _make_info(name, class_path, class_name, enabled=True,
               declaration_only=False):
    """构造 ComponentInfo（dataclass，走真实字段）"""
    from common.L4_0_engines.system.component_registry import ComponentInfo
    return ComponentInfo(
        name=name, category="test", class_path=class_path,
        class_name=class_name, enabled=enabled,
        declaration_only=declaration_only,
    )


class _FakeCls:
    def __init__(self, **kwargs):
        pass


def _mk_registry_with(infos):
    reg = CognitiveComponentRegistry.__new__(CognitiveComponentRegistry)
    reg._components = {i.name: i for i in infos}
    reg._preloading = False
    # 让 load_class 返回可导入假类（不真 import，避免环境依赖）
    for i in infos:
        i._cls = _FakeCls if i.class_name == "FakeCls" else None
    return reg


def test_verify_only_no_instantiation():
    """verify_only：全部验证导入通过，但 _instance 恒 None（不加载到 CPU）"""
    infos = [_make_info("a", "mod.a", "FakeCls"),
             _make_info("b", "mod.b", "FakeCls")]
    reg = _mk_registry_with(infos)
    report = reg.preload_all(instantiate=False)
    assert report["mode"] == "verify_only"
    assert report["total"] == 2
    assert report["ok"] == 2
    assert report["failed"] == 0
    for i in infos:
        assert i._verify_ok is True
        assert i._instance is None  # 核心：不实例化
        assert i._preload_ok is False  # get_preloaded 仍返回 None


def test_full_mode_backward_compat():
    """full（旧行为）：实例化成功且 _preload_ok=True"""
    infos = [_make_info("a", "mod.a", "FakeCls")]
    reg = _mk_registry_with(infos)
    report = reg.preload_all(instantiate=True)
    assert report["mode"] == "full"
    assert report["ok"] == 1
    assert infos[0]._instance is not None
    assert infos[0]._preload_ok is True


def test_verify_only_keeps_failed_detection():
    """verify_only 仍捕获导入失败（load_class=None → failed），验证能力不丢"""
    infos = [_make_info("bad", "mod.bad", "NoSuchCls")]
    reg = _mk_registry_with(infos)
    report = reg.preload_all(instantiate=False)
    assert report["total"] == 1
    assert report["failed"] == 1
    assert infos[0]._preload_error == "类导入失败"


def test_verify_only_skips_disabled_declaration():
    """verify_only 跳过 disabled/declaration_only（与 full 一致）"""
    infos = [_make_info("d", "mod.d", "FakeCls", enabled=False),
             _make_info("c", "mod.c", "FakeCls", declaration_only=True)]
    reg = _mk_registry_with(infos)
    report = reg.preload_all(instantiate=False)
    assert report["skipped"] == 2
    assert report["ok"] == 0


def test_get_preloaded_returns_none_in_verify_only():
    """verify_only 下 get_preloaded 返回 None（消费走懒加载兜底，不误报预加载成功）"""
    infos = [_make_info("a", "mod.a", "FakeCls")]
    reg = _mk_registry_with(infos)
    reg.preload_all(instantiate=False)
    assert reg.get_preloaded("a") is None
