# -*- coding: utf-8 -*-
"""#71 外部后端统一适配接口 — characterization / 装配安全网。

覆盖：
  - 接口/工厂/适配壳导入路径；
  - ABC 不可直接实例化，抽象方法契约；
  - 配置驱动装配（注册表 kind 槽位 + 显式 class_path 两条路径）；
  - 委托调用到既有 OSS 知识图谱后端，行为/类型原样保留；
  - 状态 in-memory round-trip（实例间不串状态）；
  - 可用性/降级状态汇总、禁用槽位、不可用 fallback 语义、未知方法报错。

不写真实持久化快照（避免污染数据目录）；仅做内存态节点/边校验。
"""
import importlib

import pytest

from common.L3_0_base.base.external_backend import (
    DelegatingExternalBackend,
    ExternalBackend,
    ExternalBackendConfig,
    ExternalBackendUnavailableError,
    build_external_backend,
    register_target,
    registered_kinds,
)


# ──────────────────────────────────────────────────────────────────────────
# 导入与类型契约
# ──────────────────────────────────────────────────────────────────────────

def test_package_symbols_importable():
    assert issubclass(ExternalBackend, object)
    assert issubclass(DelegatingExternalBackend, ExternalBackend)


def test_abc_cannot_be_instantiated():
    with pytest.raises(TypeError):
        ExternalBackend()  # type: ignore[abstract]


def test_config_schema_defaults():
    cfg = ExternalBackendConfig(kind="demo")
    assert cfg.kind == "demo"
    assert cfg.enabled is True
    assert cfg.settings == {}
    assert cfg.fallback == "degraded"
    assert cfg.capabilities == {}


def test_registered_reference_kind_present():
    assert "oss_knowledge_graph" in registered_kinds()


# ──────────────────────────────────────────────────────────────────────────
# 装配：注册表 kind 槽位
# ──────────────────────────────────────────────────────────────────────────

def test_build_from_registered_kind_delegates_to_target():
    backend = build_external_backend({
        "kind": "oss_knowledge_graph",
        "settings": {"name": "char_kg_a"},
    })
    try:
        assert isinstance(backend, DelegatingExternalBackend)
        assert backend.BACKEND_KIND == "oss_knowledge_graph"

        target_cls = importlib.import_module(
            "common.L2_0_tools.communication.networking.oss_connector"
        ).OSSKnowledgeGraph
        assert isinstance(backend.target, target_cls)

        backend.invoke("add_node", {"node_id": "n1"})
        backend.invoke("add_node", {"node_id": "n2"})
        backend.invoke("add_edge", {"src": "n1", "dst": "n2"})

        nodes = backend.invoke("get_all_nodes")
        edges = backend.invoke("get_all_edges")
        # 依赖缺失走 dict 降级时节点不落库；可用时校验图谱写入。
        if backend.is_available():
            assert "n1" in nodes and "n2" in nodes
            assert ("n1", "n2") in edges
    finally:
        backend.shutdown()


def test_status_reports_availability_and_capabilities():
    backend = build_external_backend({
        "kind": "oss_knowledge_graph",
        "settings": {"name": "char_kg_status"},
    })
    try:
        status = backend.get_status()
        assert status["backend_kind"] == "oss_knowledge_graph"
        assert "available" in status
        assert "degraded" in status
        assert status["capabilities"]["domain"] == "knowledge_graph"
        assert status["capabilities"]["persistence"] == "json_snapshot"
        # 生命周期状态来自 BaseModule
        assert status["initialized"] is True
        assert status["shutdown"] is False
    finally:
        backend.shutdown()


# ──────────────────────────────────────────────────────────────────────────
# 装配：显式 class_path
# ──────────────────────────────────────────────────────────────────────────

def test_build_from_explicit_class_path():
    backend = build_external_backend({
        "kind": "inline_kg",
        "class_path": "common.L2_0_tools.communication.networking.oss_connector.OSSKnowledgeGraph",
        "settings": {"name": "char_kg_inline"},
    })
    try:
        assert backend.BACKEND_KIND == "inline_kg"
        backend.invoke("add_node", {"node_id": "x"})
        if backend.is_available():
            assert "x" in backend.invoke("get_all_nodes")
    finally:
        backend.shutdown()


# ──────────────────────────────────────────────────────────────────────────
# 状态 round-trip：实例间内存态不共享
# ──────────────────────────────────────────────────────────────────────────

def test_in_memory_state_isolated_between_instances():
    first = build_external_backend({
        "kind": "oss_knowledge_graph",
        "settings": {"name": "char_kg_first"},
    })
    first.invoke("add_node", {"node_id": "persisted"})
    if first.is_available():
        assert "persisted" in first.invoke("get_all_nodes")

    second = build_external_backend({
        "kind": "oss_knowledge_graph",
        "settings": {"name": "char_kg_second"},
    })
    try:
        # 新实例为独立内存态，不继承 first 的节点
        assert "persisted" not in second.invoke("get_all_nodes")
    finally:
        second.shutdown()
    first.shutdown()


# ──────────────────────────────────────────────────────────────────────────
# 降级 / 禁用 / 报错语义
# ──────────────────────────────────────────────────────────────────────────

def test_disabled_slot_returns_none():
    assert build_external_backend({"kind": "oss_knowledge_graph", "enabled": False}) is None


def test_unresolvable_class_path_degraded_returns_none():
    result = build_external_backend({
        "kind": "missing",
        "class_path": "common.no_such.pkg.NoSuchClass",
        "fallback": "degraded",
    })
    assert result is None


def test_unresolvable_class_path_unavailable_raises():
    with pytest.raises(ExternalBackendUnavailableError):
        build_external_backend({
            "kind": "missing",
            "class_path": "common.no_such.pkg.NoSuchClass",
            "fallback": "unavailable",
        })


def test_unknown_method_raises_attribute_error():
    backend = build_external_backend({
        "kind": "oss_knowledge_graph",
        "settings": {"name": "char_kg_unknown"},
    })
    try:
        with pytest.raises(AttributeError):
            backend.invoke("method_does_not_exist")
    finally:
        backend.shutdown()


def test_register_target_slot_recorded():
    register_target(
        "char_demo_slot",
        "common.L2_0_tools.communication.networking.oss_connector.OSSKnowledgeGraph",
        capabilities={"domain": "demo"},
    )
    assert "char_demo_slot" in registered_kinds()
