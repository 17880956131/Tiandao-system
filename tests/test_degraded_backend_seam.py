# -*- coding: utf-8 -*-
"""阶段A 降级语义归一 — characterization / 兼容安全网。

覆盖方案A 接入统一接口的 5 个生产兜底槽位：
  - 旧名 / 新名解析到同一类对象；
  - 旧 dotted class_path 经 importlib 仍可解析；
  - 经 DelegatingExternalBackend 装配后接缝层 ``is_available()=False``、
    ``degraded_reason`` 非空、``degraded=True``、能力声明存在；
  - 兜底输出与原行为一致（echo / 快照 / 自研降级模块维度不变）；
  - 工厂旧字符串键 ``"mock"`` / ``"stub"`` 与包级旧名 import 继续可用。

不写真实持久化；仅内存态构造与一次前向校验。测试内不使用绝对路径（规则T）。
"""
import importlib

import pytest

from common.L3_0_base.base.external_backend import (
    DelegatingExternalBackend,
    build_external_backend,
    registered_kinds,
)


# kind -> (旧 dotted 路径, 新 dotted 路径, 构造 settings)
_SLOTS = {
    "degraded_model_provider": (
        "common.L3_0_base.base.model_provider.mock_provider.MockModelProvider",
        "common.L3_0_base.base.model_provider.mock_provider.OfflineModelProvider",
        {},
    ),
    "degraded_reasoner": (
        "common.L4_0_engines.agents.reasoners.stub_reasoner.StubReasoner",
        "common.L4_0_engines.agents.reasoners.stub_reasoner.DegradedReasoner",
        {},
    ),
    "degraded_governance": (
        "common.L3_0_base.hardware.mobile.governance_mock.MockGovernanceBackend",
        "common.L3_0_base.hardware.mobile.governance_mock.OfflineGovernanceBackend",
        {},
    ),
    "degraded_llm_embedding": (
        "common.L4_1_models.matrix.embedding_adapter.StubLLMEmbeddingAdapter",
        "common.L4_1_models.matrix.embedding_adapter.DegradedLLMEmbeddingAdapter",
        {"vocab_size": 16, "embed_dim": 8, "device": "cpu"},
    ),
    "degraded_sota_backbone": (
        "common.L4_1_models.sensory.backbone_adapter.StubSOTABackboneAdapter",
        "common.L4_1_models.sensory.backbone_adapter.DegradedSOTABackboneAdapter",
        {"feature_dim": 8, "device": "cpu"},
    ),
}


def _load(dotted: str):
    module_name, _, class_name = dotted.rpartition(".")
    return getattr(importlib.import_module(module_name), class_name)


# ──────────────────────────────────────────────────────────────────────────
# 别名同一性 + 旧路径可解析
# ──────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("kind", list(_SLOTS.keys()))
def test_old_and_new_names_are_same_class(kind):
    old_path, new_path, _ = _SLOTS[kind]
    old_cls = _load(old_path)
    new_cls = _load(new_path)
    assert old_cls is new_cls, f"{kind}: 旧名与新名未指向同一类"


@pytest.mark.parametrize("kind", list(_SLOTS.keys()))
def test_old_dotted_class_path_still_resolves(kind):
    old_path, _, _ = _SLOTS[kind]
    module_name, _, class_name = old_path.rpartition(".")
    mod = importlib.import_module(module_name)
    assert hasattr(mod, class_name), f"{kind}: 旧类名 {class_name} 不在模块 {module_name}"


# ──────────────────────────────────────────────────────────────────────────
# 接缝层降级状态
# ──────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("kind", list(_SLOTS.keys()))
def test_seam_marks_degraded_unavailable_with_reason(kind):
    _, _, settings = _SLOTS[kind]
    backend = build_external_backend({"kind": kind, "settings": dict(settings)})
    try:
        assert isinstance(backend, DelegatingExternalBackend)
        assert backend.BACKEND_KIND == kind
        # 接缝层强制不可用（目标类自身可用性语义未被翻转）
        assert backend.is_available() is False
        reason = backend.degraded_reason()
        assert isinstance(reason, str) and reason.strip(), f"{kind}: degraded_reason 为空"
        capabilities = backend.get_capabilities()
        assert isinstance(capabilities, dict) and capabilities, f"{kind}: 能力声明为空"

        status = backend.get_status()
        assert status["available"] is False
        assert status["degraded"] is True
        assert status["degraded_reason"] == reason
        assert status["capabilities"] == capabilities
    finally:
        backend.shutdown()


def test_degraded_kinds_registered():
    kinds = set(registered_kinds())
    for kind in _SLOTS:
        assert kind in kinds


# ──────────────────────────────────────────────────────────────────────────
# 兜底行为与原实现一致
# ──────────────────────────────────────────────────────────────────────────

def test_provider_echo_behavior_preserved():
    from common.L3_0_base.base.model_provider.types import ChatMessage
    backend = build_external_backend({"kind": "degraded_model_provider"})
    try:
        target = backend.target
        resp = target.chat([ChatMessage.user("hello world")])
        assert resp.ok is True
        assert resp.content == "[mock] hello world"
        structured = target.generate_structured([], {"type": "object"})
        assert isinstance(structured, dict)
    finally:
        backend.shutdown()


def test_reasoner_echo_behavior_preserved():
    from common.L3_0_base.base.reasoner.reasoner import ReasonRequest
    backend = build_external_backend({"kind": "degraded_reasoner"})
    try:
        target = backend.target
        resp = target.reason(ReasonRequest(prompt="hello world"))
        assert resp.ok is True
        assert resp.backend == "stub"
        assert "hello world" in resp.text
        assert target.complete("test") == "test" or isinstance(target.complete("test"), str)
    finally:
        backend.shutdown()


def test_governance_canned_data_preserved():
    backend = build_external_backend({"kind": "degraded_governance"})
    try:
        target = backend.target
        snap = target.get_battery_snapshot()
        assert snap["level"] == 82
        pkgs = target.get_package_list()
        assert len(pkgs) == 3
        uninstall = target.uninstall_package("com.tencent.mm")
        assert uninstall["success"] is True
    finally:
        backend.shutdown()


def test_llm_embedding_fallback_dimensions_preserved():
    torch = pytest.importorskip("torch")
    backend = build_external_backend({
        "kind": "degraded_llm_embedding",
        "settings": {"vocab_size": 16, "embed_dim": 8},
    })
    try:
        target = backend.target
        # 自研降级 nn.Embedding，标签沿用原 StubLLM- 前缀（行为零变化）
        assert target.source_name.startswith("StubLLM-")
        ids = torch.tensor([[0, 1, 2]], device="cpu")
        out = target.encode_tokens(ids)
        assert tuple(out.shape) == (1, 3, 8)
    finally:
        backend.shutdown()


def test_sota_backbone_fallback_dimensions_preserved():
    torch = pytest.importorskip("torch")
    backend = build_external_backend({
        "kind": "degraded_sota_backbone",
        "settings": {"feature_dim": 8},
    })
    try:
        target = backend.target
        assert target.backbone_name.startswith("StubSOTA-")
        img = torch.randn(1, 3, 32, 32, device="cpu")
        out = target.encode(img)
        assert tuple(out.shape) == (1, 8)
    finally:
        backend.shutdown()


# ──────────────────────────────────────────────────────────────────────────
# 工厂旧字符串键 / 包级旧名 import 兼容
# ──────────────────────────────────────────────────────────────────────────

def test_provider_factory_mock_key_still_builds():
    from common.L3_0_base.base.model_provider.factory import ModelProviderFactory
    from common.L3_0_base.base.model_provider import MockModelProvider, OfflineModelProvider
    assert MockModelProvider is OfflineModelProvider

    factory = ModelProviderFactory()
    provider = factory._build_mock("mock_fallback", {})
    assert isinstance(provider, MockModelProvider)
    assert isinstance(provider, OfflineModelProvider)


def test_reasoner_factory_stub_key_still_builds():
    from common.L4_0_engines.agents.reasoners.reasoner_factory import _build_stub
    from common.L4_0_engines.agents.reasoners import (
        StubReasoner,
        DegradedReasoner,
    )
    assert StubReasoner is DegradedReasoner

    reasoner = _build_stub({})
    assert isinstance(reasoner, StubReasoner)
    assert isinstance(reasoner, DegradedReasoner)
    assert reasoner.BACKEND_NAME == "stub"
