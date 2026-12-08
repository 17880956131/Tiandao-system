import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestBaseReasoner:
    def test_import_from_foundation(self):
        from tiandao.foundation import BaseReasoner, ReasonRequest, ReasonResponse
        assert BaseReasoner is not None

    def test_response_to_dict(self):
        from tiandao.foundation import ReasonResponse
        r = ReasonResponse(text="hi", backend="stub")
        d = r.to_dict()
        assert d["text"] == "hi" and d["backend"] == "stub"


class TestStubReasoner:
    def test_reason_text(self):
        from tiandao.engines.agents.reasoners import StubReasoner
        from tiandao.foundation import ReasonRequest
        r = StubReasoner().reason(ReasonRequest(prompt="hello world"))
        assert r.ok is True
        assert r.backend == "stub"
        assert "hello" in r.text

    def test_reason_tool_selection(self):
        from tiandao.engines.agents.reasoners import StubReasoner
        from tiandao.foundation import ReasonRequest
        r = StubReasoner().reason(ReasonRequest(
            prompt="q", tools=[{"name": "search_knowledge"}]))
        assert len(r.tool_calls) == 1
        assert r.tool_calls[0]["name"] == "search_knowledge"

    def test_always_available(self):
        from tiandao.engines.agents.reasoners import StubReasoner
        assert StubReasoner().is_available() is True

    def test_complete(self):
        from tiandao.engines.agents.reasoners import StubReasoner
        assert isinstance(StubReasoner().complete("test"), str)


class TestOllamaReasoner:
    def test_backend_name(self):
        from tiandao.engines.agents.reasoners import OllamaReasoner
        assert OllamaReasoner().backend == "ollama"

    def test_unavailable_returns_error(self):
        from tiandao.engines.agents.reasoners import OllamaReasoner
        from tiandao.foundation import ReasonRequest
        o = OllamaReasoner(host="http://localhost:59999")
        if not o.is_available():
            r = o.reason(ReasonRequest(prompt="x"))
            assert r.ok is False


class TestLocalModelReasoner:
    def test_backend_name(self):
        from tiandao.engines.agents.reasoners import LocalModelReasoner
        assert LocalModelReasoner().backend == "local"


class TestReasonerFactory:
    def test_get_reasoner_returns_instance(self):
        from tiandao.engines.agents.reasoners import get_reasoner
        from tiandao.foundation import BaseReasoner
        assert isinstance(get_reasoner(), BaseReasoner)

    def test_factory_fallback_to_stub(self):
        from tiandao.engines.agents.reasoners import create_reasoner
        r = create_reasoner(backend="nonexistent_backend")
        # [Phase 6.5 P3 P4 T6] fallback 链由 configs/model/reasoner.yaml 定义
        # （["ollama","local","stub"]），未知后端应优雅降级到链中任一可用后端，
        # 验证不崩溃且返回合法后端即可，不绑定具体后端。
        assert r.backend in ("ollama", "local", "stub")

    def test_explicit_stub(self):
        from tiandao.engines.agents.reasoners import create_reasoner
        assert create_reasoner(backend="stub").backend == "stub"

    def test_reset_singleton(self):
        from tiandao.engines.agents.reasoners import get_reasoner, reset_reasoner
        a = get_reasoner()
        reset_reasoner()
        b = get_reasoner()
        assert a is not b


class TestReasonerConfig:
    def test_reasoner_yaml_exists(self):
        p = os.path.join(os.path.dirname(__file__), '..', 'configs', 'reasoner.yaml')
        assert os.path.exists(p)

    def test_reasoner_yaml_valid(self):
        import yaml
        p = os.path.join(os.path.dirname(__file__), '..', 'configs', 'reasoner.yaml')
        with open(p, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        assert "reasoner" in cfg
        assert "backend" in cfg["reasoner"]
