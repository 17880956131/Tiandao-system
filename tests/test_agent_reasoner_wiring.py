import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestReasonerToolSelection:
    def test_select_tools_via_reasoner_stub(self):
        from tiandao.engines.agents.agent_runtime_manager import AgentRuntime
        rt = AgentRuntime.__new__(AgentRuntime)
        tools = ["search_knowledge", "execute_code", "write_file"]
        selected = rt._select_tools_via_reasoner("查询知识", tools)
        assert isinstance(selected, list)
        for name in selected:
            assert name in tools

    def test_select_empty_text(self):
        from tiandao.engines.agents.agent_runtime_manager import AgentRuntime
        rt = AgentRuntime.__new__(AgentRuntime)
        assert rt._select_tools_via_reasoner("", ["a", "b"]) == []

    def test_stub_picks_first_tool(self):
        from tiandao.engines.agents.reasoners import create_reasoner
        from tiandao.foundation import ReasonRequest
        r = create_reasoner(backend="stub")
        resp = r.reason(ReasonRequest(
            prompt="do something",
            tools=[{"name": "search_knowledge"}, {"name": "execute_code"}]))
        assert resp.tool_calls[0]["name"] == "search_knowledge"
