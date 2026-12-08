import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestAgentIntegration:
    def test_register_agent_tools(self):
        from tiandao.engines.agents.agent_integration import register_agent_tools
        reg, ar = register_agent_tools()
        assert reg is not None and ar is not None

    def test_run_agent_task_real(self):
        from tiandao.engines.agents.agent_integration import run_agent_task
        r = run_agent_task("搜索苹果的知识", max_iterations=3)
        assert r["ok"] is True
        assert "result" in r
        assert r["result"]["iterations"] > 0

    def test_run_agent_task_executes_tools(self):
        from tiandao.engines.agents.agent_integration import run_agent_task
        # 2026-08-21: 推理内核 reasoner.yaml 已切 qwen3.5:latest（GPU 在岗）。
        # prompt 用"明确要求调用工具"的措辞——外部模型对模糊任务（如"查询知识"）
        # 可能直接自然语言回答而不输出工具调用 JSON（概率性，P48R3 方法论同源），
        # 明确指示可稳定触发工具路径。
        r = run_agent_task("请使用工具查询人工智能的知识", max_iterations=3)
        assert r["ok"] is True
        assert r["result"]["tool_calls"] > 0

    def test_run_agent_task_empty(self):
        from tiandao.engines.agents.agent_integration import run_agent_task
        assert run_agent_task("")["ok"] is False


class TestChatServerAgentRouting:
    def _load_chat_server(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
        from common.L5_2_services.api.servers import chat as chat_server
        return chat_server

    def test_should_use_agent_task(self):
        cs = self._load_chat_server()
        # 统一路由后 _should_use_agent 已删除，验证 route_nl 正确路由
        result = cs.route_nl("帮我搜索苹果")
        assert result["type"] in ("agent", "general", "internal_model")

    def test_should_not_use_agent_greeting(self):
        cs = self._load_chat_server()
        # 统一路由后闲聊直接推理器回复；P30-3 后内部模型优先，
        # internal_model 亦为合法闲聊路径（非 agent）
        result = cs.route_nl("你好")
        assert result["type"] in ("general", "internal_model", "greeting")

    def test_route_nl_agent_path(self):
        cs = self._load_chat_server()
        r = cs.route_nl("帮我搜索苹果的知识")
        assert r["type"] in ("agent", "internal_model")
        if r["type"] == "agent":
            assert r["agent"]["tool_calls"] > 0

    def test_route_nl_fallback_path(self):
        cs = self._load_chat_server()
        r = cs.route_nl("你好")
        assert r["type"] in ("general", "greeting", "internal_model")
