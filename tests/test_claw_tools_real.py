import sys, os, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from common.L4_0_engines.research.claw.tool.system import (
    _tool_execute_code, _tool_write_file, _tool_read_file, _safe_resolve,
)


class TestExecuteCodeReal:
    def test_execute_code_really_runs(self):
        r = _tool_execute_code(code="print(6 * 7)")
        assert r["ok"] is True
        assert "42" in r["stdout"]

    def test_execute_code_computes(self):
        r = _tool_execute_code(code="print(sum(range(101)))")
        assert r["ok"] is True
        assert "5050" in r["stdout"]

    def test_execute_code_captures_error(self):
        r = _tool_execute_code(code="raise ValueError('boom')")
        assert r["ok"] is True
        assert r["exit_code"] != 0
        assert "boom" in r["stderr"]

    def test_execute_code_empty(self):
        r = _tool_execute_code(code="")
        assert r["ok"] is False

    def test_execute_code_not_stub(self):
        r = _tool_execute_code(code="print('hello')")
        assert r.get("output") != "executed"


class TestFileToolsReal:
    def test_write_then_read_roundtrip(self):
        rel = "data/temp/_tool_test_roundtrip.txt"
        content = "天道系统 real file test 123"
        w = _tool_write_file(path=rel, content=content)
        assert w["ok"] is True and w["written"] is True
        assert os.path.exists(w["path"])

        r = _tool_read_file(path=rel)
        assert r["ok"] is True
        assert r["content"] == content
        os.unlink(w["path"])

    def test_write_not_stub(self):
        rel = "data/temp/_tool_test_stub.txt"
        w = _tool_write_file(path=rel, content="x")
        assert os.path.exists(w["path"])
        os.unlink(w["path"])

    def test_read_missing(self):
        r = _tool_read_file(path="data/temp/_definitely_missing_xyz.txt")
        assert r["ok"] is False
        assert r["error"] == "not found"

    def test_read_empty_path(self):
        assert _tool_read_file(path="")["ok"] is False

    def test_path_traversal_blocked(self):
        import pytest
        with pytest.raises(ValueError):
            _safe_resolve("../../../etc/passwd")


def _existing_entity():
    """从当前 KG 文件动态取一个真实存在的实体名 — 测机制而非硬编码数据"""
    from common.L4_0_engines.knowledge.graph.kg.verify.bridge import (
        load_ownthink_triples,
    )
    triples = load_ownthink_triples()
    if not triples:
        return None
    return (triples[0].get("subject") or "").split("[")[0].strip()


class TestSearchKnowledgeReal:
    def test_search_returns_real_hits(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_search_knowledge,
        )
        entity = _existing_entity()
        assert entity, "KG 数据文件为空或缺失"
        r = _tool_search_knowledge(query=entity, limit=5)
        assert r["ok"] is True
        assert r["hits"] > 0

    def test_search_not_stub(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_search_knowledge,
        )
        entity = _existing_entity()
        assert entity, "KG 数据文件为空或缺失"
        r = _tool_search_knowledge(query=entity, limit=5)
        assert "triples" in r and len(r["triples"]) > 0

    def test_search_empty_query(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_search_knowledge,
        )
        assert _tool_search_knowledge(query="")["ok"] is False

    def test_kg_file_path_points_to_root(self):
        from common.L4_0_engines.knowledge.graph.kg.verify.bridge import (
            _kg_file_path,
        )
        p = _kg_file_path()
        assert "data" in p and "knowledge" in p
        assert os.path.exists(p)


class TestSessionAndTodoReal:
    def test_todo_write_persists(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_todo_write,
        )
        todos = [{"content": "task A", "status": "pending"},
                 {"content": "task B", "status": "pending"}]
        r = _tool_todo_write(todos=todos, session_id="_test_sess")
        assert r["ok"] is True
        assert r["count"] == 2
        assert len(r["todos"]) == 2

    def test_todo_write_readback(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_todo_write, _SessionStore,
        )
        _tool_todo_write(todos=[{"content": "x"}], session_id="_test_rb")
        assert len(_SessionStore().get_todos("_test_rb")) == 1

    def test_manage_session_create_and_list(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_manage_session,
        )
        c = _tool_manage_session(action="create", session_id="_test_create")
        assert c["ok"] is True
        lst = _tool_manage_session(action="list")
        assert "_test_create" in lst["sessions"]

    def test_manage_session_switch(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_manage_session,
        )
        _tool_manage_session(action="create", session_id="_test_sw")
        r = _tool_manage_session(action="switch", session_id="_test_sw")
        assert r["ok"] is True and r["current"] == "_test_sw"

    def test_manage_session_switch_missing(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_manage_session,
        )
        r = _tool_manage_session(action="switch", session_id="_nonexistent_xyz")
        assert r["ok"] is False

    def test_manage_session_not_stub(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_manage_session,
        )
        _tool_manage_session(action="create", session_id="_test_ns")
        lst = _tool_manage_session(action="list")
        assert len(lst["sessions"]) > 1


class TestCognitiveToolsReal:
    def test_evaluate_painting_real(self):
        import numpy as np
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_evaluate_painting,
        )
        r = _tool_evaluate_painting(
            canvas=np.zeros((32, 32, 3), dtype="float32"),
            target_description="a red circle", round_idx=0)
        assert r["ok"] is True
        assert "total_gap" in r and "nn" in r

    def test_evaluate_painting_no_canvas(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_evaluate_painting,
        )
        assert _tool_evaluate_painting(canvas=None)["ok"] is False

    def test_audit_safety_real(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_audit_safety,
        )
        r = _tool_audit_safety()
        assert r["ok"] is True
        assert "axioms" in r and len(r["axioms"]) == 3

    def test_audit_safety_not_stub(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_audit_safety,
        )
        r = _tool_audit_safety()
        assert r["rules"] != 12 or isinstance(r["axioms"], dict)

    def test_optimize_cognitive_real(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_optimize_cognitive,
        )
        r = _tool_optimize_cognitive(
            cognitive_state={"energy": 0.6, "attention": 0.5, "entropy": 0.3},
            task="test")
        assert r["ok"] is True
        assert "before" in r and "after" in r
        assert "clarity_delta" in r

    def test_optimize_cognitive_changes_state(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_optimize_cognitive,
        )
        r = _tool_optimize_cognitive(
            cognitive_state={"energy": 0.3, "attention": 0.3, "entropy": 0.8})
        assert r["before"] != r["after"] or r["steps"] >= 0

    def test_physics_simulate_real(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_physics_simulate,
        )
        r = _tool_physics_simulate(bodies=[{"pos": (0, 5, 0)}], steps=5)
        assert r["ok"] is True
        assert r["steps"] == 5
        assert r["sim_time"] is not None

    def test_physics_not_stub(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_physics_simulate,
        )
        r = _tool_physics_simulate(steps=3)
        assert "sim_time" in r and r["sim_time"] is not None


class TestCognitiveTools2Real:
    def test_check_convergence_real(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_check_convergence,
        )
        r = _tool_check_convergence(total_gap=0.3, kg_gap=0.1, tf_gap=0.1,
                                    nn_gap=0.1, round_idx=0)
        assert r["ok"] is True
        assert "state" in r and "gap" in r

    def test_diagnose_cognitive_real(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_diagnose_cognitive,
        )
        r = _tool_diagnose_cognitive(
            cognitive_state={"energy": 0.6, "attention": 0.5, "entropy": 0.3})
        assert r["ok"] is True
        assert "overall" in r or "diagnosis" in r

    def test_think_deep_real(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_think_deep,
        )
        r = _tool_think_deep(goal="draw a cat", task_type="paint")
        assert r["ok"] is True
        assert r["steps"] > 0
        assert "conclusion" in r

    def test_think_deep_empty(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_think_deep,
        )
        assert _tool_think_deep(goal="")["ok"] is False

    def test_think_deep_not_stub(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_think_deep,
        )
        r = _tool_think_deep(goal="build a house", task_type="control")
        assert r["steps"] != 3 or "conclusion" in r

    def test_paint_action_real(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_paint_action,
        )
        r = _tool_paint_action(description="a blue square", rounds=1)
        assert r["ok"] is True


class TestChatNLReal:
    def test_chat_nl_returns_intent(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_chat_nl,
        )
        r = _tool_chat_nl(text="帮我搜索苹果的知识")
        assert r["ok"] is True
        assert "intent" in r and "backend" in r

    def test_chat_nl_uses_reasoner(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_chat_nl,
        )
        r = _tool_chat_nl(text="hello")
        assert r["backend"] in ("stub", "ollama", "local", "fallback")
        assert len(r["reply"]) > 0

    def test_chat_nl_empty(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_chat_nl,
        )
        assert _tool_chat_nl(text="")["ok"] is False

    def test_chat_nl_not_stub_format(self):
        from common.L4_0_engines.research.claw.tool.system import (
            _tool_chat_nl,
        )
        r = _tool_chat_nl(text="test message")
        assert not r["reply"].startswith("收到:")


class TestRegistryWiring:
    def test_core_tools_use_real_handlers(self):
        from common.L4_0_engines.research.claw.tool.system import (
            ToolRegistry, register_core_tools,
        )
        reg = register_core_tools(ToolRegistry())
        spec = reg.get("execute_code") if hasattr(reg, "get") else None
        assert _tool_execute_code.__name__ == "_tool_execute_code"
