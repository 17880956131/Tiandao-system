# -*- coding: utf-8 -*-
"""P593 装配活性快照 — 回归测试

覆盖 _snapshot_assembly_liveness 的分层判定逻辑：
- registered/assembled = registry.list_all() 全量（声明数）
- instantiated = ComponentInfo._instance 非空
- referenced = class 在 symbol_graph.db nodes 且被 edges 消费
- alive = instantiated and referenced
- 符号图缺失 → 降级（referenced=0, graph_loaded=False），不抛错
"""
import json
import sqlite3
import sys
import types
from pathlib import Path

import pytest

# 直接 import 被测模块（不依赖项目运行时装配）
from common.L5_2_services.orchestrators.system_orchestrator_phases import (
    _snapshot_assembly_liveness,
)


def _make_info(name, class_path, class_name, instance=None):
    return types.SimpleNamespace(
        name=name, class_path=class_path, class_name=class_name,
        _instance=instance)


def _make_registry(*infos):
    reg = types.SimpleNamespace()
    reg._all = {i.name: i for i in infos}
    reg.list_all = lambda: reg._all
    return reg


def _write_graph_db(db_path: Path):
    """构造最小符号图：nodes 2 个 + edges 1 条（b 被 a 调用）"""
    con = sqlite3.connect(str(db_path))
    con.executescript(
        "create table nodes(id integer primary key, qualified_name text,"
        " kind text, file text, line integer);"
        "create table edges(id integer primary key, caller_id integer,"
        " callee_id integer, call_site_file text, call_site_line integer,"
        " source text);"
        "insert into nodes values(1, 'mod.a::ClassA', 'class', 'src/mod/a.py', 1);"
        "insert into nodes values(2, 'mod.b::ClassB', 'class', 'src/mod/b.py', 1);"
        "insert into edges values(1, 1, 2, 'src/mod/a.py', 5, 'call');")
    con.commit()
    con.close()


@pytest.fixture()
def tmp_graph(tmp_path, monkeypatch):
    """构造临时项目根：data/audit/symbol_graph.db 指向临时 db"""
    _db = tmp_path / "data" / "audit" / "symbol_graph.db"
    _db.parent.mkdir(parents=True)
    _write_graph_db(_db)
    return tmp_path


def test_liveness_layers(tmp_graph):
    """四层判定（符号图可用）：声明 3 / 实例化 2 / 被引用 1 / 活着 1

    图内: ClassB 被 ClassA 调用（callee_id=2），ClassA 仅作调用方。
    - b: 实例化 + 被消费 → alive
    - a: 实例化 + 无入边 → referenced=0（作调用方不算被消费）
    - c: 仅声明
    """
    infos = [
        _make_info("a", "src/mod/a.py", "ClassA", instance=object()),
        _make_info("b", "src/mod/b.py", "ClassB", instance=object()),
        _make_info("c", "src/mod/c.py", "ClassC"),
    ]
    reg = _make_registry(*infos)
    summ = _snapshot_assembly_liveness(reg, project_root=tmp_graph)
    assert summ["registered"] == 3
    assert summ["instantiated"] == 2
    assert summ["referenced"] == 1  # 仅 ClassB 有入边
    assert summ["alive"] == 1       # b 实例化且被引用
    assert summ["graph_loaded"] is True
    out = Path(summ["path"])
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data["components"]) == 3
    # 回归：JSON 内 summary.path 必须在序列化前赋值（曾因赋值顺序丢字段）
    assert data["summary"]["path"] != ""
    comps = {c["id"]: c for c in data["components"]}
    assert comps["b"]["alive"] is True
    assert comps["a"]["alive"] is False
    assert comps["c"]["alive"] is False


def test_no_graph_degrades(tmp_path):
    """符号图缺失 → 降级不抛错：referenced=0, alive=0, graph_loaded=False"""
    infos = [
        _make_info("x", "src/mod/x.py", "ClassX", instance=object()),
    ]
    summ = _snapshot_assembly_liveness(_make_registry(*infos), project_root=tmp_path)
    assert summ["registered"] == 1
    assert summ["instantiated"] == 1
    assert summ["referenced"] == 0
    assert summ["alive"] == 0
    assert summ["graph_loaded"] is False


def test_bad_registry_no_crash(tmp_path):
    """registry.list_all 抛错/返回 None → 函数不抛错，返回空摘要"""
    bad = types.SimpleNamespace()
    bad.list_all = lambda: None
    summ = _snapshot_assembly_liveness(bad, project_root=tmp_path)
    assert summ["registered"] == 0
    # 空 registry 仍会落盘空快照（声明数=0，行为一致），path 应指向文件
    assert summ["path"] != ""
    assert Path(summ["path"]).exists()

    bad2 = types.SimpleNamespace()
    bad2.list_all = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    summ2 = _snapshot_assembly_liveness(bad2, project_root=tmp_path)
    assert summ2["registered"] == 0
