# -*- coding: utf-8 -*-
"""循环导入扫描器单元测试（装配深处结构风险专项⑨）"""
import importlib.util
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPT = os.path.join(ROOT, "scripts", "verify_circular_imports.py")


def _load_scanner():
    """以模块方式加载扫描器脚本（复用不重造：直接运行其内部函数）"""
    spec = importlib.util.spec_from_file_location("vci_mod", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vci_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def vci():
    return _load_scanner()


# ---- V1: 依赖图构建 ----
def test_graph_has_known_modules(vci):
    """AST 解析应覆盖核心模块（src/common 全扫）"""
    graph, dead = vci.build_import_graph(["common"])
    assert "common.L4_0_engines.cognitive.consciousness.variants.emergence" in graph
    assert "common.L1_0_definitions.types.cognitive.loop_components" in graph
    assert isinstance(dead, list)


def test_lazy_import_not_top_level(vci):
    """函数内懒加载 import 不计为装配期依赖（打破环的标准模式）"""
    graph, _ = vci.build_import_graph(["common"])
    # _demo 顶层依赖 extended（保留）；extended 已不再顶层依赖 _demo
    # （函数内懒加载不被统计 → _demo↔extended 环不复存在）
    cycles = vci.find_cycles(graph)
    for c in cycles:
        chain = [m.split(".")[-1] for m in c]
        assert not ("_demo" in chain and "extended" in chain), \
            f"_demo↔extended 环仍存在: {c}"


# ---- V2: 环检测 ----
def test_cycle_detection_injected(vci):
    """注入已知环 → 检出环链"""
    graph = {
        "a": {"b"},
        "b": {"c"},
        "c": {"a"},
        "d": {"e"},
    }
    cycles = vci.find_cycles(graph)
    assert len(cycles) == 1
    chain = [m.split(".")[-1] for m in cycles[0]]
    assert set(chain) == {"a", "b", "c"}


def test_no_cycle_detection(vci):
    """无环图 → 空"""
    graph = {"a": {"b"}, "b": {"c"}, "c": set()}
    assert vci.find_cycles(graph) == []


# ---- V3: 豁免表 ----
def test_exempt_matching(vci):
    """豁免表命中：已知豁免环不计入失败"""
    for pair, reason in vci.CIRCULAR_EXEMPT.items():
        assert len(reason) > 10, f"豁免理由过短: {pair} -> {reason}"
    # emergence 环任一豁免对命中
    assert any(
        "emergence" in m and "L5_2_services.emergence" in m
        for pair in vci.CIRCULAR_EXEMPT for m in pair
    )


def test_cycle_exempt_helper(vci):
    """_cycle_exempt：登记对 → 命中；未登记对 → 空"""
    pair = ("common.L1_0_definitions.types.cognitive.loop_components",
            "common.L1_0_definitions.types.multimodal.transformer_types")
    cycle = [pair[0], pair[1], pair[0]]
    assert vci._cycle_exempt(cycle)
    assert vci._cycle_exempt(["x.y", "z.w", "x.y"]) == ""


# ---- V4: 全库真实环为 0（门禁口径）----
def test_full_scan_no_real_cycles(vci):
    """全库（common）扫描：所有环均被豁免 → 真实环 0"""
    graph, _ = vci.build_import_graph(["common"])
    raw = vci.find_cycles(graph)
    norm, seen = [], set()
    for c in raw:
        nc = tuple(vci._normalize_cycle(c))
        if nc not in seen:
            seen.add(nc)
            norm.append(list(nc))
    real = [c for c in norm if not vci._cycle_exempt(c)]
    assert real == [], f"存在未豁免真实环: {real}"


# ---- 死文件检测 ----
def test_dead_file_detection(vci):
    """base/model.py 被同名包 model/ 遮蔽 → 判定死文件跳过（不产生假自环）"""
    graph, dead = vci.build_import_graph(["common"])
    dead_rel = [d.replace(os.sep, "/") for d in dead]
    assert any("L4_1_models/base/model.py" in d for d in dead_rel), \
        "死文件 base/model.py 未被识别"
    assert "common.L4_1_models.base.model" not in graph, \
        "死文件不应进入依赖图（Python 加载的是 model/ 包）"
