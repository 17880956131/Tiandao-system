# -*- coding: utf-8 -*-
"""CodeGraph SCIP+tree-sitter 模式集成 — A类接线型（保留：部分降解保留，含复杂handler）

接线模式: 注册调度
保留原因: 含复杂handler（工具注册、Flask端点创建），非纯接线可配置化

接线元数据 → configs/model/wiring/wiring_groups.yaml 的 tool_integrations.introspect
执行逻辑   → common.L2_0_tools.connectors.ToolIntegrationLoader

A类降解记录：
  - 2026-07-15: 标记为接线型保留
"""
from __future__ import annotations

import sys, os, time, json
from typing import Any, Dict, List, Optional, Tuple

from common.L1_0_definitions.types.code.introspector.types import (
    NodeKind, EdgeKind, Provenance, PythonExtractor,
)
from common.L2_0_tools.engines_toolkit.introspector.ast import CodeIntrospector
from common.L2_0_tools.engines_toolkit.introspector.resolver import SymbolResolver
from common.L4_0_engines.pipelines.meta.introspector import (
    IncrementalIndexer,
    TiandaoSelfIndexer, SelfOptimizationAdvisor, get_self_indexer,
)
from common.L4_1_models.cognitive.codegraph.context import IntentRouterContext
from common.L4_0_engines.research.claw.tool.system import (
    ToolSpec,
    PermissionLevel,
    get_default_registry
)
from common.L4_1_models.cognitive.engine.graph import GraphEngine


# ═══════════════════════════════════════════════════════
# 1. 注册代码自省工具到 ToolRegistry（复杂 handler 保留 Python 实现）
# ═══════════════════════════════════════════════════════
def register_introspect_tools():
    """将代码自省工具注册到 ToolRegistry"""

    reg = get_default_registry()
    indexer = get_self_indexer()

    reg.register(ToolSpec(
        name="index_code",
        description="索引项目源码构建符号图 (全量/增量)",
        permission=PermissionLevel.FULL_ACCESS,
        category="introspect",
        parameters={
            "incremental": {"type": "bool", "default": True},
            "root_dir": {"type": "string", "description": "索引根目录"},
        },
        handler=lambda incremental=True, root_dir=None, **kw: {
            "stats": indexer.index(incremental=bool(incremental)),
            "graph": str(indexer.graph),
        }
    ))

    reg.register(ToolSpec(
        name="optimize_code",
        description="分析代码符号图生成优化建议",
        permission=PermissionLevel.FULL_ACCESS,
        category="introspect",
        handler=lambda **kw: {
            "suggestions": indexer.analyze(),
            "report": indexer.report,
        }
    ))

    reg.register(ToolSpec(
        name="resolve_symbols",
        description="解析未解析的代码引用",
        permission=PermissionLevel.WORKSPACE,
        category="introspect",
        handler=lambda **kw: {
            "resolved": indexer.resolve(),
            "total_refs": len(indexer.introspector.unresolved_refs),
        }
    ))

    reg.register(ToolSpec(
        name="graph_metrics",
        description="获取代码符号图度量",
        permission=PermissionLevel.READ_ONLY,
        category="introspect",
        handler=lambda **kw: {
            "metrics": indexer.graph.get_metrics(),
            "cycles": len(indexer.graph.detect_cycles()),
            "dead_code": len(indexer.graph.detect_dead_nodes()),
            "pagerank_top5": sorted(
                indexer.graph.pagerank(iterations=15).items(),
                key=lambda x: x[1], reverse=True
            )[:5],
        }
    ))

    return reg


# ═══════════════════════════════════════════════════════
# 2. 升级 IntentRouter: 增加自省/优化意图（主意图委托配置，次意图本地注册）
# ═══════════════════════════════════════════════════════
def upgrade_intent_router_for_introspect():
    """给 IntentRouter 添加代码自省相关的意图模式 — 委托 ToolIntegrationLoader"""

    from common.L2_0_tools.connectors import get_tool_integration_loader
    loader = get_tool_integration_loader()

    # 主意图 introspect 由配置驱动 (loader.activate 注册主意图 + 路由)
    loader.activate("introspect")

    # 次意图：本地注册（配置层只支持单 intent）
    loader.register_intent(
        name="self_optimize",
        keywords=["优化代码", "自优化", "找出问题", "代码建议",
                   "分析优化", "重构建议"],
        routes={"self_optimize": "optimize_code"},
    )
    loader.register_intent(
        name="graph_query",
        keywords=["代码关系", "调用链", "依赖图", "谁调用",
                   "BFS", "最短路径", "影响分析"],
        routes={"graph_query": "graph_metrics"},
    )
    return IntentRouterContext


# ═══════════════════════════════════════════════════════
# 3. Flask API 端点 (代码自省/自优化)
# ═══════════════════════════════════════════════════════
def create_introspect_api_routes(app):
    """给 Flask app 添加 /api/introspect/* 端点"""
    from flask import jsonify, request, g

    indexer = get_self_indexer()

    @app.route("/api/introspect/index", methods=["POST"])
    def introspect_index():
        data = request.get_json() or {}
        incremental = data.get("incremental", True)
        root_dir = data.get("root_dir")
        if root_dir:
            indexer.root_dir = root_dir
        stats = indexer.index(incremental=incremental)
        return jsonify({"ok": True, "stats": stats})

    @app.route("/api/introspect/analyze", methods=["GET"])
    def introspect_analyze():
        suggestions = indexer.analyze()
        return jsonify({
            "ok": True,
            "suggestions": suggestions,
            "count": len(suggestions),
            "report": indexer.advisor.report,
        })

    @app.route("/api/introspect/metrics", methods=["GET"])
    def introspect_metrics():
        return jsonify({
            "ok": True,
            "metrics": indexer.graph.get_metrics(),
            "cycles": [
                " → ".join(indexer.graph.nodes.get(n, GraphNode(id=n, kind="", name=n)).name
                           for n in c) for c in indexer.graph.detect_cycles()
            ],
            "dead_nodes": len(indexer.graph.detect_dead_nodes()),
            "pagerank_top5": [
                {"node": indexer.graph.nodes[n].name, "score": round(s, 4)}
                for n, s in sorted(indexer.graph.pagerank(iterations=15).items(),
                                   key=lambda x: x[1], reverse=True)[:5]
            ],
        })

    @app.route("/api/introspect/resolve", methods=["POST"])
    def introspect_resolve():
        resolved = indexer.resolve()
        return jsonify({
            "ok": True,
            "resolved": resolved,
            "total": len(indexer.introspector.unresolved_refs),
        })

    @app.route("/api/introspect/search", methods=["POST"])
    def introspect_search():
        data = request.get_json() or {}
        query = data.get("query", "")
        if not query:
            return jsonify({"ok": False, "error": "query required"}), 400

        # 搜索符号图
        hits = []
        for nid, node in indexer.graph.nodes.items():
            if query.lower() in node.name.lower():
                hits.append({
                    "id": nid,
                    "name": node.name,
                    "kind": node.kind,
                    "file": node.attributes.get("file", ""),
                    "qualified_name": node.attributes.get("qualified_name", ""),
                    "indegree": node.indegree,
                    "outdegree": node.outdegree,
                })

        return jsonify({"ok": True, "query": query, "hits": hits[:30]})

    return app


# ═══════════════════════════════════════════════════════
# 4. 一键集成
# ═══════════════════════════════════════════════════════
def apply_all_introspect_integrations(app=None):
    """一次性注入所有代码自省模式"""
    results = {}

    try:
        register_introspect_tools()
        results["tool_registry"] = True
    except Exception as e:
        results["tool_registry"] = str(e)[:60]

    try:
        upgrade_intent_router_for_introspect()
        results["intent_router"] = True
    except Exception as e:
        results["intent_router"] = str(e)[:60]

    return results


if __name__ == "__main__":
    print("CodeGraph 代码自省集成测试")
    print("=" * 60)
    res = apply_all_introspect_integrations()
    for k, v in res.items():
        print(f"  {k:<20s} {'OK' if v is True else 'FAIL: ' + str(v)[:40]}")

    # 运行自索引
    indexer = get_self_indexer()
    stats = indexer.index(incremental=False)
    print(f"\n  索引完成: {stats['files']} 文件")
    print(f"  解析完成: {indexer.resolve()} 引用已解析")

    suggestions = indexer.analyze()
    print(f"  建议: {len(suggestions)} 条")
