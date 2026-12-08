# -*- coding: utf-8 -*-
from __future__ import annotations
import sys

r"""stream_server_routes_misc — KG、Ollama、验证、大脑、训练、蒸馏、触觉路由

从 stream_server.py 拆分（源 3053 行 → 本文件 ~480 行）
"""

import os
import time
import json
import random
import logging
import numpy as np

from flask import Response, request, jsonify
from common.L4_0_engines.cognitive.streaming.stream.server.core import (
    app, STATE, sse, _get_system_singleton, _get_orchestrator, _server_logger,
)
from common.L4_0_engines.cognitive.streaming.stream.server.handlers import _ensure_virtual_screen
_logger = logging.getLogger(__name__)

def _safe_route(rule, **options):
    def decorator(f):
        endpoint = options.get('endpoint', f.__name__)
        if endpoint in app.view_functions:
            return app.view_functions[endpoint]
        return app.route(rule, **options)(f)
    return decorator

@_safe_route('/api/kg/load', methods=['POST'])
def kg_load():
    try:
        from common.L4_0_engines.knowledge.graph.kg.loader import load_all
        orch = _get_orchestrator()
        if orch and hasattr(orch, '_kg') and orch._kg:
            result = load_all(orch._kg)
            return jsonify({"status": "ok", "data": result})
        from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
        kg = KnowledgeGraph("api_kg")
        kg.initialize()
        result = load_all(kg)
        if orch:
            orch._kg = kg
        return jsonify({"status": "ok", "data": result, "note": "临时KG实例, 已挂载到编排器"})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

@_safe_route('/api/kg/query')
def kg_query():
    q = request.args.get("q", "")
    limit = int(request.args.get("limit", 20))
    try:
        from common.L4_0_engines.knowledge.graph.kg.on.demand import query_entity as ondemand_query
        orch = _get_orchestrator()
        kg = orch._kg if (orch and hasattr(orch, '_kg') and orch._kg) else None
        if not kg:
            from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
            from common.L4_0_engines.knowledge.graph.kg.loader import load_all
            kg = KnowledgeGraph("query_kg")
            kg.initialize()
            load_all(kg)
            if orch:
                orch._kg = kg
        edges = kg.get_all_edges()
        results = []
        for src, tgt, rel, attrs in edges:
            if q.lower() in src.lower() or q.lower() in tgt.lower() or q.lower() in rel.lower():
                results.append({
                    "subject": src, "predicate": rel, "object": tgt,
                    "confidence": attrs.get("confidence", 0.8) if isinstance(attrs, dict) else 0.8
                })
            if len(results) >= limit:
                break
        from_demand = False
        if len(results) < 3:
            demand_triples = ondemand_query(q)
            if demand_triples:
                from_demand = True
                for t in demand_triples[:10]:
                    results.append({"subject": t["subject"], "predicate": t["predicate"],
                                   "object": t["object"], "confidence": t.get("confidence", 0.75)})
                    kg.add_entity(t["subject"], {})
                    kg.add_relation(t["subject"], t["predicate"], t["object"])
        return jsonify({"status": "ok", "query": q, "count": len(results),
                        "results": results, "from_demand": from_demand})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

@_safe_route('/api/knowledge/vector_search')
def knowledge_vector_search():
    """[P1026] 知识图谱语义向量库真实检索（LSA dense + BM25 + FTS5 三路融合）

    消费者入口：给 /api/system/ping 的 vs_ready 提供"真实可查"证据；
    诚实边界：LSA 为共现统计语义，图谱未收录词真实返回 0 命中（不伪造）。
    """
    q = (request.args.get("q") or "").strip()
    try:
        top_k = max(1, min(50, int(request.args.get("top_k", 5))))
    except (TypeError, ValueError) as e:
        _logger.warning("knowledge_vector_search 执行失败: %s", e)
        top_k = 5
    if not q:
        return jsonify({"status": "error", "error": "缺少 q 参数"}), 400
    t0 = time.time()
    try:
        from common.L4_0_engines.knowledge.vector_store import (
            get_knowledge_vector_store,
        )
        store = get_knowledge_vector_store()
        if not store.ready:
            return jsonify({"status": "error", "ready": False,
                            "reason": store.reason, "store": store.status()}), 503
        results = store.query(q, top_k=top_k)
        return jsonify({
            "status": "ok",
            "ready": True,
            "query": q,
            "hits": len(results),
            "results": results,
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
            "store": {k: store.status().get(k) for k in
                      ("method", "docs", "dim", "loaded_from_disk", "built_at")},
        })
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


@_safe_route('/api/knowledge/vector_status')
def knowledge_vector_status():
    """[P1026] 向量库状态（触发真实加载/构建，返回文档数/维度/自检探针）"""
    try:
        from common.L4_0_engines.knowledge.vector_store import (
            get_knowledge_vector_store,
        )
        store = get_knowledge_vector_store()
        return jsonify({"status": "ok", "data": store.status()})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


@_safe_route('/api/ollama/models')
def ollama_models():
    try:
        from common.L2_0_tools.training.teaching.ollama_verify import (
            check_ollama_alive,
            list_ollama_models
        )
        alive = check_ollama_alive()
        models = list_ollama_models() if alive else []
        return jsonify({"status": "ok", "alive": alive,
                        "models": models, "count": len(models)})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

@_safe_route('/api/verify/ollama', methods=['POST'])
def verify_ollama():
    try:
        data = request.get_json(silent=True) or {}
        query = data.get("query", "")
        model = data.get("model", "qwen2.5:7b-instruct")
        from common.L2_0_tools.training.teaching.ollama_verify import ollama_verify_three_lines
        result = ollama_verify_three_lines(query, model=model)
        return jsonify({"status": "ok", "data": result})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

@_safe_route('/api/kg/demand')
def kg_demand():
    entity = request.args.get("entity", "")
    try:
        from common.L4_0_engines.knowledge.graph.kg.on.demand import query_entity, get_cache_stats
        if entity:
            triples = query_entity(entity)
            return jsonify({"status": "ok", "entity": entity,
                           "triples": triples, "count": len(triples),
                           "cache_stats": get_cache_stats()})
        return jsonify({"status": "ok", "cache_stats": get_cache_stats()})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

@_safe_route('/api/verify/fact')
def verify_fact():
    entity = request.args.get("entity", "")
    claim = request.args.get("claim", "")
    try:
        from common.L4_0_engines.infra.validation.output_validator import FactConsistencyChecker
        checker = FactConsistencyChecker()
        ok, reason, conf = checker.check(claim, concept=entity)
        return jsonify({"status": "ok", "entity": entity, "claim": claim,
                        "passed": ok, "reason": reason, "confidence": round(conf, 4),
                        "stats": checker._stats})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

@_safe_route('/api/verify/three_lines')
def verify_three_lines():
    q = request.args.get("q", "")
    try:
        from common.L4_0_engines.knowledge.graph.kg.verify.bridge import (
            query_kg_facts,
            query_kg_triples,
            get_training_signals
        )
        from common.L4_0_engines.infra.validation.output_validator import FactConsistencyChecker
        checker = FactConsistencyChecker()
        ok1, reason1, conf1 = checker.check(q, concept=q)
        facts = query_kg_facts(q)
        triples = query_kg_triples(q, limit=10)
        signals = get_training_signals(30)
        signal_dims = len(signals[0]["signal"]) if signals else 0
        return jsonify({"status": "ok", "query": q,
                        "line1_fact_check": {"passed": ok1, "reason": reason1, "confidence": conf1},
                        "line2_kg_facts": {k: v[:3] for k, v in facts.items()},
                        "line2_kg_triples": len(triples),
                        "line3_training_signals": f"{len(signals)}条 x {signal_dims}维",
                        })
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

@_safe_route('/api/brain/status')
def brain_status():
    """[P1023-P3] 全脑状态聚合：orchestrator_ready = 统一调度器真在调度（非训练引擎可达）。

    P1023 重写本接口时的前提"set_orchestrator 全库从未被调用"**不成立**——调用点
    在 `scripts/start.py::_bootstrap_orchestrator`（L5_1_system + L3_0_base 双
    registry 各一次），P1023 当时的检索遗漏脚本目录；实测运行进程里 registry 非空
    （`/api/offload/status` 200 = 调度器内 OffloadScheduler 已被 run_forever 构造）。
    P1023-P3 修正语义：
      orchestrator_ready → system_registry.get_orchestrator_runtime_status() 的
                            running（循环标志 + tick 递增 + tick 龄三证）
      trainer_reachable  → 原训练引擎判定，降级为 L8 兜底指标（不冒充调度器）
    其他字段来源不变：认知态 chat_helpers.cognitive / KG 真实文件 / weight_registry。

    [P1038-R5] 两字段是**两条独立就绪轴**，不存在"必须同真/同假"的耦合契约：
      trainer_reachable  → 训练器单例对象是否已构造驻留（对象存在态；peek 只读探查，
                            未构造=False，不触发装配）。
      orchestrator_ready → 统一调度器循环是否真在调度（运行/有效态；三证：循环标志 +
                            tick 递增 + tick 龄/心跳新鲜且 pid 存活）。
      合法并存（orchestrator_ready=false 且 trainer_reachable=true）：训练器对象已构造，
      但调度循环未启动 / 卡死 / 心跳陈旧 / 分离部署——即「活着 ≠ 有效」，属合法状态组合，
      不是字段矛盾；禁止由 trainer_reachable=true 反推调度在跑，反之亦然。
      反向组合（orchestrator_ready=true 且 trainer_reachable=false）同样允许：调度循环
      在跑（offload/认知循环等），训练引擎单例尚未装配。
      消费边界：本接口两字段仅作诊断口径；前端就绪判定走 /api/system/ping 的
      model_ready / brain_ready / loop_ready，不消费本接口这两个字段。
    """
    try:
        result = {
            "status": "ok",
            "brain_ready": False,
            "branches": [],
            "model_params": 0,
            "loss": None,
            "generation": 0,
            "consciousness": {"energy": 0.0, "entropy": 0.0, "coherence": 0.5,
                              "demand": 0, "memory_nodes": 0},
            "knowledge_graph": {"ready": False, "triples": 0, "nodes": 0, "edges": 0},
            "trainer": {},
            "trainer_reachable": False,
            "orchestrator": {},
            "orchestrator_ready": False,
            "source": "real_aggregate",
        }

        # 1) 训练引擎（真实入口）——L8 兜底指标：只表示训练引擎可达，不再冒充调度器
        # [P1038-R4] 只读探查单例，禁止在状态探测路径越期触发 trainer 构造（P907 后置语义）。
        try:
            from whole_brain.training import peek_whole_brain_trainer
            eng = peek_whole_brain_trainer()
            if eng is not None:
                result["trainer_reachable"] = True
                result["trainer"] = {"type": type(eng).__name__, "loaded": True}
                try:
                    for m in (eng, getattr(eng, "model", None), getattr(eng, "trunk", None)):
                        if m is None or not hasattr(m, "parameters"):
                            continue
                        n = sum(p.numel() for p in m.parameters())
                        if n:
                            result["model_params"] = int(n)
                            break
                except Exception as e:  # noqa: BLE001 — L8
                    _logger.warning("brain_status 执行失败: %s", e)
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("brain_status 执行失败: %s", e)

        # 1b) 统一调度器真运行态（[P1023-P3] "注册了"≠"在调度"）
        try:
            from common.L3_0_base.base.module.system_registry import (
                get_orchestrator_runtime_status,
            )
            ort = get_orchestrator_runtime_status()
            result["orchestrator"] = ort
            result["orchestrator_ready"] = bool(ort.get("running", False))
        except Exception as e:  # noqa: BLE001 — L8：探测失败只降级 false，不 500
            result["orchestrator"] = {"running": False, "source": "probe_error",
                                      "evidence": "runtime_status probe failed",
                                      "error": str(e)[:200]}

        # 2) 认知态（真实运行态）
        try:
            from common.L5_2_services.api.servers.chat_helpers import cognitive
            energy = float(cognitive.get("energy", 0.0) or 0.0)
            attention = float(cognitive.get("attention", 0.0) or 0.0)
            entropy = float(cognitive.get("entropy", 0.0) or 0.0)
            result["consciousness"] = {
                "energy": round(energy, 3),
                "entropy": round(entropy, 3),
                "coherence": round((energy * attention) ** 0.5, 3),
                "demand": int(cognitive.get("demand", 0) or 0),
                "memory_nodes": int(cognitive.get("memory_nodes", 0) or 0),
            }
            if energy > 0.0 or attention > 0.0 or entropy > 0.0:
                result["brain_ready"] = True
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("brain_status 执行失败: %s", e)

        # 3) 知识图谱（真实文件，与 kg_loader 加载源一致）
        try:
            from common.L5_0_core.path_canon import path_canon
            kpath = path_canon.canonicalize("data/knowledge/knowledge_graph.json")
            if os.path.exists(kpath):
                with open(kpath, encoding="utf-8") as f:
                    kd = json.load(f)
                nodes = len(kd.get("nodes") or [])
                edges = len(kd.get("edges") or [])
                triples = len(kd.get("triples") or []) or edges
                result["knowledge_graph"] = {"ready": True, "triples": triples,
                                             "nodes": nodes, "edges": edges}
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("brain_status 执行失败: %s", e)

        # 4) 权重世代（真实 registry）
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            wr = load_yaml_config("weight_registry", required=False) or {}
            gen, loss = 0, None
            for _n, mm in (wr.get("models") or {}).items():
                for g in (((mm or {}).get("generational_stack") or {}).get("generations") or []):
                    try:
                        gi = int(g.get("generation", 0) or 0)
                    except Exception as e:  # noqa: BLE001 — L8
                        _logger.warning("brain_status 执行失败: %s", e)
                        gi = 0
                    if gi > gen:
                        gen, loss = gi, g.get("loss")
            result["generation"] = gen
            result["loss"] = loss
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("brain_status 执行失败: %s", e)

        return jsonify(result)
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

@_safe_route('/api/train/distill', methods=['POST'])
def train_distill():
    try:
        from common.L2_0_tools.training.distill_trainer import get_distillation_trainer
        data = request.get_json(silent=True) or {}
        trainer = get_distillation_trainer()
        system = _get_system_singleton()
        orch = _get_orchestrator()
        existing = {}
        for attr in ("tiandao_core_model", "core_model", "unified_model", "model", "_model"):
            m = getattr(system, attr, None)
            if m and hasattr(m, 'forward') and not isinstance(m, bool):
                existing["model"] = m
                break
        if "model" not in existing and orch:
            for attr in ("core_model", "model", "_model", "tiandao_core_model"):
                m = getattr(orch, attr, None)
                if m and hasattr(m, 'forward') and not isinstance(m, bool):
                    existing["model"] = m
                    break
        if orch:
            uts = getattr(orch, "_unified_training", None)
            if uts and hasattr(uts, '_orch'):
                existing["unified_orch"] = uts._orch
        _server_logger.info("蒸馏: model=%s orch=%s",
                           bool(existing.get("model")),
                           bool(existing.get("unified_orch")))
        teacher_model = data.get("teacher_model", "granite4.1:8b")
        topics = data.get("topics", None)
        epochs = int(data.get("epochs", 3))
        result = trainer.boot(existing_modules=existing, teacher_model=teacher_model)
        if result == 0:
            return jsonify({"status": "error", "error": "教师模型不可用"}), 500
        from common.L4_0_engines.knowledge.graph.kg.verify.bridge import load_ownthink_triples
        triples = load_ownthink_triples()
        kg_concepts = list(set(t.get("subject", "").split("[")[0].strip()
                              for t in triples[:200] if t.get("subject")))
        training_result = trainer.run(topics=topics, epochs=epochs, kg_concepts=kg_concepts)
        return jsonify({"status": "ok", "data": training_result})
    except Exception as e:
        _server_logger.error("蒸馏异常: %s", e)
        return jsonify({"status": "error", "error": str(e)}), 500

@_safe_route('/api/train/distill/status')
def train_distill_status():
    try:
        from common.L2_0_tools.training.distill_trainer import get_distillation_trainer
        trainer = get_distillation_trainer()
        return jsonify({"status": "ok", "data": trainer.get_status()})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

@_safe_route('/api/teacher/models')
def teacher_models():
    try:
        from common.L2_0_tools.training.teaching.ollama.teacher.adapter import discover_working_models
        working = discover_working_models()
        return jsonify({"status": "ok", "working_teachers": working, "count": len(working)})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

@_safe_route('/api/touch/perception')
def touch_perception():
    t = time.time()
    with STATE["touch_lock"]:
        ts = STATE["touch_state"]
        cycles = ts["cycles"] + 1
        ts["cycles"] = cycles
        points = list(ts["points"])
        trail = list(ts["trail"])
        source = ts["source"]
    if not points or source == "simulated":
        points, trail = _generate_simulated_touch(t, cycles)
    with STATE["touch_lock"]:
        ts["points"] = points
        ts["trail"] = trail
        ts["active_touches"] = len([p for p in points if p.get("type") != "end"])
        if len(points) == 0:
            ts["active_touches"] = max(0, ts["active_touches"] - 1)
    gesture = _detect_gesture(trail)
    pressure_grid = _build_pressure_grid(points, trail, 24, 16)
    with STATE["touch_lock"]:
        ts["gesture"] = gesture
        ts["pressure_grid"] = pressure_grid
        if source == "simulated":
            ts["points"] = points
            ts["trail"] = trail
    cognitive = _run_touch_cognitive_bridge(points, trail, gesture, pressure_grid)
    return jsonify({
        "status": "ok",
        "data": {
            "active_touches": len([p for p in points if p.get("type") != "end"]),
            "points": points, "gesture": gesture, "trail": trail,
            "pressure_grid": pressure_grid, "cycles": cycles, "source": source,
            "sensation": cognitive.get("sensation", ""),
            "sensation_label": cognitive.get("sensation_label", ""),
            "sensation_feel": cognitive.get("sensation_feel", ""),
            "emotion": cognitive.get("emotion", "平静"),
            "emotion_conf": cognitive.get("emotion_conf", 0.5),
            "narrative": cognitive.get("narrative", ""),
        },
    })

def _run_touch_cognitive_bridge(points, trail, gesture, pressure_grid):
    try:
        from common.L4_0_engines.cognitive.integrations.variants.touch import TOUCH_BRIDGE
        return TOUCH_BRIDGE.process_touch(points, trail, gesture, pressure_grid)
    except Exception as e:
        _logger.warning("_run_touch_cognitive_bridge 执行失败: %s", e)
        return {}

def _generate_simulated_touch(t, cycles):
    random.seed(int(t * 10) + cycles)
    phase = (cycles % 120) / 120.0
    points = []
    trail = []
    if phase < 0.15:
        pass
    elif phase < 0.30:
        x = 0.15 + phase * 2.0
        y = 0.35 + random.random() * 0.06
        points.append({
            "type": "start", "x": round(x, 4), "y": round(y, 4),
            "force": round(0.6 + random.random() * 0.4, 2),
            "radius_x": round(8 + random.random() * 6, 1),
            "radius_y": round(8 + random.random() * 6, 1),
        })
        trail.extend(_make_trail(x, y, 0.0))
    elif phase < 0.60:
        x = 0.45 + (phase - 0.30) * 6.0
        y = 0.40 + (phase - 0.30) * 1.5 + random.random() * 0.04
        points.append({
            "type": "move", "x": round(min(x, 0.92), 4),
            "y": round(max(0.05, min(y, 0.88)), 4),
        })
        trail.extend(_make_trail(min(x, 0.92), max(0.05, min(y, 0.88)), 0.0))
    elif phase < 0.80:
        x = 0.75
        y = 0.55 + (phase - 0.60) * 0.5
        points.append({"type": "move", "x": round(x, 4), "y": round(y, 4)})
        trail.extend(_make_trail(x, y, 0.0))
    elif phase < 0.95:
        points.append({"type": "end", "x": 0.75, "y": 0.62})
    else:
        if len(trail) > 20:
            trail = trail[-20:]
    return points, trail[-40:] if trail else []

def _make_trail(x, y, _):
    pts = []
    for i in range(3):
        pts.append({
            "x": round(x + random.uniform(-0.008, 0.008), 4),
            "y": round(y + random.uniform(-0.006, 0.006), 4),
        })
    return pts

def _detect_gesture(trail):
    if len(trail) < 8:
        return "none"
    dx = trail[-1]["x"] - trail[0]["x"]
    dy = trail[-1]["y"] - trail[0]["y"]
    dist = (dx * dx + dy * dy) ** 0.5
    if dist < 0.02:
        return "tap"
    if abs(dx) > abs(dy):
        return "swipe_right" if dx > 0 else "swipe_left"
    return "swipe_down" if dy > 0 else "swipe_up"

def _build_pressure_grid(points, trail, gw, gh):
    grid = [[0.0] * gw for _ in range(gh)]
    all_pts = list(trail)
    for p in points:
        all_pts.append(p)
    for p in all_pts:
        col = int(p["x"] * gw)
        row = int(p["y"] * gh)
        force = p.get("force", 0.3)
        for dr in range(-1, 2):
            for dc in range(-1, 2):
                r, c = row + dr, col + dc
                if 0 <= r < gh and 0 <= c < gw:
                    w = 1.0 if dr == 0 and dc == 0 else 0.45
                    grid[r][c] = min(1.0, grid[r][c] + force * w * 0.6)
    return grid

@_safe_route('/api/desktop/execute', methods=['POST'])
def desktop_execute():
    data = request.get_json() or {}
    instruction = data.get("instruction", data.get("text", "")).strip()
    if not instruction:
        return jsonify({"status": "error", "error": "请提供 instruction"})
    try:
        from common.L4_0_engines.infra.desktop.loop import DESKTOP_LOOP
        _ensure_virtual_screen()
        loop = STATE.get("cognitive_loop")
        sys = _get_system_singleton()
        orch = sys.learn_orchestrator if sys else None
        result = DESKTOP_LOOP.run_cycle(instruction, loop, orch)
        return jsonify(result)
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)})

@_safe_route('/api/desktop/screenshot')
def desktop_screenshot():
    try:
        from common.L4_0_engines.infra.desktop.loop import DESKTOP_LOOP
        b64 = DESKTOP_LOOP.screenshot_to_base64(scale=0.5)
        return jsonify({"status": "ok", "base64": b64})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)})

@_safe_route('/api/desktop/stats')
def desktop_stats():
    try:
        from common.L4_0_engines.infra.desktop.loop import DESKTOP_LOOP
        return jsonify({"status": "ok", "data": DESKTOP_LOOP.get_stats()})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)})

@_safe_route('/api/agent/start', methods=['GET', 'POST'])
def agent_start():
    try:
        from common.L4_0_engines.agents.auto.agent import AUTO_AGENT
        from common.L4_0_engines.infra.desktop.loop import DESKTOP_LOOP
        sys = _get_system_singleton()
        orch = sys.learn_orchestrator if sys else None
        _ensure_virtual_screen()
        AUTO_AGENT.bind(DESKTOP_LOOP, orch, STATE.get("cognitive_loop"))
        AUTO_AGENT.start()
        return jsonify({"status": "ok", "message": "自主代理已启动", "stats": AUTO_AGENT.get_status()})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)})

@_safe_route('/api/agent/stop', methods=['GET', 'POST'])
def agent_stop():
    try:
        from common.L4_0_engines.agents.auto.agent import AUTO_AGENT
        AUTO_AGENT.stop()
        return jsonify({"status": "ok", "message": "自主代理已停止"})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)})

@_safe_route('/api/agent/status', methods=['GET', 'POST'])
def agent_status():
    try:
        from common.L4_0_engines.agents.auto.agent import AUTO_AGENT
        return jsonify({"status": "ok", "data": AUTO_AGENT.get_status()})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)})

@_safe_route('/api/task/start', methods=['GET', 'POST'])
def task_start():
    try:
        from common.L4_0_engines.pipelines.tasks.task_engine import TASK_ENGINE
        from common.L4_0_engines.agents.auto.agent import AUTO_AGENT
        from common.L4_0_engines.infra.desktop.loop import DESKTOP_LOOP
        sys = _get_system_singleton()
        TASK_ENGINE.bind(system=sys, desktop_loop=DESKTOP_LOOP,
                         auto_agent=AUTO_AGENT, state=STATE)
        TASK_ENGINE.start(interval_s=8.0)
        return jsonify({"status": "ok", "message": "任务管道已启动", "stats": TASK_ENGINE.get_stats()})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)})

@_safe_route('/api/task/stop', methods=['GET', 'POST'])
def task_stop():
    try:
        from common.L4_0_engines.pipelines.tasks.task_engine import TASK_ENGINE
        TASK_ENGINE.stop()
        return jsonify({"status": "ok", "message": "任务管道已停止"})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)})

@_safe_route('/api/task/stats', methods=['GET', 'POST'])
def task_stats():
    try:
        from common.L4_0_engines.pipelines.tasks.task_engine import TASK_ENGINE
        return jsonify({"status": "ok", "data": TASK_ENGINE.get_stats()})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)})

@_safe_route('/api/task/config')
def task_config():
    try:
        from common.L4_0_engines.pipelines.tasks.task_engine import CONFIG_PATH
        import yaml
        if not os.path.exists(CONFIG_PATH):
            return jsonify({"status": "error", "error": "配置文件不存在"})
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        return jsonify({"status": "ok", "data": config})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)})

@_safe_route('/api/control/status')
def control_status():
    try:
        from common.L4_0_engines.infra.control.arbiter import CONTROL_ARBITER
        return jsonify({"status": "ok", "data": CONTROL_ARBITER.get_status()})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)})

@_safe_route('/api/control/mode', methods=['POST'])
def control_mode():
    data = request.get_json() or {}
    mode = data.get("mode", "user_priority")
    try:
        from common.L4_0_engines.infra.control.arbiter import CONTROL_ARBITER
        return jsonify(CONTROL_ARBITER.set_mode(mode))
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)})

@_safe_route('/api/control/resources')
def control_resources():
    try:
        from common.L4_0_engines.infra.resources.system.resource.scanner import RESOURCE_SCANNER
        return jsonify({"status": "ok", "data": RESOURCE_SCANNER.scan(force=True)})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)})
