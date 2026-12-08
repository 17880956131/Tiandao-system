# -*- coding: utf-8 -*-
"""上线前清理闸门（GATE-*）— characterization 安全网。

覆盖：
  - 调试/测试后门命中 → GATE-DEBUG-BACKDOOR CRITICAL 阻断；
  - R 组降级桩（degraded/offline/stub/fallback/placeholder）与显式白名单不误杀；
  - 孤儿后端入口 → 三分类：url_map 在册剔除；在册但流量确认零命中→WARNING 冗余；
    url_map 无且静态无引用→CRITICAL 真孤儿；证据缺失→WARNING 静态待确认；
  - 未引用静态资源 → GATE-ORPHAN-STATIC WARNING；被引用资源不误报；
  - 字体：已引用未登记授权 → 待确认；未引用未登记 → 不进生产包；空目录不报错；
  - verdict：任一 CRITICAL → fail，否则 pass；阻断项 urgent emit + 每轮一条 summary；
  - 真实 AuxReportSink 注入捕获 monitor，断言 urgent 记录真实流出（非只写文件）。

测试内不使用绝对路径（规则 T）；临时资源走 pytest tmp_path。
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from architecture_audit import ArchitectureAuditor  # noqa: E402


# ──────────────────────────────────────────────────────────────────────────
# 测试替身与配置构造
# ──────────────────────────────────────────────────────────────────────────

class _CollectorSink:
    """捕获型 sink：记录每次 emit 调用，不写文件、不发网络。"""

    def __init__(self):
        self.records: list = []

    def emit(self, *, stage, module, method, step, value):
        self.records.append({
            "stage": stage, "module": module, "method": method,
            "step": step, "value": value,
        })
        return self.records[-1]


def _gate_cfg(**overrides):
    cfg = {
        "enabled": True,
        "exclude_dirs": ["tests", "backups", "services/third_party",
                         "node_modules", "dist", "build", ".dart_tool", "vendor"],
        "backend": {
            "route_whitelist": [],
            "handler_whitelist": [],
            "degraded_markers": ["degraded", "offline", "stub", "fallback", "placeholder"],
            "degraded_kind_prefixes": ["degraded_", "offline_"],
        },
        "static": {
            "roots": [],
            "exclude_dirs": [],
            "reference_extensions": [".html", ".js", ".css", ".dart", ".yaml", ".yml"],
            "static_extensions": [".png", ".jpg", ".glb", ".vrm", ".vrma"],
        },
        "fonts": {
            "roots": [],
            "extensions": [".ttf", ".otf", ".woff", ".woff2"],
            "registry": {},
        },
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key].update(value)
        else:
            cfg[key] = value
    return cfg


def _make_auditor(sink=None, cfg=None):
    return ArchitectureAuditor(sink=sink, gate_config=cfg or _gate_cfg())


def _gate_issues(auditor, rule_id=None):
    return [i for i in auditor.report.issues
            if rule_id is None or i.rule_id == rule_id]


def _orphan_route(tmp_path, path="/api/standalone/thing", handler="standalone_thing"):
    producer = tmp_path / "svc.py"
    producer.write_text("# producer", encoding="utf-8")
    return {"file": str(producer), "line": 3, "path": path,
            "handler": handler, "blueprint": "app"}


def _available_runtime(rules=(), endpoints=(), hits=None):
    from common.L2_0_tools.connectors.url_map_snapshot import normalize_rule
    return {
        "status": "available",
        "rules": {normalize_rule(p) for p in rules},
        "endpoints": set(endpoints),
        "hits": hits,
        "source": "test_snapshot",
        "rule_count": len(rules),
    }


def _own_app_producer(tmp_path, path="/api/own/thing", handler="own_thing"):
    """写一个文件内自建 Flask 的生产者源码（tmp_path，规则T 无绝对路径硬编码）。"""
    producer = tmp_path / "own_app.py"
    producer.write_text(
        "from flask import Flask\napp = Flask(__name__)\n"
        f"@app.route('{path}')\ndef {handler}():\n    return {{}}\n",
        encoding="utf-8")
    return producer


def _dump_real_flask(tmp_path, rules, hits=None, label="own_app"):
    """用真实 Flask 实例 dump 一份 url_map 快照到 tmp_path，返回快照路径。"""
    from flask import Flask
    from common.L2_0_tools.connectors.url_map_snapshot import dump_app_url_map
    app = Flask(__name__)
    for rule in rules:
        app.add_url_rule(rule, endpoint=rule, view_func=lambda: {}, methods=["GET"])
    snap = tmp_path / "own_map.json"
    dump_app_url_map(app, str(snap), hits=hits, app_label=label)
    return snap


def _configured_app_auditor(producer, snap):
    """按 app_snapshots 配置装载某生产者自身快照证据，返回 (auditor, routes, cfg)。"""
    cfg = _gate_cfg(backend={"runtime_evidence": {
        "enabled": True,
        "app_snapshots": [{"label": "own_app",
                           "producer": str(producer), "snapshot": str(snap)}],
    }})
    auditor = _make_auditor(cfg=cfg)
    auditor._gate_load_app_evidence(cfg)
    routes = auditor._gate_extract_routes([str(producer)])
    return auditor, routes, cfg


# ──────────────────────────────────────────────────────────────────────────
# 后端：调试/测试后门
# ──────────────────────────────────────────────────────────────────────────

def test_debug_backdoor_is_critical_blocking(tmp_path):
    producer = tmp_path / "svc.py"
    producer.write_text("# producer", encoding="utf-8")
    route = {"file": str(producer), "line": 3, "path": "/api/debug/backdoor",
             "handler": "debug_backdoor", "blueprint": "app"}
    sink = _CollectorSink()
    auditor = _make_auditor(sink=sink)
    auditor._check_gate_backend([route], [], auditor._gate_load_config())

    hits = _gate_issues(auditor, "GATE-DEBUG-BACKDOOR")
    assert len(hits) == 1
    assert hits[0].severity == "CRITICAL"
    assert "debug" in hits[0].message


def test_degraded_stub_and_whitelist_not_killed(tmp_path):
    producer = tmp_path / "svc.py"
    producer.write_text("# producer", encoding="utf-8")
    cfg = _gate_cfg(backend={
        "route_whitelist": [{"path": "/api/manager/test", "reason": "业务探活"}],
        "handler_whitelist": [],
        "degraded_markers": ["degraded", "offline", "stub", "fallback", "placeholder"],
    })
    routes = [
        {"file": str(producer), "line": 3, "path": "/api/degraded/offline_fallback",
         "handler": "offline_fallback_handler", "blueprint": "app"},
        {"file": str(producer), "line": 5, "path": "/api/manager/test",
         "handler": "api_manager_test", "blueprint": "app"},
        {"file": str(producer), "line": 7, "path": "/api/worker/stub_status",
         "handler": "status_stub", "blueprint": "app"},
    ]
    auditor = _make_auditor(cfg=cfg)
    auditor._check_gate_backend(routes, [], cfg)

    assert _gate_issues(auditor, "GATE-DEBUG-BACKDOOR") == []


def test_kind_prefix_degraded_handler_not_killed(tmp_path):
    producer = tmp_path / "svc.py"
    producer.write_text("# producer", encoding="utf-8")
    cfg = _gate_cfg(backend={"degraded_kind_prefixes": ["degraded_", "offline_"]})
    routes = [
        {"file": str(producer), "line": 3, "path": "/api/worker/state",
         "handler": "degraded_worker_state", "blueprint": "app"},
        {"file": str(producer), "line": 5, "path": "/api/worker/state2",
         "handler": "offline_worker_state", "blueprint": "app"},
    ]
    auditor = _make_auditor(cfg=cfg)
    auditor._check_gate_backend(routes, [], cfg)
    assert _gate_issues(auditor, "GATE-DEBUG-BACKDOOR") == []


def test_latest_substring_not_mistaken_as_test_token(tmp_path):
    # "latest" 含子串 test，按分段匹配不应命中后门规则
    producer = tmp_path / "svc.py"
    producer.write_text("# producer", encoding="utf-8")
    route = {"file": str(producer), "line": 3, "path": "/api/speech/latest",
             "handler": "speech_latest", "blueprint": "app"}
    auditor = _make_auditor()
    auditor._check_gate_backend([route], [], auditor._gate_load_config())
    assert _gate_issues(auditor, "GATE-DEBUG-BACKDOOR") == []


# ──────────────────────────────────────────────────────────────────────────
# 后端：孤儿入口（待确认隔离）
# ──────────────────────────────────────────────────────────────────────────

def test_orphan_entry_reported_as_pending_warning(tmp_path):
    producer = tmp_path / "svc.py"
    producer.write_text("# producer", encoding="utf-8")
    route = {"file": str(producer), "line": 3, "path": "/api/standalone/thing",
             "handler": "standalone_thing", "blueprint": "app"}
    auditor = _make_auditor()
    auditor._check_gate_backend([route], [], auditor._gate_load_config())

    hits = _gate_issues(auditor, "GATE-BACKEND-ORPHAN")
    assert len(hits) == 1
    # 静态分析无法确认零消费 → 待确认隔离，WARNING，不直接删
    assert hits[0].severity == "WARNING"


def test_referenced_entry_not_orphan(tmp_path):
    producer = tmp_path / "svc.py"
    producer.write_text("# producer", encoding="utf-8")
    consumer = tmp_path / "consumer.py"
    consumer.write_text("fetch('/api/standalone/thing')", encoding="utf-8")
    route = {"file": str(producer), "line": 3, "path": "/api/standalone/thing",
             "handler": "standalone_thing", "blueprint": "app"}
    corpus = [(os.path.abspath(str(consumer)), consumer.read_text(encoding="utf-8"))]
    auditor = _make_auditor()
    auditor._check_gate_backend([route], corpus, auditor._gate_load_config())
    assert _gate_issues(auditor, "GATE-BACKEND-ORPHAN") == []


def test_blueprint_registered_entry_not_orphan(tmp_path):
    producer = tmp_path / "bp_routes.py"
    producer.write_text("# blueprint routes", encoding="utf-8")
    register = tmp_path / "app_factory.py"
    register.write_text("app.register_blueprint(worker_bp)", encoding="utf-8")
    route = {"file": str(producer), "line": 3, "path": "/api/worker/status",
             "handler": "worker_status", "blueprint": "worker_bp"}
    corpus = [(os.path.abspath(str(register)), register.read_text(encoding="utf-8"))]
    auditor = _make_auditor()
    auditor._check_gate_backend([route], corpus, auditor._gate_load_config())
    assert _gate_issues(auditor, "GATE-BACKEND-ORPHAN") == []


# ──────────────────────────────────────────────────────────────────────────
# 后端：运行期证据三分类对账
# ──────────────────────────────────────────────────────────────────────────

def test_registered_in_url_map_not_reported(tmp_path):
    """类1：静态可疑但出现在 url_map → 真注册，剔除不报错。"""
    route = _orphan_route(tmp_path)
    auditor = _make_auditor()
    auditor._gate_runtime = _available_runtime(
        rules=[route["path"]], endpoints=[route["handler"]])
    auditor._check_gate_backend([route], [], auditor._gate_load_config())
    assert _gate_issues(auditor, "GATE-BACKEND-ORPHAN") == []


def test_double_evidence_true_orphan_is_critical(tmp_path):
    """类2：url_map 无登记 + 静态无引用 → 双证据闭合真孤儿，CRITICAL 阻断。"""
    route = _orphan_route(tmp_path)
    sink = _CollectorSink()
    auditor = _make_auditor(sink=sink)
    auditor._gate_runtime = _available_runtime(rules=[], endpoints=[], hits=None)
    auditor._check_gate_backend([route], [], auditor._gate_load_config())

    hits = _gate_issues(auditor, "GATE-BACKEND-ORPHAN")
    assert len(hits) == 1
    assert hits[0].severity == "CRITICAL"

    auditor._gate_verdict_and_emit()
    verdict = auditor.report.stats["gate_verdict"]
    assert verdict["verdict"] == "fail"
    urgent = [r for r in sink.records if r["value"]["urgency"] == "urgent"]
    assert len(urgent) == 1
    assert urgent[0]["module"] == "GATE-BACKEND-ORPHAN"
    assert urgent[0]["value"]["evidence_status"] == "available"


def test_self_contained_flask_app_route_not_configured_is_skipped(tmp_path):
    """未配置 app_snapshots：自建 app 路由维持现状安全跳过（向后兼容，不判孤儿）。"""
    producer = _own_app_producer(tmp_path)
    auditor = _make_auditor()
    routes = auditor._gate_extract_routes([str(producer)])
    auditor._gate_runtime = _available_runtime(rules=[], endpoints=[], hits=None)
    auditor._check_gate_backend(routes, [], auditor._gate_load_config())
    assert _gate_issues(auditor, "GATE-BACKEND-ORPHAN") == []


def test_configured_app_registered_route_not_reported(tmp_path):
    """配置了生产者且其快照 available、在册 → 真注册，剔除不报错。"""
    path = "/api/own/thing"
    producer = _own_app_producer(tmp_path, path=path)
    snap = _dump_real_flask(tmp_path, [path])
    auditor, routes, cfg = _configured_app_auditor(producer, snap)
    auditor._check_gate_backend(routes, [], cfg)
    assert _gate_issues(auditor, "GATE-BACKEND-ORPHAN") == []


def test_configured_app_registered_zero_traffic_is_warning(tmp_path):
    """在册且流量证据确认零命中 → 冗余 WARNING，不阻断。"""
    path = "/api/own/thing"
    producer = _own_app_producer(tmp_path, path=path)
    snap = _dump_real_flask(tmp_path, [path], hits={path: 0})
    auditor, routes, cfg = _configured_app_auditor(producer, snap)
    auditor._check_gate_backend(routes, [], cfg)
    hits = _gate_issues(auditor, "GATE-BACKEND-ORPHAN")
    assert len(hits) == 1
    assert hits[0].severity == "WARNING"
    assert "零命中" in hits[0].message


def test_configured_app_true_orphan_is_critical(tmp_path):
    """快照 available 但本路由不在册 + 静态无引用 → 双证据闭合真孤儿 CRITICAL。"""
    path = "/api/own/thing"
    producer = _own_app_producer(tmp_path, path=path)
    # 快照只登记另一条路由，本路由不在册
    snap = _dump_real_flask(tmp_path, ["/api/other/route"])
    auditor, routes, cfg = _configured_app_auditor(producer, snap)
    auditor._check_gate_backend(routes, [], cfg)
    hits = _gate_issues(auditor, "GATE-BACKEND-ORPHAN")
    assert len(hits) == 1
    assert hits[0].severity == "CRITICAL"


def test_configured_app_snapshot_missing_pending_warning(tmp_path):
    """快照文件缺失(load_snapshot=missing) → 仅 pending WARNING，不判 CRITICAL。"""
    path = "/api/own/thing"
    producer = _own_app_producer(tmp_path, path=path)
    missing_snap = tmp_path / "absent_map.json"
    auditor, routes, cfg = _configured_app_auditor(producer, missing_snap)
    auditor._check_gate_backend(routes, [], cfg)
    hits = _gate_issues(auditor, "GATE-BACKEND-ORPHAN")
    assert len(hits) == 1
    assert hits[0].severity == "WARNING"
    assert "证据缺失" in hits[0].message


def test_registered_zero_traffic_is_redundant_warning(tmp_path):
    """类3：url_map 在册且流量证据确认零命中 → 冗余 WARNING，不阻断。"""
    route = _orphan_route(tmp_path)
    auditor = _make_auditor()
    auditor._gate_runtime = _available_runtime(
        rules=[route["path"]], endpoints=[route["handler"]],
        hits={route["handler"]: 0})
    auditor._check_gate_backend([route], [], auditor._gate_load_config())

    hits = _gate_issues(auditor, "GATE-BACKEND-ORPHAN")
    assert len(hits) == 1
    assert hits[0].severity == "WARNING"
    assert "零命中" in hits[0].message

    auditor._gate_verdict_and_emit()
    assert auditor.report.stats["gate_verdict"]["verdict"] == "pass"


def test_registered_with_traffic_not_reported(tmp_path):
    """在册且有真实命中 → 不报冗余。"""
    route = _orphan_route(tmp_path)
    auditor = _make_auditor()
    auditor._gate_runtime = _available_runtime(
        rules=[route["path"]], endpoints=[route["handler"]],
        hits={route["handler"]: 5})
    auditor._check_gate_backend([route], [], auditor._gate_load_config())
    assert _gate_issues(auditor, "GATE-BACKEND-ORPHAN") == []


def test_registered_traffic_source_missing_not_treated_zero(tmp_path):
    """流量证据源缺失（hits=None）→ 在册即真注册，不得造零流量 WARNING。"""
    route = _orphan_route(tmp_path)
    auditor = _make_auditor()
    auditor._gate_runtime = _available_runtime(
        rules=[route["path"]], endpoints=[route["handler"]], hits=None)
    auditor._check_gate_backend([route], [], auditor._gate_load_config())
    assert _gate_issues(auditor, "GATE-BACKEND-ORPHAN") == []


def test_evidence_missing_downgrade_pending_no_critical(tmp_path):
    """证据缺失降级：仅静态待确认 WARNING，禁止误判 CRITICAL，降级标记可见。"""
    route = _orphan_route(tmp_path)
    auditor = _make_auditor()
    auditor._gate_runtime = auditor._gate_missing_evidence()
    auditor._check_gate_backend([route], [], auditor._gate_load_config())

    hits = _gate_issues(auditor, "GATE-BACKEND-ORPHAN")
    assert len(hits) == 1
    assert hits[0].severity == "WARNING"
    assert "证据缺失" in hits[0].message

    auditor._gate_verdict_and_emit()
    verdict = auditor.report.stats["gate_verdict"]
    assert verdict["verdict"] == "pass"
    assert verdict["runtime_evidence"]["status"] == "missing"


def test_snapshot_file_loaded_as_available(tmp_path):
    """配置指向的快照文件可被加载为 available 证据表（归一化路径匹配）。"""
    import json
    snap = tmp_path / "url_map_snapshot.json"
    snap.write_text(json.dumps({
        "evidence_status": "available",
        "rules": [{"rule": "/api/models/<int:id>/manifest", "endpoint": "manifest"}],
        "hits": None,
    }), encoding="utf-8")
    cfg = _gate_cfg(backend={"runtime_evidence": {
        "enabled": True, "url_map_snapshot": str(snap), "live_import": False,
        "apps": [], "traffic": {"source": "snapshot_hits"},
        "on_missing": "downgrade_pending"}})
    auditor = _make_auditor(cfg=cfg)
    rt = auditor._gate_load_runtime_evidence(cfg)
    assert rt["status"] == "available"
    assert "/api/models/<param>/manifest" in rt["rules"]


# ──────────────────────────────────────────────────────────────────────────
# 静态资源：未引用隔离
# ──────────────────────────────────────────────────────────────────────────

def test_unreferenced_static_flagged_referenced_ok(tmp_path):
    web = tmp_path / "web"
    assets = web / "assets"
    assets.mkdir(parents=True)
    (assets / "orphan.png").write_bytes(b"x")
    (assets / "used.png").write_bytes(b"y")
    (web / "index.html").write_text('<img src="assets/used.png">', encoding="utf-8")

    cfg = _gate_cfg(static={"roots": [str(web)], "corpus_bases": [str(web)]})
    auditor = _make_auditor(cfg=cfg)
    auditor._check_gate_static(cfg)

    hits = _gate_issues(auditor, "GATE-ORPHAN-STATIC")
    flagged = [os.path.basename(i.file) for i in hits]
    assert "orphan.png" in flagged
    assert "used.png" not in flagged


# ──────────────────────────────────────────────────────────────────────────
# 字体授权
# ──────────────────────────────────────────────────────────────────────────

def test_font_license_missing_reported_pending(tmp_path):
    fonts = tmp_path / "fonts"
    fonts.mkdir()
    (fonts / "Referenced.ttf").write_bytes(b"f")
    (fonts / "Orphan.ttf").write_bytes(b"o")
    pubspec = tmp_path / "pubspec.yaml"
    pubspec.write_text("flutter:\n  fonts:\n    - asset: fonts/Referenced.ttf\n",
                       encoding="utf-8")

    cfg = _gate_cfg(fonts={"roots": [str(fonts)], "corpus_bases": [str(tmp_path)]})
    auditor = _make_auditor(cfg=cfg)
    auditor._check_gate_fonts(cfg)

    hits = _gate_issues(auditor, "GATE-FONT-LICENSE")
    by_name = {os.path.basename(i.file): i.message for i in hits}
    assert "Referenced.ttf" in by_name
    assert "待确认" in by_name["Referenced.ttf"]
    assert "Orphan.ttf" in by_name
    assert "未被引用" in by_name["Orphan.ttf"]
    assert all(i.severity == "WARNING" for i in hits)


def test_registered_font_not_reported(tmp_path):
    fonts = tmp_path / "fonts"
    fonts.mkdir()
    (fonts / "Licensed.ttf").write_bytes(b"f")
    pubspec = tmp_path / "pubspec.yaml"
    pubspec.write_text("flutter:\n  fonts:\n    - asset: fonts/Licensed.ttf\n",
                       encoding="utf-8")
    rel = os.path.relpath(str(fonts / "Licensed.ttf"),
                          os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    cfg = _gate_cfg(fonts={
        "roots": [str(fonts)],
        "corpus_bases": [str(tmp_path)],
        "registry": {rel.replace(os.sep, "/"): {"license": "OFL", "source": "google"}},
    })
    auditor = _make_auditor(cfg=cfg)
    auditor._check_gate_fonts(cfg)
    assert _gate_issues(auditor, "GATE-FONT-LICENSE") == []


def test_empty_font_dir_no_issue(tmp_path):
    fonts = tmp_path / "fonts"
    fonts.mkdir()
    cfg = _gate_cfg(fonts={"roots": [str(fonts)], "corpus_bases": [str(tmp_path)]})
    auditor = _make_auditor(cfg=cfg)
    auditor._check_gate_fonts(cfg)
    assert _gate_issues(auditor, "GATE-FONT-LICENSE") == []


# ──────────────────────────────────────────────────────────────────────────
# verdict 与上报
# ──────────────────────────────────────────────────────────────────────────

def _add_critical(auditor, rule_id="GATE-DEBUG-BACKDOOR"):
    from architecture_audit import AuditIssue
    auditor.report.add(AuditIssue(
        rule_id=rule_id, severity="CRITICAL", category="上线闸门-后端入口",
        file="svc.py", line=1, message="blocked", suggestion="fix"))


def test_verdict_fail_on_critical_and_urgent_emit():
    sink = _CollectorSink()
    auditor = _make_auditor(sink=sink)
    _add_critical(auditor)
    auditor._gate_verdict_and_emit()

    verdict = auditor.report.stats["gate_verdict"]
    assert verdict["verdict"] == "fail"
    assert verdict["critical"] == 1
    urgent = [r for r in sink.records if r["value"]["urgency"] == "urgent"]
    summary = [r for r in sink.records if r["value"]["urgency"] == "summary"]
    assert len(urgent) == 1
    assert urgent[0]["module"] == "GATE-DEBUG-BACKDOOR"
    assert urgent[0]["method"] == "blocked"
    assert len(summary) == 1
    assert summary[0]["value"]["verdict"] == "fail"


def test_verdict_pass_without_critical():
    sink = _CollectorSink()
    auditor = _make_auditor(sink=sink)
    auditor._gate_verdict_and_emit()
    verdict = auditor.report.stats["gate_verdict"]
    assert verdict["verdict"] == "pass"
    assert verdict["critical"] == 0
    urgent = [r for r in sink.records if r["value"]["urgency"] == "urgent"]
    assert urgent == []
    summary = [r for r in sink.records if r["value"]["urgency"] == "summary"]
    assert len(summary) == 1


def test_real_aux_sink_monitor_receives_urgent_record():
    """真实 AuxReportSink：注入捕获 monitor，断言 urgent 记录经 emit 真实流出。"""
    from common.L2_0_tools.connectors.aux_report_sink import AuxReportSink

    class _Monitor:
        def __init__(self):
            self.records = []

        def record_aux_report(self, record):
            self.records.append(record)

    monitor = _Monitor()
    sink = AuxReportSink(jsonl=False, monitor=monitor)
    auditor = ArchitectureAuditor(sink=sink, gate_config=_gate_cfg())
    _add_critical(auditor)
    auditor._gate_verdict_and_emit()

    urgent = [r for r in monitor.records if r["payload"]["urgency"] == "urgent"]
    assert len(urgent) == 1
    assert urgent[0]["stage"] == "gate"
    assert urgent[0]["module"] == "GATE-DEBUG-BACKDOOR"
    assert sink.count_of("GATE-DEBUG-BACKDOOR", "blocked") == 1
    assert sink.count_of("gate", "verdict") == 1


def test_real_aux_sink_orphan_critical_urgent_flows():
    """真实 AuxReportSink：双证据真孤儿 CRITICAL 经 monitor 真实流出 urgent。"""
    from common.L2_0_tools.connectors.aux_report_sink import AuxReportSink

    class _Monitor:
        def __init__(self):
            self.records = []

        def record_aux_report(self, record):
            self.records.append(record)

    monitor = _Monitor()
    sink = AuxReportSink(jsonl=False, monitor=monitor)
    auditor = ArchitectureAuditor(sink=sink, gate_config=_gate_cfg())
    _add_critical(auditor, rule_id="GATE-BACKEND-ORPHAN")
    auditor._gate_verdict_and_emit()

    urgent = [r for r in monitor.records if r["payload"]["urgency"] == "urgent"]
    assert len(urgent) == 1
    assert urgent[0]["stage"] == "gate"
    assert urgent[0]["module"] == "GATE-BACKEND-ORPHAN"
    assert urgent[0]["payload"]["evidence_status"] == "missing"
    assert sink.count_of("GATE-BACKEND-ORPHAN", "blocked") == 1
    assert sink.count_of("gate", "verdict") == 1


# ──────────────────────────────────────────────────────────────────────────
# 进程内命中计数 + 退出刷新（真实 Flask test_client，不启服务线程，tmp_path）
# ──────────────────────────────────────────────────────────────────────────

def _two_route_app():
    from flask import Flask
    app = Flask(__name__)

    @app.route("/api/alpha")
    def alpha():
        return {"ok": True}

    @app.route("/api/beta")
    def beta():
        return {"ok": True}

    return app


def test_hit_counter_counts_real_requests_and_refresh_dump(tmp_path):
    """A 打 2 次、B 打 0 次；退出刷新快照 A=2、B 按合并基线口径记显式 0。"""
    from common.L2_0_tools.connectors.url_map_snapshot import (
        install_request_hit_counter, build_observed_hits,
        dump_app_url_map, load_snapshot, normalize_rule)

    app = _two_route_app()
    counter = install_request_hit_counter(app)
    assert isinstance(counter, dict)

    client = app.test_client()
    client.get("/api/alpha")
    client.get("/api/alpha")  # A 两次；B 零次
    assert counter[normalize_rule("/api/alpha")] == 2

    # 直接调用退出刷新等价路径（不依赖真实解释器退出）：在册基线 0 + 观测计数覆盖
    snap = tmp_path / "map.json"
    dump_app_url_map(app, str(snap), hits=build_observed_hits(app, counter),
                     app_label="stream_core")
    ev = load_snapshot(str(snap))
    assert ev["hits"][normalize_rule("/api/alpha")] == 2
    # B 未命中：合并基线口径记显式 0（缺键/0 均不判真零流量）
    assert ev["hits"][normalize_rule("/api/beta")] == 0


def test_empty_startup_counter_does_not_flag_zero_traffic(tmp_path):
    """启动期空计数器 {}：未出现端点按缺键处理，不产生零流量 WARNING。"""
    from common.L2_0_tools.connectors.url_map_snapshot import (
        install_request_hit_counter, dump_app_url_map, load_snapshot)

    app = _two_route_app()
    counter = install_request_hit_counter(app)
    snap = tmp_path / "map.json"
    dump_app_url_map(app, str(snap), hits=counter, app_label="stream_core")
    ev = load_snapshot(str(snap))
    assert isinstance(ev["hits"], dict) and ev["hits"] == {}

    route = {"file": "x", "line": 1, "path": "/api/alpha", "handler": "alpha"}
    auditor = _make_auditor()
    auditor._gate_runtime = ev
    auditor._check_gate_backend([route], [], auditor._gate_load_config())
    assert _gate_issues(auditor, "GATE-BACKEND-ORPHAN") == []


def test_reconcile_zero_vs_positive_vs_missing_key():
    """计数在场：0 → WARNING 冗余；>0 → 不报；缺键 → 不判。"""
    from common.L2_0_tools.connectors.url_map_snapshot import normalize_rule

    rules = ["/api/alpha", "/api/beta", "/api/gamma"]
    hits = {normalize_rule("/api/alpha"): 2, normalize_rule("/api/beta"): 0}
    auditor = _make_auditor()
    auditor._gate_runtime = _available_runtime(rules=rules, hits=hits)
    routes = [
        {"file": "x", "line": 1, "path": "/api/alpha", "handler": "alpha"},
        {"file": "x", "line": 2, "path": "/api/beta", "handler": "beta"},
        {"file": "x", "line": 3, "path": "/api/gamma", "handler": "gamma"},
    ]
    auditor._check_gate_backend(routes, [], auditor._gate_load_config())
    issues = _gate_issues(auditor, "GATE-BACKEND-ORPHAN")
    assert len(issues) == 1
    assert issues[0].severity == "WARNING"
    assert "/api/beta" in issues[0].message


def test_counter_unavailable_falls_back_to_none(tmp_path):
    """计数器拿不到 → None；hits=None 行为与现状一致（无数据 ≠ 零流量）。"""
    from common.L2_0_tools.connectors.url_map_snapshot import (
        install_request_hit_counter, dump_app_url_map, load_snapshot)

    assert install_request_hit_counter(None) is None

    app = _two_route_app()
    snap = tmp_path / "map.json"
    dump_app_url_map(app, str(snap), hits=None, app_label="stream_core")
    ev = load_snapshot(str(snap))
    assert ev["hits"] is None

    route = {"file": "x", "line": 1, "path": "/api/alpha", "handler": "alpha"}
    auditor = _make_auditor()
    auditor._gate_runtime = ev
    auditor._check_gate_backend([route], [], auditor._gate_load_config())
    assert _gate_issues(auditor, "GATE-BACKEND-ORPHAN") == []
