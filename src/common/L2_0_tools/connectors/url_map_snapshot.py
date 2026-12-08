# -*- coding: utf-8 -*-
"""Flask url_map 运行期快照连接器 — 上线闸门 GATE-BACKEND-ORPHAN 的运行期证据来源。

背景：静态扫描无法区分「真已注册路由」与「无人消费的孤儿入口」。应用启动后，
直接读取真实 Flask 实例的 ``app.url_map``（完整、确定、零额外请求流量），落一份
快照；架构审计据此与静态扫描结果对账，把安全阻断与冗余提示分开。

纪律（对齐 aux_report_sink / health_inspector 既有接缝）：
  - 纯标准库；模块导入不做任何 I/O，dump 才写文件；无后台线程、无常驻大对象；
  - 路径由调用方经配置 + path_canon.canonicalize 传入，本模块不硬编码业务路径；
  - 任何异常都降级为返回空结果/仅日志，不阻断启动主链路。
"""
from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

_logger = logging.getLogger(__name__)

# Flask 转换器片段：<int:id> / <string:name> / <path:topic> / <filename> → <param>
_CONVERTER_RE = re.compile(r"<[^>]+>")


def normalize_rule(rule: str) -> str:
    """把 Flask 路由规则归一为占位形式，便于与静态扫描路径比对。

    ``/api/models/<model_id>/manifest`` 与 ``/api/models/<int:id>/manifest``
    归一后同为 ``/api/models/<param>/manifest``。
    """
    if not rule:
        return ""
    return _CONVERTER_RE.sub("<param>", rule.strip())


def iter_app_rules(app: Any) -> List[Dict[str, Any]]:
    """读取一个 Flask app 的 url_map，导出规则/端点/方法（不发任何请求）。

    app 无 url_map 或读取异常时返回空列表，调用方按证据缺失降级处理。
    """
    rules: List[Dict[str, Any]] = []
    url_map = getattr(app, "url_map", None)
    if url_map is None:
        return rules
    try:
        for r in url_map.iter_rules():
            methods = sorted(m for m in (r.methods or ())
                             if m not in ("HEAD", "OPTIONS"))
            rules.append({
                "rule": getattr(r, "rule", ""),
                "endpoint": getattr(r, "endpoint", ""),
                "methods": methods,
            })
    except Exception as exc:  # noqa: BLE001 — 读 url_map 失败不阻断
        _logger.debug("[url_map_snapshot] iter_rules 失败: %s", exc)
    return rules


def install_request_hit_counter(app: Any) -> Optional[Dict[str, int]]:
    """在 app 上挂进程内真实请求命中计数器，返回可变计数表引用。

    语义边界（调用方/审计须同步理解）：
      - 计数只覆盖**本进程观测生命周期内**由该 app 处理的真实请求，不是全局/跨实例结论；
      - 键优先取归一化规则路径，缺失时回退 endpoint；只按实际请求创建，天然有界；
      - 未被请求过的端点**不产生键**（缺键 ≠ 零流量，审计侧据此不判冗余 WARNING）；
      - Flask 缺失/挂载失败返回 None，调用方回退 hits=None（无数据 ≠ 零流量）。
    """
    hits: Dict[str, int] = {}
    if app is None or not hasattr(app, "before_request"):
        return None
    try:
        @app.before_request
        def _count_request():  # noqa: ANN202 — Flask 请求钩子
            try:
                from flask import request
                rule = getattr(request, "url_rule", None)
                rule_str = getattr(rule, "rule", "") if rule is not None else ""
                if rule_str:
                    key = normalize_rule(rule_str)
                else:
                    key = getattr(request, "endpoint", None) or ""
                if key:
                    hits[key] = hits.get(key, 0) + 1
            except Exception as exc:  # noqa: BLE001 — 计数失败不影响请求
                _logger.debug("[url_map_snapshot] 命中计数失败: %s", exc)
    except Exception as exc:  # noqa: BLE001 — 挂载失败降级
        _logger.debug("[url_map_snapshot] 命中计数器安装失败: %s", exc)
        return None
    return hits


def build_observed_hits(app: Any, counter: Optional[Dict[str, int]]) -> Dict[str, int]:
    """合并在册规则基线(0)与进程内观测计数，供退出刷新快照使用。

    在册端点本次进程未命中记显式 0，已命中记实际次数。未注册的键不入库；
    ``counter`` 拿不到时仅返回在册基线 0 表。
    """
    merged: Dict[str, int] = {}
    for entry in iter_app_rules(app):
        norm = normalize_rule(entry.get("rule", ""))
        if norm:
            merged[norm] = 0
        if entry.get("endpoint"):
            merged[entry["endpoint"]] = 0
    if isinstance(counter, dict):
        for key, value in counter.items():
            try:
                merged[str(key)] = int(value)
            except (TypeError, ValueError):
                merged[str(key)] = 0
    return merged


def dump_app_url_map(app: Any, out_path: str,
                     hits: Optional[Dict[str, int]] = None,
                     app_label: Optional[str] = None) -> bool:
    """把 app.url_map 落盘为审计可消费的快照 JSON。返回是否成功写出。

    hits: 可选进程内命中计数表（endpoint/路径 → 次数）；None 表示流量证据源缺失，
    不得据此判定「零流量」。
    """
    try:
        rules = iter_app_rules(app)
        payload: Dict[str, Any] = {
            "evidence_status": "available",
            "captured_at": datetime.now().isoformat(timespec="seconds"),
            "source": "flask_url_map",
            "apps": [app_label] if app_label else [],
            "rules": rules,
            "hits": hits,
        }
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return True
    except Exception as exc:  # noqa: BLE001 — 落盘失败仅告警，不影响启动
        _logger.warning("[url_map_snapshot] 快照写出失败(%s): %s", out_path, exc)
        return False


def load_snapshot(path: str) -> Dict[str, Any]:
    """读取快照。文件缺失/解析失败/结构不符时返回 status=missing 的空证据表。

    返回结构::
        {"status": "available"|"missing", "rules": set, "endpoints": set,
         "hits": Optional[dict], "source": str, "rule_count": int}
    """
    missing: Dict[str, Any] = {
        "status": "missing", "rules": set(), "endpoints": set(),
        "hits": None, "source": "none", "rule_count": 0,
    }
    if not path or not os.path.isfile(path):
        return missing
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        _logger.debug("[url_map_snapshot] 快照解析失败: %s", exc)
        return missing
    rules_raw = data.get("rules")
    if not isinstance(rules_raw, list) or not rules_raw:
        # 空表不得冒充「无路由」：结构存在但无规则仍按证据缺失降级。
        return missing
    rules: Set[str] = set()
    endpoints: Set[str] = set()
    for entry in rules_raw:
        if not isinstance(entry, dict):
            continue
        rule = str(entry.get("rule", ""))
        if rule:
            rules.add(normalize_rule(rule))
        ep = str(entry.get("endpoint", ""))
        if ep:
            endpoints.add(ep)
    hits = data.get("hits")
    if not isinstance(hits, dict):
        hits = None
    return {
        "status": "available",
        "rules": rules,
        "endpoints": endpoints,
        "hits": hits,
        "source": str(data.get("source") or "flask_url_map"),
        "rule_count": len(rules),
    }
