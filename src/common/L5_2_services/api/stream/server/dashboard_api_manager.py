# -*- coding: utf-8 -*-
"""Dashboard API 管理器路由 — P168 代码长度治理提取

从 dashboard.py 提取（源 1104 行 → 拆出 API 管理器路由组 ~150 行）。
API 管理器：CRUD + 连接测试 + 历史（/api/manager/*）。
"""
from __future__ import annotations

import os
import time
import json
import threading

from flask import request, jsonify

from common.L4_0_engines.api.core_modules.stream_server_core import app


# ═══════════════════════════════════════════════════════
# API管理器路由 — CRUD + 连接测试 + 历史
# ═══════════════════════════════════════════════════════
_API_CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))), "configs", "api_endpoints.json")
_API_LOCK = threading.Lock()
_API_HISTORY = []


import logging
_logger = logging.getLogger(__name__)
def _load_api_config():
    try:
        with open(_API_CONFIG_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return {"endpoints": []}


def _save_api_config(cfg):
    with _API_LOCK:
        try:
            os.makedirs(os.path.dirname(_API_CONFIG_PATH), exist_ok=True)
            with open(_API_CONFIG_PATH, 'w', encoding='utf-8') as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)
        except Exception as e:
            _logger.debug("_save_api_config 操作失败: %s", e)


def _api_id():
    return str(int(time.time() * 1000))[-8:]


@app.route('/api/manager/list')
def api_manager_list():
    cfg = _load_api_config()
    return jsonify({"apis": cfg.get("endpoints", []), "ok": True})


@app.route('/api/manager/add', methods=['POST'])
def api_manager_add():
    data = request.get_json(silent=True) or {}
    name = (data.get('name') or '').strip()
    url = (data.get('base_url') or '').strip()
    if not name or not url:
        return jsonify({"ok": False, "message": "名称和Base URL为必填项"})
    cfg = _load_api_config()
    ep = {
        "id": _api_id(), "name": name, "base_url": url,
        "method": (data.get('method') or 'GET').upper(),
        "timeout": int(data.get('timeout', 30)),
        "api_key": (data.get('api_key') or '').strip(),
        "headers": data.get('headers') or {},
        "description": (data.get('description') or '').strip(),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "_status": "offline",
    }
    cfg.setdefault("endpoints", []).append(ep)
    _save_api_config(cfg)
    return jsonify({"ok": True, "id": ep["id"]})


@app.route('/api/manager/update', methods=['POST'])
def api_manager_update():
    data = request.get_json(silent=True) or {}
    rid = (data.get('id') or '').strip()
    if not rid:
        return jsonify({"ok": False, "message": "缺少ID"})
    cfg = _load_api_config()
    for ep in cfg.get("endpoints", []):
        if ep.get("id") == rid:
            ep["name"] = (data.get('name') or ep["name"]).strip()
            ep["base_url"] = (data.get('base_url') or ep["base_url"]).strip()
            ep["method"] = (data.get('method') or ep.get('method', 'GET')).upper()
            ep["timeout"] = int(data.get('timeout', ep.get('timeout', 30)))
            ep["api_key"] = (data.get('api_key') or ep.get('api_key', '')).strip()
            ep["headers"] = data.get('headers') or ep.get('headers', {})
            ep["description"] = (data.get('description') or ep.get('description', '')).strip()
            ep["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            _save_api_config(cfg)
            return jsonify({"ok": True})
    return jsonify({"ok": False, "message": "未找到该API"})


@app.route('/api/manager/delete', methods=['POST'])
def api_manager_delete():
    data = request.get_json(silent=True) or {}
    rid = (data.get('id') or '').strip()
    if not rid:
        return jsonify({"ok": False, "message": "缺少ID"})
    cfg = _load_api_config()
    cfg["endpoints"] = [ep for ep in cfg.get("endpoints", []) if ep.get("id") != rid]
    _save_api_config(cfg)
    return jsonify({"ok": True})


@app.route('/api/manager/test', methods=['POST'])
def api_manager_test():
    data = request.get_json(silent=True) or {}
    rid = (data.get('id') or '').strip()
    if not rid:
        return jsonify({"ok": False, "message": "缺少ID"})
    cfg = _load_api_config()
    ep = None
    for e in cfg.get("endpoints", []):
        if e.get("id") == rid:
            ep = e
            break
    if ep is None:
        return jsonify({"ok": False, "message": "未找到该API"})
    try:
        import urllib.request
        import urllib.error
        method = ep.get('method', 'GET').upper()
        url = ep.get('base_url', '')
        timeout = int(ep.get('timeout', 30))
        headers = dict(ep.get('headers', {}))
        if ep.get('api_key'):
            headers.setdefault('Authorization', 'Bearer ' + ep['api_key'])
        t0 = time.time()
        status = 0
        resp_text = ''
        try:
            req = urllib.request.Request(url, method=method, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = resp.status
                resp_text = resp.read().decode('utf-8', errors='replace')[:2000]
        except urllib.error.HTTPError as he:
            status = he.code
            resp_text = he.read().decode('utf-8', errors='replace')[:2000]
        except Exception as e:
            status = -1
            resp_text = str(e)
        elapsed = int((time.time() - t0) * 1000)
        ok = 200 <= status < 400
        ep["_status"] = "online" if ok else "error"
        ep["last_test"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save_api_config(cfg)
        hist = {"time": time.strftime("%H:%M:%S"), "method": method,
                "url": url[:120], "status": status, "duration": elapsed}
        _API_HISTORY.append(hist)
        if len(_API_HISTORY) > 200:
            _API_HISTORY[:] = _API_HISTORY[-200:]
        return jsonify({
            "ok": ok, "status": status, "duration_ms": elapsed,
            "response": resp_text[:500],
            "message": f"HTTP {status} ({elapsed}ms)" if status > 0 else f"连接失败: {resp_text[:80]}"
        })
    except Exception as e:
        return jsonify({"ok": False, "message": str(e)[:200]})


@app.route('/api/manager/history')
def api_manager_history():
    return jsonify({"history": _API_HISTORY[-50:], "total": len(_API_HISTORY)})
