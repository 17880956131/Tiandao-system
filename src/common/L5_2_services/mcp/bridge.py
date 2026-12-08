#!/usr/bin/env python3
"""
mcp_bridge.py — 天道系统 MCP 桥接层

让 Claude Code / OpenAI / 任意外部 agent 通过标准 HTTP 调用天道系统的认知能力。

三种使用模式:

1. 作为 MCP 服务器 (stdin/stdout JSON-RPC):
     claude mcp add tiandao -- python mcp_bridge.py --mcp-server

2. 作为命令行工具 (单次调用):
     python mcp_bridge.py perceive --query "识别物体"
     python mcp_bridge.py capture
     python mcp_bridge.py learn --concept "量子计算"
     python mcp_bridge.py diagnose
     python mcp_bridge.py kg-pending
     python mcp_bridge.py health
     python mcp_bridge.py tools  # 输出 MCP 工具定义 JSON

3. 作为 Python 库 (直接导入):
     from mcp_bridge import call_tool
     result = call_tool("tiandao_perceive", {"query": "识别物体"})

环境变量:
  TIANDAO_SERVER_URL  主项目地址 (默认 http://localhost:5000)
"""

import json
import os
from common.L1_0_definitions.brand import get_env_var
import sys
import base64
import argparse
import time
from typing import Any, Dict, Optional, List

SERVER_URL = get_env_var("SERVER_URL", "http://localhost:5000")

_client_session = None


def _sess():
    global _client_session
    if _client_session is None:
        import requests
        _client_session = requests.Session()
        _client_session.headers.update({
            "Content-Type": "application/json",
            "User-Agent": "TiandaoMCP/1.9.1",
        })
    return _client_session


def _get(path: str, timeout: float = 60) -> Dict[str, Any]:
    try:
        r = _sess().get("%s%s" % (SERVER_URL, path), timeout=timeout)
        if r.status_code == 200:
            ct = r.headers.get("Content-Type", "")
            if "text/plain" in ct:
                return {"raw": r.text}
            return r.json()
        return {"error": "HTTP %d" % r.status_code, "detail": r.text[:200]}
    except Exception as e:
        return {"error": str(e)}


def _post(path: str, data: dict = None, timeout: float = 60) -> Dict[str, Any]:
    try:
        body = json.dumps(data or {})
        r = _sess().post("%s%s" % (SERVER_URL, path), data=body, timeout=timeout)
        if r.status_code == 200:
            return r.json()
        return {"error": "HTTP %d" % r.status_code, "detail": r.text[:200]}
    except Exception as e:
        return {"error": str(e)}


def load_tools_schema() -> Dict[str, Any]:
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "configs", "mcp_tools.json")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "..", "configs", "mcp_tools.json")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def call_tool(tool_name: str, arguments: Dict[str, Any] = None) -> Dict[str, Any]:
    args = arguments or {}

    routes = {
        "tiandao_perceive":     lambda: _post("/perceive", args),
        "tiandao_capture":      lambda: _get("/camera/capture"),
        "tiandao_learn":        lambda: _post("/learn", args),
        "tiandao_diagnose":     lambda: _get("/pipeline/diagnose"),
        "tiandao_kg_pending":   lambda: _get("/learn/kg/pending"),
        "tiandao_health":       lambda: _get("/health"),
        "tiandao_stream_url":   lambda: {"stream_url": "%s/camera/stream" % SERVER_URL},
        "tiandao_code_verify":  lambda: _post("/verify/code", args),
    }

    handler = routes.get(tool_name)
    if handler is None:
        return {"error": "未知工具: %s, 可用: %s" % (tool_name, list(routes.keys()))}

    return handler()


# ═══════════════════════════════════════════════════════════════
# MCP 服务器模式 (stdin/stdout JSON-RPC)
# ═══════════════════════════════════════════════════════════════

def _mcp_serve():
    tools_def = load_tools_schema()

    def _respond(request_id, result):
        resp = {"jsonrpc": "2.0", "id": request_id, "result": result}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    def _error(request_id, code, message):
        resp = {"jsonrpc": "2.0", "id": request_id,
                "error": {"code": code, "message": message}}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue

        mid = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params", {})

        if method == "tools/list":
            _respond(mid, tools_def)

        elif method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments", {})
            result = call_tool(tool_name, tool_args)
            _respond(mid, {
                "content": [
                    {"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}
                ]
            })

        elif method == "ping":
            _respond(mid, {"status": "ok"})

        else:
            _error(mid, -32601, "未知方法: %s" % method)


# ═══════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════

def _cli():
    parser = argparse.ArgumentParser(description="天道系统 MCP 桥接")
    parser.add_argument("--mcp-server", action="store_true", help="MCP JSON-RPC stdin/stdout 模式")
    parser.add_argument("--server", type=str, default="", help="主项目 API 地址 (默认 $TIANDAO_SERVER_URL 或 http://localhost:5000)")

    sub = parser.add_subparsers(dest="command")

    p_perceive = sub.add_parser("perceive")
    p_perceive.add_argument("--query", type=str, default="识别物体")
    p_perceive.add_argument("--concept", type=str, default="实时感知")
    p_perceive.add_argument("--image", type=str, default=None, help="图片文件路径")

    sub_perceive = sub.add_parser("capture")
    sub_learn = sub.add_parser("learn")
    sub_learn.add_argument("--concept", type=str, required=True)
    sub_learn.add_argument("--feedback", type=str, default="")
    sub_diag = sub.add_parser("diagnose")
    sub_kg = sub.add_parser("kg-pending")
    sub_health = sub.add_parser("health")
    sub_tools = sub.add_parser("tools")
    sub_stream = sub.add_parser("stream-url")

    args = parser.parse_args()

    if args.server:
        global SERVER_URL
        SERVER_URL = args.server

    if args.mcp_server:
        _mcp_serve()
        return

    if args.command == "perceive":
        data = {"query": args.query, "concept": args.concept}
        if args.image:
            with open(args.image, "rb") as f:
                data["image_b64"] = base64.b64encode(f.read()).decode()
        print(json.dumps(_post("/perceive", data), ensure_ascii=False, indent=2))

    elif args.command == "capture":
        print(json.dumps(_get("/camera/capture"), ensure_ascii=False, indent=2))

    elif args.command == "learn":
        print(json.dumps(_post("/learn", {
            "concept": args.concept,
            "feedback": args.feedback,
            "outcome": "success",
        }), ensure_ascii=False, indent=2))

    elif args.command == "diagnose":
        print(json.dumps(_get("/pipeline/diagnose"), ensure_ascii=False, indent=2))

    elif args.command == "kg-pending":
        print(json.dumps(_get("/learn/kg/pending"), ensure_ascii=False, indent=2))

    elif args.command == "health":
        r = _get("/health")
        ps = _get("/pipeline/status")
        r["pipeline"] = ps
        print(json.dumps(r, ensure_ascii=False, indent=2))

    elif args.command == "tools":
        print(json.dumps(load_tools_schema(), ensure_ascii=False, indent=2))

    elif args.command == "stream-url":
        print("%s/camera/stream" % SERVER_URL)

    else:
        parser.print_help()


if __name__ == "__main__":
    _cli()