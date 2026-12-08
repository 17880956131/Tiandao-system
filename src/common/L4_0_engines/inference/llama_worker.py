# -*- coding: utf-8 -*-
"""[P608/P610] llama.cpp 语言推理 worker 子进程宿主（能力模块）。

职责（只在 worker 子进程内成立，主进程**绝不** import 本模块的 Llama 路径）：
- 全工程唯一实例化 ``llama_cpp.Llama`` 的活路径（主进程 native-gate 禁入）。
- 读 ``standard_inference.yaml``（配置路由）拿 model_path / n_ctx / system_prompt，
  代码零硬编码权重路径（P363）。
- stdio JSON-RPC 行协议（与 P610 xpu worker 同先例：stdin 一行请求 / stdout 一行应答）：
    {"op":"ping"}                            → {"ok","pid","device","model_loaded"}
    {"op":"generate","text":..,"system":..} → {"ok","text","usage","latency_ms"}
- worker 原生崩溃只死自己，不拖主进程；主进程侧 client 检测 EOF/超时后降级。

被 ``scripts/llama_inference_worker.py``（薄壳，挂 src 到 sys.path 后调用
:func:`run_worker`）拉起；角色由环境变量 ``TIANDAO_WORKER_ROLE=inference_llama`` 把关。
"""
from __future__ import annotations

import os
import sys
import json
import time
from typing import Any, Dict, Optional
import logging
_logger = logging.getLogger(__name__)


def _log(msg: str) -> None:
    """结构化行日志走 stderr（不污染 stdout RPC 流），主进程转发进日志文件。"""
    try:
        sys.stderr.write("[LLAMA-WORKER] %s\n" % msg)
        sys.stderr.flush()
    except Exception as e:  # noqa: BLE001
        _logger.warning("_log 执行失败: %s", e)


def _load_standard_config() -> Dict[str, Any]:
    """从配置路由读 standard_inference.yaml（主/子进程同源，单点真源）。"""
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        cfg = load_yaml_config("standard_inference", required=False) or {}
        if cfg:
            return cfg
    except Exception as e:  # noqa: BLE001
        _log("配置路由读 standard_inference 失败，走内置兜底: %r" % e)
    return {}


def _resolve_model_path(model_path: str) -> str:
    """相对项目根的权重路径走 path_canon 规范化（不手写拼接）。"""
    try:
        from common.L5_0_core.path_canon import path_canon
        return str(path_canon.canonicalize(model_path))
    except Exception as e:  # noqa: BLE001
        _logger.warning("_resolve_model_path 执行失败: %s", e)
        root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))))
        return os.path.join(root, model_path.replace("/", os.sep))


def run_worker() -> int:
    """worker 主循环。退出码非 0 表示角色/初始化门禁失败。"""
    role = os.environ.get("TIANDAO_WORKER_ROLE", "")
    if role != "inference_llama":
        sys.stderr.write("[LLAMA-WORKER] 非 worker 角色(%r)，退出\n" % role)
        return 2

    cfg = _load_standard_config()
    model_path_rel = cfg.get("model_path", "")
    n_ctx = int(cfg.get("n_ctx", 1024))
    n_threads = int(cfg.get("n_threads", 0)) or None
    default_system = cfg.get("system_prompt", "用简短中文回答。")
    max_tokens = int(cfg.get("max_tokens", 128))
    temperature = float(cfg.get("temperature", 0.7))
    top_p = float(cfg.get("top_p", 0.9))
    payload_limit = int(os.environ.get("TIANDAO_WORKER_PAYLOAD_LIMIT_KB", "512")) * 1024

    abs_model = _resolve_model_path(model_path_rel) if model_path_rel else ""
    _log("worker 启动 pid=%d model=%s ctx=%d" % (os.getpid(), abs_model, n_ctx))

    # ── 唯一实例化 Llama 的位置（主进程不触碰）──
    llm: Any = None
    model_loaded = False
    device = str(cfg.get("device", "cpu"))
    try:
        if not abs_model or not os.path.exists(abs_model):
            _log("GGUF 权重不存在，仅 ping 可用: %s" % abs_model)
        else:
            from llama_cpp import Llama  # noqa: WPS433 — 原生库只在 worker 进程
            kwargs: Dict[str, Any] = dict(
                model_path=abs_model, n_ctx=n_ctx, verbose=False,
            )
            if n_threads:
                kwargs["n_threads"] = n_threads
            llm = Llama(**kwargs)
            model_loaded = True
            _log("Llama() 实例化成功 pid=%d backend=llama.cpp" % os.getpid())
    except Exception as e:  # noqa: BLE001
        _log("Llama() 加载失败(降级, 仅 ping): %r" % e)
        llm = None
        model_loaded = False

    for line in sys.stdin:
        line = (line or "").strip()
        if not line:
            continue
        if len(line.encode("utf-8")) > payload_limit:
            sys.stdout.write(json.dumps(
                {"ok": False, "error": "payload_guard_exceeded"}) + "\n")
            sys.stdout.flush()
            continue
        try:
            req = json.loads(line)
        except Exception as e:  # noqa: BLE001
            _logger.warning("run_worker 执行失败: %s", e)
            sys.stdout.write(json.dumps({"ok": False, "error": "bad_json"}) + "\n")
            sys.stdout.flush()
            continue

        op = req.get("op", "")
        t0 = time.time()
        try:
            if op == "ping":
                resp = {"ok": True, "pid": os.getpid(), "device": device,
                        "backend": "llama.cpp", "model_loaded": model_loaded}
            elif op == "generate":
                if not model_loaded or llm is None:
                    resp = {"ok": False, "degraded": True,
                            "reason": "model_not_loaded", "text": ""}
                else:
                    text = req.get("text", "")
                    system = req.get("system") or default_system
                    messages = []
                    if system:
                        messages.append({"role": "system", "content": system})
                    messages.append({"role": "user", "content": text})
                    r = llm.create_chat_completion(
                        messages=messages,
                        max_tokens=int(req.get("max_tokens", max_tokens)),
                        temperature=float(req.get("temperature", temperature)),
                        top_p=float(req.get("top_p", top_p)),
                    )
                    choice = r["choices"][0]
                    out = (choice.get("message", {}).get("content") or "").strip()
                    resp = {"ok": True, "text": out,
                            "usage": r.get("usage", {}),
                            "finish_reason": choice.get("finish_reason", "unknown")}
            else:
                resp = {"ok": False, "error": "unknown_op: %s" % op}
        except Exception as e:  # noqa: BLE001
            resp = {"ok": False, "error": "%r" % e, "text": ""}

        resp["latency_ms"] = round((time.time() - t0) * 1000.0, 1)
        resp.setdefault("pid", os.getpid())
        try:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        except Exception as e:  # noqa: BLE001
            _logger.warning("run_worker 执行失败: %s", e)
            break  # stdout 断 → 退出，主进程检测 EOF 重启

    _log("stdin EOF，worker 退出 pid=%d" % os.getpid())
    return 0


if __name__ == "__main__":
    sys.exit(run_worker())
