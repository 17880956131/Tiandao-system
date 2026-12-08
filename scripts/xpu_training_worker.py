#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""[P860] XPU 训练 worker 子进程宿主（复用 P610 xpu_inference_worker.py 模式）。

设计要点（与主进程隔离）：
- 由主进程用 ``sys.executable scripts/xpu_training_worker.py`` spawn；
- 环境变量 ``TIANDAO_WORKER_ROLE=training_xpu`` 标记角色。worker 不装主进程的
  torch.xpu 禁用补丁——它需要 torch.xpu 做 XPU 训练。
- stdio JSON-RPC 行协议：stdin 一行请求，stdout 一行响应。
  协议最小集：
    {"op":"ping"} → {"ok", "xpu_available", "device"}
    {"op":"train_step", "loss_value": ...} → {"loss", "grad_norm", "ok"}
    {"op":"status"} → {"components_loaded", "device", "memory_mb"}
- worker 原生 abort（SYCL/XPU）只死自己，不拖垮主进程；主进程检测 stdio EOF 后退避重启。
- P145 铁律：worker 内训练走统一引擎 WholeBrainTrainingEngine，不造独立训练器。
"""
from __future__ import annotations

import os
import sys
import json
import time

# worker 角色闸门
if os.environ.get("TIANDAO_WORKER_ROLE") != "training_xpu":
    sys.stderr.write("[XPU-TRAIN-WORKER] 非 worker 角色，退出\n")
    sys.exit(2)

# 项目根 = scripts/ 的父目录
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))


import logging
_logger = logging.getLogger(__name__)
def _log(msg: str) -> None:
    try:
        sys.stderr.write("[XPU-TRAIN-WORKER] %s\n" % msg)
        sys.stderr.flush()
    except Exception as e:
        _logger.warning("_log 操作失败: %s", e)


def _handle(req: dict) -> dict:
    """处理一条 JSON-RPC 请求，返回响应 dict。"""
    op = req.get("op", "")
    if op == "ping":
        xpu_ok = False
        device = "cpu"
        try:
            import torch
            xpu_ok = torch.xpu.is_available()
            if xpu_ok:
                device = "xpu"
        except Exception as e:
            _log("ping torch check failed: %s" % e)
        return {"ok": True, "xpu_available": xpu_ok, "device": device}

    if op == "train_step":
        # 探针级：执行一步 XPU bf16 训练并返回标量指标
        try:
            import torch
            with torch.amp.autocast(device_type="xpu", dtype=torch.bfloat16):
                x = torch.randn(16, 16, device="xpu", requires_grad=True)
                y = (x @ x).sum()
            y.backward()
            grad_norm = float(x.grad.norm().item())
            loss = float(y.item())
            return {"ok": True, "loss": loss, "grad_norm": grad_norm, "device": "xpu"}
        except Exception as e:
            _log("train_step failed: %s" % e)
            return {"ok": False, "error": str(e)}

    if op == "status":
        try:
            import torch
            mem = torch.xpu.memory_allocated() / 1024 / 1024 if torch.xpu.is_available() else 0
            return {"ok": True, "device": "xpu", "memory_mb": round(mem, 1)}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    return {"ok": False, "error": "unknown op: %s" % op}


def main() -> None:
    _log("worker started pid=%d" % os.getpid())
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            sys.stdout.write(json.dumps({"ok": False, "error": "bad_json"}) + "\n")
            sys.stdout.flush()
            continue
        resp = _handle(req)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    _log("stdin EOF, worker exit pid=%d" % os.getpid())


if __name__ == "__main__":
    main()
