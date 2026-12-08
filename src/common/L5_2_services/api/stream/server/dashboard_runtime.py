# -*- coding: utf-8 -*-
"""Dashboard 运行时状态工具（P502-v8 存量治理拆分）

从 dashboard.py 拆分（原 1036 行 > 1000 行，规则 G 硬约束）。
职责：项目根定位 + server_runtime.json 跨进程状态读写
（dashboard / 隧道管理器共用，桌面端启动时扫描此文件自动对接）。

[拆分范围] dashboard.py 原 _find_project_root / _runtime_status_path /
_read_runtime_status / _write_runtime_status（4 个模块级函数 + _RUNTIME_FILE）。
依赖：仅标准库（os/json/time），不引入 dashboard 路由上下文。
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from typing import Optional

_DEFAULT_PORT = 7860          # 默认服务端口（__main__ 未显式传参时兜底）
_RUNTIME_FILE: Optional[str] = None   # server_runtime.json 路径（延迟计算）


import logging
_logger = logging.getLogger(__name__)
def _current_commit() -> str:
    """当前代码提交（git rev-parse --short HEAD）；失败 → unknown"""
    root = _find_project_root()
    if not root:
        return "unknown"
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root, capture_output=True, text=True, timeout=5)
        return (r.stdout or "").strip() or "unknown"
    except Exception:  # noqa: BLE001 — git 不可用不阻塞运行
        return "unknown"


def _find_project_root():
    """从本文件逐级上溯，定位含 src 的项目根目录"""
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        if os.path.basename(d) == "src":
            return os.path.dirname(d)
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return None


def runtime_status_path():
    global _RUNTIME_FILE
    if _RUNTIME_FILE is None:
        root = _find_project_root()
        _RUNTIME_FILE = os.path.join(root, "data", "states", "server_runtime.json") if root else None
    return _RUNTIME_FILE


def read_runtime_status() -> dict:
    """读服务运行时状态文件（不存在/损坏 → 空 dict，L8 不抛）"""
    path = runtime_status_path()
    if path and os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            _logger.debug("read_runtime_status 操作失败: %s", e)
    return {}


def get_unified_detections() -> dict:
    """统一检测来源：优先 worker 真实检测（source 以 dshow/static 开头），回退桌面线。
    返回 {"detections": [...], "source": "...", "worker_alive": bool}。
    归一化：worker 字段 label/conf → 统一为 class/confidence。"""
    # 1. 尝试 worker 真实检测
    worker_dets = []
    worker_source = None
    try:
        from common.L4_0_engines.hardware.unified.hardware.xpu_worker_client import get_xpu_worker_client
        client = get_xpu_worker_client()
        r = client.get_latest_detections()
        src = r.get("source", "") or ""
        # 与 camera_eye 一致：startswith 判定（dshow0/dshow1/static:xxx 均采信）
        # virtual 是黑帧占位，不采信
        if (src.startswith("dshow") or src.startswith("static")) and r.get("detections"):
            raw_dets = r["detections"]
            # schema 归一化：worker {label,conf,box} → 统一 {class,confidence,box}
            for d in raw_dets:
                cls = d.get("class") or d.get("label") or ""
                conf = d.get("confidence") or d.get("conf") or 0.0
                if cls:
                    worker_dets.append({"class": cls, "confidence": conf, "box": d.get("box")})
            worker_source = f"worker_{src.split(':')[0]}"
    except Exception as e:
        _logger.debug("get_unified_detections 操作失败: %s", e)

    # 2. 回退桌面线（server_runtime.json autonomous_perception）
    if worker_dets:
        return {"detections": worker_dets, "source": worker_source, "worker_alive": True}
    st = read_runtime_status()
    ap = (st or {}).get("autonomous_perception", {}) or {}
    desk_dets = ap.get("last_detections", []) or []
    if desk_dets:
        return {"detections": desk_dets, "source": "desktop_screenshot", "worker_alive": False}
    return {"detections": [], "source": "none", "worker_alive": False}


def write_runtime_status(port: Optional[int] = None, public_url: Optional[str] = None,
                         default_port: int = _DEFAULT_PORT):
    """写服务运行时状态文件 — 跨进程发现（dashboard / 隧道管理器共用）

    内容: pid / port / local_url / public_url(隧道) / updated_at
    桌面端启动时扫描此文件 + /api/discover 端点完成自动对接。
    """
    path = runtime_status_path()
    if not path:
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        existing = read_runtime_status()
        port = int(port) if port is not None else int(existing.get("port", default_port))
        _now = time.strftime("%Y-%m-%d %H:%M:%S")
        # 进程重启判定：pid 变化 → 刷新 started_at；同进程仅更新 updated_at
        _prev_pid = existing.get("pid")
        _cur_pid = os.getpid()
        _started = existing.get("started_at")
        if _prev_pid != _cur_pid or not _started:
            _started = _now
        existing.update({
            "pid": _cur_pid,
            "port": port,
            "local_url": f"http://127.0.0.1:{port}",
            # [P562-版本可见化] 运行代码提交（对照 git HEAD 一眼识别旧进程，
            #   治"修复已提交但运行进程仍是旧代码"的反复失效认知盲区）
            "code_commit": _current_commit(),
            "started_at": _started,
            "updated_at": _now,
        })
        if public_url:
            existing["public_url"] = public_url
        with open(path, "w", encoding="utf-8") as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)
    except Exception as e:
        _logger_debug("runtime 状态文件写入失败: %s", e)


def _logger_debug(fmt: str, *args):
    """极简日志（避免引入 logging 依赖链）"""
    try:
        import logging
        logging.getLogger("dashboard_runtime").debug(fmt, *args)
    except Exception as e:
        _logger.debug("_logger_debug 操作失败: %s", e)


__all__ = [
    "_find_project_root",
    "runtime_status_path",
    "read_runtime_status",
    "write_runtime_status",
]
