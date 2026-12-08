# -*- coding: utf-8 -*-
"""系统操作工具逻辑（P460 阶段二·能力层）— 清理 C 盘临时文件。

属 L4 天道系统 Agent 工具层：由全脑/Agent 的 ReAct 循环调用（形象工程只委托+表达）。
安全原则：默认 dry_run 只扫描报告；只清理用户级临时目录；只删文件不删目录。
"""
from __future__ import annotations

import os
import time
from typing import Dict, Any, List
import logging
_logger = logging.getLogger(__name__)


def _temp_dirs() -> List[str]:
    """用户级临时目录清单（Windows），去重。"""
    dirs: List[str] = []
    for env in ("TEMP", "TMP"):
        v = os.environ.get(env)
        if v and os.path.isdir(v):
            dirs.append(v)
    la = os.environ.get("LOCALAPPDATA")
    if la:
        p = os.path.join(la, "Temp")
        if os.path.isdir(p):
            dirs.append(p)
    return list(dict.fromkeys(dirs))


def _fmt(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f}{unit}" if unit != "B" else f"{int(size)}B"
        size /= 1024
    return f"{size:.1f}GB"


def scan_cleanup_targets() -> Dict[str, Any]:
    """扫描可清理的临时文件，返回 {dirs, total_files, total_bytes}。"""
    result: Dict[str, Any] = {"dirs": [], "total_files": 0, "total_bytes": 0}
    for d in _temp_dirs():
        files = 0
        size = 0
        try:
            for root, _dirs, names in os.walk(d):
                for n in names:
                    try:
                        size += os.path.getsize(os.path.join(root, n))
                        files += 1
                    except OSError as e:
                        _logger.debug("scan_cleanup_targets 执行失败: %s", e)
                        continue
        except OSError as e:
            _logger.debug("scan_cleanup_targets 执行失败: %s", e)
            continue
        result["dirs"].append({"path": d, "files": files, "bytes": size})
        result["total_files"] += files
        result["total_bytes"] += size
    return result


def execute_cleanup(dry_run: bool = True, min_age_days: int = 0) -> Dict[str, Any]:
    """执行清理。dry_run=True 只扫描不删；否则删除临时文件（只删文件，不删目录）。"""
    scan = scan_cleanup_targets()
    removed = 0
    errors = 0
    cutoff = time.time() - min_age_days * 86400 if min_age_days > 0 else 0.0
    if not dry_run:
        for d in _temp_dirs():
            try:
                for root, _dirs, names in os.walk(d):
                    for n in names:
                        fp = os.path.join(root, n)
                        try:
                            if cutoff and os.path.getmtime(fp) > cutoff:
                                continue
                            os.remove(fp)
                            removed += 1
                        except OSError as e:
                            _logger.debug("execute_cleanup 执行失败: %s", e)
                            errors += 1
            except OSError as e:
                _logger.debug("execute_cleanup 执行失败: %s", e)
                continue
    freed = scan["total_bytes"] if not dry_run else 0
    return {
        "ok": True,
        "dry_run": dry_run,
        "total_files": scan["total_files"],
        "total_bytes": scan["total_bytes"],
        "total_human": _fmt(scan["total_bytes"]),
        "removed_files": removed,
        "freed_bytes": freed,
        "freed_human": _fmt(freed) if not dry_run else "0（dry_run 未删）",
        "errors": errors,
        "dirs": scan["dirs"],
    }
