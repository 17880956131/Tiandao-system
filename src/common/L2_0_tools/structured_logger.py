# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from typing import Any, Dict, Optional

from common.L2_0_tools.tools_core.tool_base import ToolBase
from .health.report import HealthReport


class StructuredLogger(ToolBase):
    def __init__(self, log_dir: str = "./logs", max_file_mb: int = 100):
        super().__init__()
        self._log_dir = log_dir
        self._max_file_mb = max_file_mb
        self._lock = threading.Lock()
        self._current_file: Optional[str] = None
        os.makedirs(log_dir, exist_ok=True)

    def _get_log_file(self) -> str:
        date = datetime.now().strftime("%Y%m%d")
        base = os.path.join(self._log_dir, f"tiandao_{date}")
        idx = 0
        while idx < 100:
            path = f"{base}_{idx:02d}.jsonl" if idx > 0 else f"{base}.jsonl"
            if not os.path.exists(path):
                break
            if os.path.getsize(path) < self._max_file_mb * 1024 * 1024:
                break
            idx += 1
        return path

    def _write(self, record: Dict[str, Any]):
        if "timestamp" not in record:
            record["timestamp"] = datetime.now().isoformat()
        with self._lock:
            path = self._get_log_file()
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def log_event(self, event: str, data: Dict[str, Any] = None):
        self._write({"event": event, "data": data or {}})

    def log_system_health(self, report: HealthReport):
        self._write({"event": "system_health", "data": report.to_dict()})

    def log_metrics(self, metrics: Dict[str, Any]):
        self._write({"event": "metrics", "data": metrics})

    def log_error(self, error: str, context: Dict[str, Any] = None):
        self._write({"event": "error", "error": error, "context": context or {}})

    def log_audit(self, action: str, actor: str, details: Dict[str, Any] = None):
        self._write({
            "event": "audit", "action": action, "actor": actor,
            "details": details or {},
        })

    def get_stats(self) -> Dict[str, Any]:
        if not os.path.isdir(self._log_dir):
            return {"log_files": 0, "log_dir": self._log_dir}
        files = sorted([f for f in os.listdir(self._log_dir) if f.endswith('.jsonl')])
        total_size = sum(os.path.getsize(os.path.join(self._log_dir, f)) for f in files)
        return {
            "log_files": len(files),
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "log_dir": os.path.abspath(self._log_dir),
        }
