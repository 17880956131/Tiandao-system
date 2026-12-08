# -*- coding: utf-8 -*-
"""OpenCLI 核心运行时组件 — ManifestCache + OutputFormatter"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import csv
import hashlib
import io
import json
import os
import yaml
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.types.opencli.runtime.types import OutputFormat


class ManifestCache(BaseModule):
    """OpenCLI 模块清单预编译缓存"""

    def __init__(self, cache_path: Optional[str] = None):
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._cache_path = cache_path or os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "data", "opencli_manifest.json"
        )
        self._dirty = False

    def load(self) -> bool:
        try:
            if os.path.exists(self._cache_path):
                with open(self._cache_path, "r", encoding="utf-8") as f:
                    self._cache = json.load(f)
                return True
        except Exception:
            self._cache = {}
        return False

    def save(self) -> bool:
        if not self._dirty:
            return False
        try:
            os.makedirs(os.path.dirname(self._cache_path), exist_ok=True)
            with open(self._cache_path, "w", encoding="utf-8") as f:
                json.dump(self._cache, f, ensure_ascii=False, indent=2)
            self._dirty = False
            return True
        except Exception:
            return False

    def add(self, name: str, yaml_data: Optional[Dict] = None,
            python_path: Optional[str] = None,
            mode: str = "python") -> None:
        key = hashlib.md5(name.encode()).hexdigest()[:8]
        self._cache[name] = {
            "key": key,
            "mode": mode,
            "yaml_data": yaml_data,
            "python_path": python_path,
            "compiled": True,
        }
        self._dirty = True

    def get(self, name: str) -> Optional[Dict[str, Any]]:
        return self._cache.get(name)

    def has(self, name: str) -> bool:
        return name in self._cache

    def clear(self) -> None:
        self._cache.clear()
        self._dirty = True

    @property
    def stats(self) -> Dict[str, Any]:
        yaml_count = sum(1 for v in self._cache.values() if v.get("mode") == "yaml")
        python_count = sum(1 for v in self._cache.values() if v.get("mode") == "python")
        return {
            "total": len(self._cache),
            "yaml_modules": yaml_count,
            "python_modules": python_count,
            "dirty": self._dirty,
            "cache_path": self._cache_path,
        }


class OutputFormatter(BaseModule):
    """OpenCLI 多格式输出 — table/json/yaml/md/csv/plain"""

    def __init__(self):
        self._render_count = 0

    def render(self, data: Any, format: OutputFormat = OutputFormat.TABLE) -> str:
        self._render_count += 1
        fmt = format.value if hasattr(format, "value") else str(format)

        renderers = {
            "json": self._render_json,
            "yaml": self._render_yaml,
            "table": self._render_table,
            "md": self._render_markdown,
            "markdown": self._render_markdown,
            "csv": self._render_csv,
            "plain": self._render_plain,
            "text": self._render_plain,
        }
        renderer = renderers.get(fmt, self._render_plain)
        return renderer(data)

    def _render_json(self, data: Any) -> str:
        return json.dumps(data, ensure_ascii=False, indent=2, default=str)

    def _render_yaml(self, data: Any) -> str:
        return yaml.dump(data, allow_unicode=True, default_flow_style=False)

    def _render_table(self, data: Any) -> str:
        if isinstance(data, dict):
            rows = [[k, str(v)] for k, v in data.items()]
            return self._format_table(["Key", "Value"], rows)
        elif isinstance(data, list) and len(data) > 0:
            if isinstance(data[0], dict):
                keys = list(data[0].keys())
                rows = [[str(row.get(k, "")) for k in keys] for row in data]
                return self._format_table(keys, rows)
            else:
                rows = [[str(i), str(v)] for i, v in enumerate(data)]
                return self._format_table(["#", "Value"], rows)
        return str(data)

    def _format_table(self, headers: List[str], rows: List[List[str]]) -> str:
        widths = [len(h) for h in headers]
        for row in rows:
            for i, cell in enumerate(row):
                if i < len(widths):
                    widths[i] = max(widths[i], min(len(str(cell)), 50))

        def format_row(cells):
            return "| " + " | ".join(
                str(cells[i]).ljust(widths[i]) if i < len(cells) else ""
                for i in range(len(headers))
            ) + " |"

        sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
        lines = [format_row(headers), sep]
        for row in rows:
            lines.append(format_row(row))
        return "\n".join(lines)

    def _render_markdown(self, data: Any) -> str:
        if isinstance(data, dict):
            lines = ["| Key | Value |", "|-----|-------|"]
            for k, v in data.items():
                lines.append(f"| {k} | {v} |")
            return "\n".join(lines)
        return str(data)

    def _render_csv(self, data: Any) -> str:
        output = io.StringIO()
        writer = csv.writer(output)
        if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
            keys = list(data[0].keys())
            writer.writerow(keys)
            for row in data:
                writer.writerow([str(row.get(k, "")) for k in keys])
        elif isinstance(data, dict):
            for k, v in data.items():
                writer.writerow([k, str(v)])
        else:
            writer.writerow([str(data)])
        return output.getvalue()

    def _render_plain(self, data: Any) -> str:
        if isinstance(data, (dict, list)):
            return json.dumps(data, ensure_ascii=False, indent=2, default=str)
        return str(data)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "render_count": self._render_count,
            "supported_formats": list(OutputFormat),
        }
