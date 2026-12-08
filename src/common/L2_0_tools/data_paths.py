"""数据路径管理 — 从 path_registry.yaml + path_canon 读取, 零硬编码"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

from pathlib import Path
from typing import Dict, Optional


class DataPathManager(ToolBase):
    """数据路径管理器 — 从 path_registry.yaml 读取路径映射"""

    def __init__(self, project_root: Optional[Path] = None):
        if project_root is None:
            self.project_root = Path(__file__).resolve().parents[3]
        else:
            self.project_root = Path(project_root)

        self._registry: Dict[str, Path] = {}
        self._aliases: Dict[str, str] = {}
        self._loaded = False
        self._load_from_registry()

    def _load_from_registry(self):
        try:
            from common.L2_0_tools.path.canon import path_canon
            self._registry = {
                "data": path_canon.get_data_dir(),
                "output": path_canon.get_logs_dir("output"),
                "checkpoints": path_canon.get_checkpoints_dir(),
                "resources": path_canon.get_data_dir("resources"),
                "logs": path_canon.get_logs_dir(),
                "tmp": path_canon.get_data_dir("temp"),
                "weights": path_canon.get_weights_dir(),
                "models": path_canon.get_data_dir("models"),
                "params": path_canon.get_data_dir("params"),
                "knowledge": path_canon.get_data_dir("knowledge"),
                "states": path_canon.get_data_dir("states"),
                "exports": path_canon.get_data_dir("exports"),
                "memory": path_canon.get_data_dir("memory"),
            }
            self._aliases = dict(path_canon._aliases) if hasattr(path_canon, '_aliases') else {}
            self._loaded = True
        except Exception:
            self._load_fallback()

    def _load_fallback(self):
        data = self.project_root / "data"
        logs = self.project_root / "logs"
        self._registry = {
            "data": data,
            "output": logs / "output",
            "checkpoints": data / "checkpoints",
            "resources": data / "resources",
            "logs": logs,
            "tmp": data / "temp",
            "weights": data / "weights",
            "models": data / "models",
            "params": data / "params",
            "knowledge": data / "knowledge",
            "states": data / "states",
            "exports": data / "exports",
            "memory": data / "memory",
        }

    def _ensure(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> Path:
        if key in self._aliases:
            key = self._aliases[key]
        p = self._registry.get(key)
        if p is None:
            p = self.project_root / "data" / key
        return p

    def get_path(self, key: str, filename: str) -> Path:
        return self.get(key) / filename

    def get_or_create(self, key: str) -> Path:
        p = self.get(key)
        self._ensure(p)
        return p

    def resolve(self, path_str: str) -> Path:
        try:
            from common.L2_0_tools.path.canon import path_canon
            return path_canon.resolve_path(path_str)
        except Exception:
            return self.project_root / path_str

    def list_directory(self, key: str) -> list:
        d = self.get(key)
        if d.is_dir():
            return [p.name for p in d.iterdir()]
        return []

    def get_directory_structure(self) -> Dict[str, str]:
        return {k: str(v) for k, v in self._registry.items()}


data_path_manager = DataPathManager()


def get_data_path(data_type: str, filename: str) -> Path:
    return data_path_manager.get_path(data_type, filename)


def get_results_path(filename: str) -> Path:
    return data_path_manager.get_path("data", f"results/{filename}")


def get_images_path(filename: str) -> Path:
    return data_path_manager.get_path("data", f"images/{filename}")


def get_vision_path(filename: str) -> Path:
    return data_path_manager.get_path("data", f"vision/{filename}")


def get_logs_path(filename: str) -> Path:
    return data_path_manager.get_path("logs", f"app/{filename}")


def list_directory(data_type: str) -> list:
    return data_path_manager.list_directory(data_type)


def get_directory_structure() -> Dict[str, str]:
    return data_path_manager.get_directory_structure()


__all__ = [
    "DataPathManager",
    "data_path_manager",
    "get_data_path",
    "get_results_path",
    "get_images_path",
    "get_vision_path",
    "get_logs_path",
    "list_directory",
    "get_directory_structure",
]
