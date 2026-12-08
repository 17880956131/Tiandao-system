# src/common/L4_0_engines/cognitive/context/shared_context.py
"""
SharedContext — 所有拓扑节点的输入/输出共享存储。

每个模块节点的输入从 ctx 读取，输出写入 ctx，
避免节点间通过函数参数直接传递，实现真正的数据流解耦。
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import threading
from typing import Any, Dict, List, Optional, Union

import torch


class SharedContext(BaseModule):
    """
    所有模块节点的输入/输出共享存储。

    数据分层：
    - scalars: 数值标量 (float / int)
    - tensors: 向量/张量 (torch.Tensor)
    - dicts: 字典 (concept_weights 等)
    - objects: 任意对象 (Hilbert 空间、自定义结果等)
    - module_scores: 模块自报告分数 {node_id: score}
    """

    def __init__(self):
        self.scalars: Dict[str, float] = {}
        self.tensors: Dict[str, torch.Tensor] = {}
        self.dicts: Dict[str, Dict[str, float]] = {}
        self.objects: Dict[str, Any] = {}
        self.module_scores: Dict[str, float] = {}
        self._lock = threading.RLock()

    # ── 读取 ──────────────────────────────────────────────────────────────

    def get(self, key: str, default: Any = None) -> Any:
        """统一读取接口，按类型优先级搜索所有存储区。"""
        with self._lock:
            if key in self.scalars:
                return self.scalars[key]
            if key in self.tensors:
                return self.tensors[key]
            if key in self.dicts:
                return self.dicts[key]
            if key in self.objects:
                return self.objects[key]
            return default

    def get_scalar(self, key: str, default: float = 0.0) -> float:
        with self._lock:
            return float(self.scalars.get(key, default))

    def get_tensor(self, key: str, default: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
        with self._lock:
            return self.tensors.get(key, default)

    def get_dict(self, key: str, default: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        with self._lock:
            return dict(self.dicts.get(key, default or {}))

    # ── 写入 ──────────────────────────────────────────────────────────────

    def set_scalar(self, key: str, value: float) -> None:
        with self._lock:
            self.scalars[key] = float(value)

    def set_tensor(self, key: str, value: torch.Tensor) -> None:
        with self._lock:
            self.tensors[key] = value

    def set_dict(self, key: str, value: Dict[str, float]) -> None:
        with self._lock:
            self.dicts[key] = dict(value)

    def set_object(self, key: str, value: Any) -> None:
        with self._lock:
            self.objects[key] = value

    def set_module_score(self, node_id: str, score: float) -> None:
        with self._lock:
            self.module_scores[node_id] = float(score)

    # ── 批量操作 ──────────────────────────────────────────────────────────

    def update(self, data: Dict[str, Any]) -> None:
        """批量更新，自动根据 value 类型分发到对应存储区。"""
        with self._lock:
            for key, value in data.items():
                if value is None:
                    continue
                if isinstance(value, torch.Tensor):
                    self.tensors[key] = value
                elif isinstance(value, dict):
                    self.dicts[key] = dict(value)
                elif isinstance(value, (int, float)):
                    self.scalars[key] = float(value)
                else:
                    self.objects[key] = value

    def get_all_keys(self) -> List[str]:
        """返回所有存储区的所有 key（去重）。"""
        with self._lock:
            keys = set()
            keys.update(self.scalars.keys())
            keys.update(self.tensors.keys())
            keys.update(self.dicts.keys())
            keys.update(self.objects.keys())
            return sorted(keys)

    def has(self, key: str) -> bool:
        with self._lock:
            return (
                key in self.scalars
                or key in self.tensors
                or key in self.dicts
                or key in self.objects
            )

    def clear_tensors(self) -> None:
        """清除张量缓存（每步训练后调用，释放显存）。"""
        with self._lock:
            self.tensors.clear()

    def copy(self) -> SharedContext:
        """深拷贝一份上下文（用于调试/回放）。"""
        new_ctx = SharedContext()
        with self._lock:
            new_ctx.scalars = dict(self.scalars)
            new_ctx.tensors = dict(self.tensors)
            new_ctx.dicts = {k: dict(v) for k, v in self.dicts.items()}
            new_ctx.objects = dict(self.objects)
            new_ctx.module_scores = dict(self.module_scores)
        return new_ctx

    def __repr__(self) -> str:
        return (
            f"SharedContext(keys={self.get_all_keys()}, "
            f"scalars={len(self.scalars)}, tensors={len(self.tensors)}, "
            f"dicts={len(self.dicts)}, objects={len(self.objects)}, "
            f"scores={len(self.module_scores)})"
        )
