from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from dataclasses import dataclass
from typing import Dict, Any, List, Optional


logger = logging.getLogger(__name__)


@dataclass
class DependencyResolutionError(Exception):
    """依赖解析错误"""
    module_key: str
    reference: str
    message: str

    def __str__(self):
        return f"依赖解析失败 [{self.module_key}] 引用 {self.reference}: {self.message}"


class DependencyResolver(BaseModule):
    """专门处理依赖关系的解析"""

    REF_PREFIX = "$ref:"

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self.dependency_graph: Dict[str, List[str]] = {}

    def has_references(self, init_args: Dict[str, Any]) -> bool:
        """检查是否包含引用"""
        return any(
            isinstance(v, str) and v.startswith(self.REF_PREFIX)
            for v in init_args.values()
        )

    def resolve_references(self, init_args: Dict[str, Any],
                          components: Dict[str, Any]) -> Dict[str, Any]:
        """解析引用并替换为实际组件"""
        resolved = {}
        for key, value in init_args.items():
            if isinstance(value, str) and value.startswith(self.REF_PREFIX):
                ref_key = value[len(self.REF_PREFIX):]
                resolved[key] = components.get(ref_key)
                if resolved[key] is None:
                    self.logger.warning(f"无法解析引用: {ref_key}")
            else:
                resolved[key] = value
        return resolved

    def build_dependency_graph(self, module_configs: Dict[str, Dict[str, Any]]) -> Dict[str, List[str]]:
        """构建依赖关系图"""
        graph = {}
        for module_key, config in module_configs.items():
            init_args = config.get("init_args", {})
            dependencies = []

            for value in init_args.values():
                if isinstance(value, str) and value.startswith(self.REF_PREFIX):
                    ref_key = value[len(self.REF_PREFIX):]
                    dependencies.append(ref_key)

            graph[module_key] = dependencies

        self.dependency_graph = graph
        return graph

    def check_circular_dependency(self) -> Optional[List[str]]:
        """检查循环依赖"""
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {node: WHITE for node in self.dependency_graph}
        cycle = []

        def dfs(node, path):
            color[node] = GRAY
            for neighbor in self.dependency_graph.get(node, []):
                if color[neighbor] == GRAY:
                    cycle.extend(path[path.index(neighbor):] + [node])
                    return True
                if color[neighbor] == WHITE and dfs(neighbor, path + [node]):
                    return True
            color[node] = BLACK
            return False

        for node in self.dependency_graph:
            if color[node] == WHITE and dfs(node, []):
                return cycle

        return None
