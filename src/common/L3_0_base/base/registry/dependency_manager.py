# -*- coding: utf-8 -*-
"""
依赖拓扑管理器 — 跨类型依赖排序与循环依赖检测

衔接点：
  - 输入: CentralRegistry.list_all() 提供的全局注册视图
  - 输出: 按依赖顺序排列的启动序列
  - 被调: config_loader.register_from_config() 在加载配置后调用
"""
from __future__ import annotations

import logging
from collections import defaultdict, deque
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class L3DependencyManager:
    """依赖拓扑管理器

    支持跨类型依赖声明，自动拓扑排序，循环依赖检测。

    使用示例:
        dm = DependencyManager()
        dm.add_node("component:hermes_transformer",
                     depends_on=["model:language_model", "service:config_loader"])
        dm.add_node("service:chat_server",
                     depends_on=["component:hermes_transformer"])
        order = dm.get_start_order()  # → 按依赖顺序排列
    """

    def __init__(self):
        # 邻接表: node -> [依赖它的节点]
        self._graph: Dict[str, List[str]] = defaultdict(list)
        # 入度表: node -> 入度
        self._in_degree: Dict[str, int] = defaultdict(int)
        # 节点元数据: node -> {depends_on, category, enabled}
        self._nodes: Dict[str, dict] = {}

    # ═══════════════════════════════════════════════════════
    # 节点管理
    # ═══════════════════════════════════════════════════════

    def add_node(self, name: str, depends_on: Optional[List[str]] = None,
                 category: str = "unknown", enabled: bool = True):
        """添加节点到依赖图

        Args:
            name: 节点标识（建议格式: "category:name"）
            depends_on: 依赖列表（格式与 name 一致）
            category: 节点类型（service/tool/component/model）
            enabled: 是否启用
        """
        if name in self._nodes:
            logger.debug("节点已存在，更新依赖: %s", name)

        self._nodes[name] = {
            "depends_on": list(depends_on or []),
            "category": category,
            "enabled": enabled,
        }

        # 确保入度表中有该节点
        if name not in self._in_degree:
            self._in_degree[name] = 0

        # 构建反向邻接表（被依赖 -> 依赖者）
        for dep in (depends_on or []):
            self._graph[dep].append(name)
            self._in_degree[name] += 1
            # 确保依赖节点也在图中
            if dep not in self._in_degree:
                self._in_degree[dep] = 0

    def remove_node(self, name: str) -> bool:
        """从依赖图中移除节点"""
        if name not in self._nodes:
            return False

        del self._nodes[name]

        # 更新入度
        for dependents in self._graph.values():
            if name in dependents:
                dependents.remove(name)
                self._in_degree[name] -= 1

        # 移除该节点出发的边
        if name in self._graph:
            for dependent in self._graph[name]:
                self._in_degree[dependent] -= 1
            del self._graph[name]

        if name in self._in_degree:
            del self._in_degree[name]

        return True

    # ═══════════════════════════════════════════════════════
    # 拓扑排序（Kahn 算法）
    # ═══════════════════════════════════════════════════════

    def get_start_order(self) -> List[str]:
        """获取按依赖顺序排列的启动序列

        Returns:
            按依赖顺序排列的节点名列表（被依赖的先启动）

        Raises:
            RuntimeError: 存在循环依赖时抛出
        """
        # 检测循环依赖
        cycle = self.detect_cycle()
        if cycle:
            raise RuntimeError(f"检测到循环依赖: {' -> '.join(cycle)}")

        # 复制入度表（不修改原数据）
        in_degree = dict(self._in_degree)
        queue = deque([n for n, d in in_degree.items() if d == 0 and self._is_enabled(n)])
        result: List[str] = []

        while queue:
            node = queue.popleft()
            if self._is_enabled(node):
                result.append(node)

            for dependent in self._graph.get(node, []):
                in_degree[dependent] -= 1
                if in_degree[dependent] == 0 and self._is_enabled(dependent):
                    queue.append(dependent)

        # 检查是否所有启用节点都被处理
        enabled_nodes = [n for n in self._nodes if self._is_enabled(n)]
        if len(result) != len(enabled_nodes):
            missing = set(enabled_nodes) - set(result)
            raise RuntimeError(f"拓扑排序未完成，可能存在循环依赖: {missing}")

        return result

    def get_parallel_groups(self) -> List[List[str]]:
        """获取可并行启动的节点分组

        同一组内的节点没有依赖关系，可并行启动。

        Returns:
            分组列表，每组是可并行启动的节点名列表
        """
        order = self.get_start_order()
        groups: List[List[str]] = []
        current_group: List[str] = []
        current_depth = 0
        depth_map: Dict[str, int] = {}

        # 计算每个节点的深度（最长依赖链长度）
        for node in order:
            deps = self._nodes.get(node, {}).get("depends_on", [])
            if not deps:
                depth_map[node] = 0
            else:
                depth_map[node] = max(depth_map.get(d, 0) for d in deps) + 1

        # 按深度分组
        for node in order:
            d = depth_map[node]
            if d > current_depth:
                if current_group:
                    groups.append(current_group)
                current_group = [node]
                current_depth = d
            else:
                current_group.append(node)

        if current_group:
            groups.append(current_group)

        return groups

    # ═══════════════════════════════════════════════════════
    # 循环依赖检测
    # ═══════════════════════════════════════════════════════

    def detect_cycle(self) -> Optional[List[str]]:
        """检测循环依赖

        Returns:
            如果存在循环依赖，返回循环路径；否则返回 None
        """
        WHITE, GRAY, BLACK = 0, 1, 2
        color: Dict[str, int] = {n: WHITE for n in self._nodes}
        parent: Dict[str, Optional[str]] = {n: None for n in self._nodes}

        def dfs(node: str) -> Optional[List[str]]:
            color[node] = GRAY

            for dependent in self._graph.get(node, []):
                if dependent not in color:
                    continue
                if color[dependent] == GRAY:
                    # 找到循环，回溯路径
                    cycle = [dependent]
                    cur = node
                    while cur != dependent:
                        cycle.append(cur)
                        cur = parent.get(cur)
                        if cur is None:
                            break
                    cycle.append(dependent)
                    cycle.reverse()
                    return cycle
                if color[dependent] == WHITE:
                    parent[dependent] = node
                    result = dfs(dependent)
                    if result:
                        return result

            color[node] = BLACK
            return None

        for node in list(self._nodes.keys()):
            if color[node] == WHITE:
                result = dfs(node)
                if result:
                    return result

        return None

    # ═══════════════════════════════════════════════════════
    # 与 CentralRegistry 联动
    # ═══════════════════════════════════════════════════════

    def load_from_central_registry(self):
        """从 CentralRegistry 加载所有节点及其依赖"""
        try:
            from .central_registry import get_central_registry
            cr = get_central_registry()
            all_items = cr.list_all()

            # 服务
            for name in all_items.get("services", []):
                self.add_node(f"service:{name}", category="service")

            # 工具
            for name in all_items.get("tools", []):
                self.add_node(f"tool:{name}", category="tool")

            # 组件
            for name in all_items.get("components", []):
                self.add_node(f"component:{name}", category="component")

            # 模型
            for name in all_items.get("models", []):
                self.add_node(f"model:{name}", category="model")

            logger.info("从 CentralRegistry 加载了 %d 个节点", len(self._nodes))

        except Exception as e:
            logger.error("从 CentralRegistry 加载失败: %s", e)

    # ═══════════════════════════════════════════════════════
    # 辅助方法
    # ═══════════════════════════════════════════════════════

    def _is_enabled(self, name: str) -> bool:
        return self._nodes.get(name, {}).get("enabled", True)

    def get_stats(self) -> Dict[str, int]:
        """获取依赖图统计信息"""
        return {
            "total_nodes": len(self._nodes),
            "enabled_nodes": sum(1 for n in self._nodes if self._is_enabled(n)),
            "total_edges": sum(len(v) for v in self._graph.values()),
            "cycle_detected": self.detect_cycle() is not None,
        }

    def __repr__(self) -> str:
        return f"DependencyManager(nodes={len(self._nodes)}, edges={sum(len(v) for v in self._graph.values())})"
