# -*- coding: utf-8 -*-
"""
PhaseTopology — 自适应 Phase 依赖图排序

问题:
  硬编码的 Phase 列表导致初始化顺序错误 (subscription_bridge 在 training_start 之后)
  每次发现顺序问题都需要手动调整列表

解决:
  声明式 Phase 依赖图 → 拓扑排序自动计算最优初始化顺序
  
  规则: 如果 Phase A 的模块依赖 Phase B 提供的资源, 则 B 排在 A 之前
        如果 Phase A 提供资源 X, Phase B 需要 X, 则 A 排在 B 之前

用法:
  topo = PhaseTopology()
  order = topo.compute_order()
  # → ['memory_preload', 'weight_scan', 'core_init', 
  #     'subscription_bridge',  ← 自动提到 training_start 之前!
  #     'training_start', 'stream_server', ...]
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
from collections import defaultdict
from typing import Dict, List, Set, Tuple

_logger = get_logger("phase_topo")


# ── Phase 能力声明: 每个 Phase 提供什么资源 ──
PHASE_PROVIDES: Dict[str, List[str]] = {
    "memory_preload":    ["memory_files", "kg_seed", "cognitive_state_load"],
    "weight_scan":       ["weight_registry", "weight_manifest"],
    "core_init":         ["tiandao_system", "module_registry", "component_registry"],
    "subscription_bridge": ["subscription_pipeline", "sensor_channels", "perception_data"],
    "weight_inject":     ["model_weights_loaded", "weight_hot_reload"],
    "training_start":    ["trunk_pipeline", "physical_trainer", "dual_line_trainer",
                          "training_loop", "model_ready"],
    "stream_server":     ["api_server", "flask_app", "dashboard"],
    "weight_watcher":    ["weight_monitor", "auto_reload"],
    "consciousness":     ["consciousness_daemon", "hilbert_state", "consciousness_matrix"],
    "video_perception":  ["video_bridge", "camera_stream", "perception_frames"],
    "compliance_check":  ["compliance_report", "architecture_audit"],
    "screen_learning":   ["screen_agent", "ui_learning"],
}

# ── Phase 依赖声明: 每个 Phase 依赖什么资源 ──
PHASE_REQUIRES: Dict[str, List[str]] = {
    "memory_preload":    [],
    "weight_scan":       ["memory_files"],
    "core_init":         ["memory_files"],
    "subscription_bridge": ["tiandao_system", "component_registry"],
    "weight_inject":     ["weight_registry", "tiandao_system"],
    "training_start":    ["subscription_pipeline", "model_weights_loaded",
                          "tiandao_system"],  # ← 关键! training 依赖订阅管道
    "stream_server":     ["tiandao_system", "trunk_pipeline"],
    "weight_watcher":    ["weight_registry", "model_ready"],
    "consciousness":     ["tiandao_system", "trunk_pipeline"],
    "video_perception":  ["subscription_pipeline", "tiandao_system"],
    "compliance_check":  ["subscription_pipeline"],  # 检查依赖订阅管道
    "screen_learning":   ["video_bridge", "trunk_pipeline"],
}

# ── 默认顺序 (回退) ──
DEFAULT_ORDER = [
    'memory_preload', 'weight_scan', 'core_init',
    'subscription_bridge', 'weight_inject',
    'training_start', 'stream_server', 'weight_watcher',
    'consciousness', 'video_perception', 'compliance_check',
    'screen_learning',
]


class PhaseTopology(BaseModule):
    """Phase 依赖图拓扑排序器"""

    def __init__(self):
        self._provides = dict(PHASE_PROVIDES)
        self._requires = dict(PHASE_REQUIRES)

    def add_phase(self, name: str, provides: List[str] = None,
                  requires: List[str] = None):
        """动态注册新的 Phase"""
        if provides:
            self._provides[name] = provides
        if requires:
            self._requires[name] = requires

    def compute_order(self, phases: List[str] = None) -> List[str]:
        """计算拓扑排序后的 Phase 列表。

        Args:
            phases: 需要排序的 Phase 名称列表, 默认使用 DEFAULT_ORDER

        Returns:
            拓扑排序后的 Phase 列表
        """
        if phases is None:
            phases = list(DEFAULT_ORDER)

        # 构建资源 → 提供者 映射
        resource_provider: Dict[str, str] = {}
        for phase in phases:
            for res in self._provides.get(phase, []):
                resource_provider[res] = phase

        # 构建 Phase 依赖图
        graph: Dict[str, Set[str]] = {p: set() for p in phases}
        indegree: Dict[str, int] = {p: 0 for p in phases}

        for phase in phases:
            for req in self._requires.get(phase, []):
                provider = resource_provider.get(req)
                if provider and provider != phase:
                    graph[provider].add(phase)
                    indegree[phase] = indegree.get(phase, 0) + 1

        # Kahn 拓扑排序
        queue = [p for p in phases if indegree.get(p, 0) == 0]
        result = []

        while queue:
            node = queue.pop(0)
            result.append(node)
            for neighbor in graph.get(node, set()):
                indegree[neighbor] -= 1
                if indegree[neighbor] == 0:
                    queue.append(neighbor)

        # 检查是否有环
        remaining = [p for p in phases if p not in result]
        if remaining:
            _logger.warning(
                "[PhaseTopo] 检测到 Phase 依赖环: %s, 使用默认顺序",
                remaining,
            )
            return list(DEFAULT_ORDER)

        # 验证结果完整性
        if set(result) != set(phases):
            # 添加未包含的 Phase
            for p in phases:
                if p not in result:
                    result.append(p)

        return result

    def print_graph(self, phases: List[str] = None):
        """打印依赖图 (用于调试)"""
        if phases is None:
            phases = list(DEFAULT_ORDER)

        resource_provider: Dict[str, str] = {}
        for phase in phases:
            for res in self._provides.get(phase, []):
                resource_provider[res] = phase

        lines = ["Phase 依赖图:"]
        for phase in phases:
            provides = self._provides.get(phase, [])
            requires = self._requires.get(phase, [])
            resolved = [f"{r}(→{resource_provider.get(r, '?')})" for r in requires]
            lines.append(
                f"  {phase:<22} provides={provides[:3]}..."
            )
            if resolved:
                lines.append(f"  {'':22} requires={resolved[:3]}...")

        return "\n".join(lines)


# ── 全局单例 ──

_topo_instance: PhaseTopology = None


def get_phase_topo() -> PhaseTopology:
    global _topo_instance
    if _topo_instance is None:
        _topo_instance = PhaseTopology()
    return _topo_instance


def compute_phase_order(phases: List[str] = None) -> List[str]:
    """便捷入口: 计算自适应 Phase 顺序"""
    return get_phase_topo().compute_order(phases)


__all__ = [
    "PhaseTopology",
    "get_phase_topo",
    "compute_phase_order",
    "PHASE_PROVIDES",
    "PHASE_REQUIRES",
    "DEFAULT_ORDER",
]
