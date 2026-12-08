# -*- coding: utf-8 -*-
"""DynamicTopologyPlugin — 液态神经元驱动动态拓扑插件

提升归位记录（2026-07-07，P2-1）：
  原位置: common.L2_0_tools.plugins.plugin.dynamic.topology
  新位置: common.L4_0_engines.plugins.dynamic.topology  (本文件)
  原因:   AlgorithmPlugin 子类是行为类，应在 L4 引擎层而非 L2 工具层
  原 L2 路径已替换为薄壳重导出，向后兼容旧 import。
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
import os
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from common.L4_0_engines.plugins.strip.rcnn.plugin import (
    AlgorithmPlugin, PluginContext)
_logger = logging.getLogger(__name__)
try:
    from common.L4_0_engines.research.liquid import DynamicCouplingController, CouplingSnapshot
except ImportError as e:
    _logger.debug("topology 执行失败: %s", e)
    DynamicCouplingController = None  # type: ignore
    CouplingSnapshot = None  # type: ignore

logger = logging.getLogger("Plugin.DynamicTopology")

DEFAULT_MODULES = [
    "vision", "language", "reasoning", "motor",
    "knowledge_graph", "world_model", "attention", "memory",
]
WEIGHT_FILE = path_canon.canonicalize("data/weights/plugins/dynamic_topology.npz")
STATS_WINDOW = 50


class DynamicTopologyPlugin(AlgorithmPlugin):
    """液态神经元驱动动态拓扑插件

    在编排层预置调用点——执行实际模块前，调用此插件更新连接权重，
    后续模块根据权重决定是否传递数据。

    认知矩阵联动:
      - energy → 影响 τ (高能量→τ小→连接变化快; 低能量→τ大→连接稳定)
      - attention_vector → 作为输入 I, 决定哪些连接被增强
      - task_intent → 从 extras 获取, 引导特定连接模式 (如"翻译"→增强语言-知识图谱)

    性能:
      - 每个连接仅需一阶欧拉离散，数百连接微秒级开销
      - LTC 具有稳定吸引子，强度自动收敛到 0~1 区间
    """

    plugin_id = "topology.dynamic_liquid"
    phase = "perceive"
    priority = 1
    max_memory_mb = 64
    standalone = False

    def __init__(self):
        super().__init__()
        self._controller: Optional[DynamicCouplingController] = None
        self._module_names: List[str] = []
        self._preset_connections: List[Tuple[str, str]] = []
        self._snapshots: List[CouplingSnapshot] = []
        self._initialized = False
        self._total_steps = 0

    def initialize(self, config: dict = None) -> bool:
        cfg = config or {}
        max_connections = cfg.get("max_connections", 128)
        dt = cfg.get("dt", 0.1)
        self._module_names = cfg.get("module_names", DEFAULT_MODULES)
        self._preset_connections = [
            tuple(c) for c in cfg.get("preset_connections", [])
        ]

        self._controller = DynamicCouplingController(
            max_connections=max_connections, dt=dt)

        for src, dst in self._preset_connections:
            self._controller.ensure_connection(src, dst)

        if os.path.exists(WEIGHT_FILE):
            try:
                self._controller.load_weights(WEIGHT_FILE)
                logger.info("加载持久化拓扑权重: %s", WEIGHT_FILE)
            except Exception as e:
                logger.warning("加载拓扑权重失败: %s", e)

        self._initialized = True
        logger.info("动态拓扑插件初始化完成: max_conn=%d modules=%d presets=%d",
                     max_connections, len(self._module_names),
                     len(self._preset_connections))
        return True

    def execute(self, input_data: dict, context: PluginContext) -> dict:
        """每步执行——更新所有液态耦合强度

        Args:
            input_data: {"attention_vector": {module: weight}, "task_intent": str}
            context: PluginContext (energy, attention, extras)

        Returns:
            {"coupling": {(src, dst): strength}, "stats": {...}}
        """
        if not self._initialized:
            self.initialize()

        self._total_steps += 1

        energy = float(getattr(context, "energy", 0.5))
        attention_vector = self._resolve_attention(input_data, context)
        task_bias = self._resolve_task_bias(input_data, context)

        coupling = self._controller.step_all(
            energy=energy,
            attention_vector=attention_vector,
            task_bias=task_bias,
        )

        if context.extras is not None:
            context.extras["_dynamic_coupling"] = coupling

        self._record_snapshot()

        active_routes = [
            (s, d, round(v, 3))
            for (s, d), v in coupling.items()
            if v > 0.1
        ]
        active_routes.sort(key=lambda x: -x[2])

        stats = self._controller.get_stats()
        coupling_matrix = self._controller.get_coupling_matrix(
            self._module_names) if self._module_names else np.zeros((0, 0))

        return {
            "status": "ok",
            "coupling": coupling,
            "coupling_matrix": coupling_matrix.tolist(),
            "active_routes": active_routes,
            "stats": stats,
        }

    def _resolve_attention(self, input_data: dict,
                            context: PluginContext) -> Dict[str, float]:
        att = getattr(context, "attention", 0.5)
        extras = getattr(context, "extras", {}) or {}
        att_vec = extras.get("attention_vector", {})

        if not att_vec and isinstance(input_data, dict):
            att_vec = input_data.get("attention_vector", {})

        if not att_vec:
            n = len(self._module_names)
            if n > 0:
                value = float(att) / max(n, 1)
                att_vec = {m: value for m in self._module_names}

        return att_vec

    def _resolve_task_bias(self, input_data: dict,
                            context: PluginContext) -> Dict[str, float]:
        extras = getattr(context, "extras", {}) or {}
        task_intent = ""
        if isinstance(input_data, dict):
            task_intent = input_data.get("task_intent", "")
        if not task_intent:
            task_intent = extras.get("task_intent", "")

        task_patterns = {
            "image_caption": {"vision_language": 0.4, "vision_world_model": 0.2},
            "translation": {"language_knowledge_graph": 0.3, "language_reasoning": 0.2},
            "object_grasp": {"vision_motor": 0.4, "vision_world_model": 0.3},
            "reasoning": {"reasoning_knowledge_graph": 0.3, "reasoning_memory": 0.2},
            "memory_recall": {"memory_knowledge_graph": 0.3, "attention_memory": 0.3},
        }

        for pattern_name, biases in task_patterns.items():
            if pattern_name in task_intent.lower():
                return biases

        extras_bias = extras.get("task_bias", {})
        if extras_bias:
            return extras_bias

        return {}

    def _record_snapshot(self):
        snapshot = self._controller.save_snapshot()
        self._snapshots.append(snapshot)
        if len(self._snapshots) > STATS_WINDOW:
            self._snapshots.pop(0)

    def on_learn(self, input_data: dict, context: PluginContext):
        """学习阶段——可选STDP权重微调"""
        coupling = self._controller.get_coupling_map()
        active = sum(1 for v in coupling.values() if v > 0.3)
        total = len(coupling)
        if total > 0:
            ratio = active / total
            logger.debug("拓扑学习: active=%d/%d ratio=%.2f", active, total, ratio)

    def on_post_action(self, input_data: dict, context: PluginContext):
        """后处理——持久化权重"""
        if self._total_steps % 500 == 0:
            self.save_weights()

    def health_check(self) -> bool:
        return self._initialized and self._controller is not None

    def get_routing_decision(self, src: str, dst: str,
                              threshold: float = 0.3) -> bool:
        """判断两个模块间是否应路由数据"""
        if not self._controller:
            return False
        key = (src, dst)
        coupling = self._controller.get_coupling_map()
        return coupling.get(key, 0.0) >= threshold

    def get_active_connections(self, threshold: float = 0.1
                                ) -> Dict[Tuple[str, str], float]:
        """获取所有活跃连接"""
        if not self._controller:
            return {}
        coupling = self._controller.get_coupling_map()
        return {k: v for k, v in coupling.items() if v >= threshold}

    def get_topology_stats(self) -> Dict[str, Any]:
        if not self._controller:
            return {"status": "not_initialized"}
        base = self._controller.get_stats()
        base["total_steps"] = self._total_steps
        if self._snapshots:
            recent = self._snapshots[-10:]
            trend = sum(1 for i in range(1, len(recent))
                         if recent[i].active_count > recent[i - 1].active_count)
            base["trend"] = "growing" if trend > len(recent) // 2 else (
                "shrinking" if trend < len(recent) // 3 else "stable")
            base["recent_mean"] = round(
                float(np.mean([s.mean_strength for s in recent])), 4)
        return base

    def save_weights(self, path: str = None):
        if self._controller:
            target = path or WEIGHT_FILE
            os.makedirs(os.path.dirname(target), exist_ok=True)
            self._controller.save_weights(target)
            logger.info("拓扑权重已保存: %s", target)

    def load_weights(self, path: str = None):
        if self._controller:
            target = path or WEIGHT_FILE
            if os.path.exists(target):
                self._controller.load_weights(target)

    def reset(self):
        if self._controller:
            self._controller.reset()
        self._snapshots.clear()
        self._total_steps = 0


__all__ = ["DynamicTopologyPlugin"]

