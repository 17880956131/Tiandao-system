from __future__ import annotations

import os
from pathlib import Path
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml


import logging
_logger = logging.getLogger(__name__)
def _resolve_train_topology_path() -> str:
    """P327 路由优先：优先从配置路由获取 train_topology 路径，失败回退旧路径（L8 降级）。"""
    try:
        from common.L3_0_base.config.config_router import get_config_path

        routed = get_config_path("train_topology", required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:
        _logger.debug("_resolve_train_topology_path 操作失败: %s", e)
    return "configs/services/training/train_topology.yaml"


class L1TopologyConfigLoader:
    """
    加载 train_topology.yaml，解析 _config_refs 跨文件引用，
    最终返回标准化的节点列表。
    """

    def __init__(self, config_path: Optional[str] = None):
        if not config_path:
            config_path = _resolve_train_topology_path()
        self.config_path = config_path
        self._raw: Optional[Dict] = None
        self._arch_cache: Dict[str, Any] = {}
        self._registry_cache: Dict[str, Any] = {}

    def load(self) -> Dict[str, Any]:
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(
                f"[DynamicTopologyExecutor] 配置文件不存在: {self.config_path}"
            )

        with open(self.config_path, "r", encoding="utf-8") as f:
            self._raw = yaml.safe_load(f)

        self._resolve_config_refs()
        return self._raw

    def _load_registry(self, path: str) -> Dict[str, Any]:
        """加载模块注册表：目录优先（glob [0-9]*.yaml），单文件回退（Phase 10-补丁17 切片）。"""
        p = Path(path)
        if p.is_dir():
            modules = []
            for f in sorted(p.rglob("[0-9]*.yaml")):
                with open(f, "r", encoding="utf-8") as fh:
                    d = yaml.safe_load(fh) or {}
                modules.extend(d.get("modules", []) or [])
            return {"modules": modules}
        if p.exists():
            with open(p, "r", encoding="utf-8") as fh:
                return yaml.safe_load(fh) or {}
        return {}

    def _resolve_config_refs(self) -> None:
        refs = self._raw.get("_config_refs", {})

        registry_source = refs.get("module_registry", {}).get(
            "source", "configs/module_registry"
        )
        self._registry_cache = self._load_registry(registry_source)

        arch_source = refs.get("architecture", {}).get(
            "source", "configs/model/layers/layer5_engines.yaml"
        )
        if os.path.exists(arch_source):
            with open(arch_source, "r", encoding="utf-8") as f:
                self._arch_cache = yaml.safe_load(f) or {}

    def get_module_info(self, registry_id: str) -> Optional[Dict[str, str]]:
        refs = self._raw.get("_config_refs", {})
        id_map = refs.get("module_registry", {}).get("id_map", {})
        module_id = id_map.get(registry_id, registry_id)

        modules = self._registry_cache.get("modules", {})
        info = None
        if isinstance(modules, dict):
            info = modules.get(module_id, {})
        elif isinstance(modules, list):
            for item in modules:
                if isinstance(item, dict) and module_id in item:
                    info = item[module_id]
                    break
        if info:
            return {
                "python_path": info.get("python_path", ""),
                "class_name": module_id.split(".")[-1],
            }

        layers = self._arch_cache.get("model", {}).get("layers", [])
        for layer in layers:
            for m in layer.get("modules", []):
                name = m.get("name", "")
                if name == registry_id or registry_id in name:
                    return {
                        "python_path": m.get("python_path", ""),
                        "class_name": m.get("class_name", name),
                    }
        return None

    def resolve_node_module(self, node: Dict) -> Tuple[str, str]:
        info = self.get_module_info(node.get("registry_id", ""))
        if info and info.get("python_path"):
            return info["python_path"], info.get("class_name", node["id"])

        registry_id = node.get("registry_id", node["id"])
        python_path = self._infer_python_path(registry_id)
        class_name = registry_id.split("_")
        class_name = "".join(p.title() for p in class_name)
        return python_path, class_name

    def _infer_python_path(self, registry_id: str) -> str:
        mapping = {
            "thalamus": "common.L4_1_models.neural.brain_core.Thalamus",
            "basal_ganglia": "common.L4_1_models.neural.brain_core.BasalGanglia",
            "dopamine": "common.L4_1_models.neural.brain_core.DopamineRewardSystem",
            "cerebellum": "common.L4_1_models.neural.brain_core.Cerebellum",
            "hippocampus": "common.L4_1_models.neural.brain_core.HippocampusConsolidator",
            "motor_cortex": "common.L4_1_models.neural.motor_cortex.MotorCortex",
            "dream_time_model": "common.L5_0_core.dream_time_model.DreamTimeModel",
            "jepa_encoder": "common.L4_1_models.cognitive.jepa.world_model.jepa_encoder.JepaEncoder",
            "universal_subspace": "common.L4_1_models.neural.universal_subspace.UniversalSubspace",
            "emotion_modulator": "common.L4_1_models.tts.emotion_modulator.EmotionModulator",
            "spiking_cnn": "common.L4_1_models.cognitive.spiking_cnn.SpikingCNN",
            "multimodal_integration": "common.L3_0_base.models_multimodal.multimodal_integration.MultimodalIntegration",
            "world_model_factory": "common.L4_1_models.cognitive.world_model_factory.WorldModelFactory",
            "deep_transformer": "common.L4_1_models.transformer.deep_transformer.DeepTransformerStack",
            "snn_processor": "common.L5_0_core.self_evolving_system._extension_modules.snn_processor",
        }
        return mapping.get(registry_id, f"common.L5_0_core.unknown.{registry_id}")

    def get_persisted_state(self) -> Dict[str, Any]:
        if self._raw:
            return self._raw.get("_persisted_state", {})
        return {}

    def write_persisted_state(self, state: Dict[str, Any]) -> None:
        if not self._raw:
            return
        self._raw["_persisted_state"] = state
        tmp_path = self.config_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self._raw, f, allow_unicode=True, default_flow_style=False)
        os.replace(tmp_path, self.config_path)


class DAGBuilder:
    """从节点 inputs 和 depends_on 自动构建有向无环图。"""

    def __init__(self, nodes: List[Dict]):
        self.nodes = {n["id"]: n for n in nodes}
        self.graph: Dict[str, Set[str]] = defaultdict(set)
        self.reverse: Dict[str, Set[str]] = defaultdict(set)

    def build(self) -> "DAGBuilder":
        for node_id, node in self.nodes.items():
            for dep in node.get("depends_on", []):
                if dep in self.nodes:
                    self.graph[node_id].add(dep)
                    self.reverse[dep].add(node_id)

            for inp in node.get("inputs", []):
                src = inp.get("source", "")
                if src.startswith("context."):
                    producer = self._find_producer(src[8:])
                    if producer and producer in self.nodes and producer != node_id:
                        self.graph[node_id].add(producer)
                        self.reverse[producer].add(node_id)

        self._check_cycles()
        return self

    def _find_producer(self, context_key: str) -> Optional[str]:
        target_ref = f"context.{context_key}"
        for node_id, node in self.nodes.items():
            for out in node.get("outputs", []):
                if out.get("target") == target_ref:
                    return node_id
        return None

    def _check_cycles(self) -> None:
        visited = set()
        rec_stack = set()

        def dfs(node_id: str) -> bool:
            visited.add(node_id)
            rec_stack.add(node_id)
            for dep in self.graph.get(node_id, []):
                if dep not in visited:
                    if dfs(dep):
                        return True
                elif dep in rec_stack:
                    raise RuntimeError(
                        f"[DAGBuilder] 循环依赖检测到: {node_id} → {dep}"
                    )
            rec_stack.remove(node_id)
            return False

        for node_id in self.nodes:
            if node_id not in visited:
                dfs(node_id)


class TopoSorter:
    """Kahn 拓扑排序，返回分层列表（同一层可并行）。"""

    def __init__(self, dag: DAGBuilder):
        self.dag = dag
        self.in_degree: Dict[str, int] = {}
        self._compute_in_degree()

    def _compute_in_degree(self) -> None:
        for node_id in self.dag.nodes:
            self.in_degree[node_id] = len(self.dag.graph.get(node_id, set()))

    def sort(self) -> List[List[str]]:
        result: List[List[str]] = []
        queue = deque()

        for node_id, degree in self.in_degree.items():
            if degree == 0:
                queue.append(node_id)

        while queue:
            level = []
            next_queue = deque()
            for _ in range(len(queue)):
                node_id = queue.popleft()
                if not self.dag.nodes[node_id].get("enabled", True):
                    continue
                level.append(node_id)

                for dependent in self.dag.reverse.get(node_id, []):
                    self.in_degree[dependent] -= 1
                    if self.in_degree[dependent] == 0:
                        next_queue.append(dependent)

            if level:
                result.append(level)
            queue = next_queue

        return result
