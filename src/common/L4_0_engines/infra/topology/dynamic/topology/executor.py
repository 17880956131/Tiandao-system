from __future__ import annotations
from common.L3_0_base import BaseModule

import copy
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from common.L1_0_definitions.config.dynamic.topology.config import (
    L1TopologyConfigLoader,
    DAGBuilder,
    TopoSorter
)
from common.L3_0_base.base.scheduler.scheduler import BaseScheduler as AdaptiveScheduler
from .nodes import (
    AdaptiveDecision,
    ConditionalRouter,
    NodeExecutor,
    ParallelGrouper,
)
from common.L4_0_engines.cognitive.context.shared_context import SharedContext
import logging
_logger = logging.getLogger(__name__)


__all__ = [
    "DAGBuilder",
    "TopoSorter",
    "AdaptiveDecision",
    "ConditionalRouter",
    "ParallelGrouper",
    "NodeExecutor",
    "AdaptiveScheduler",
    "DynamicTopologyExecutor",
]


def _resolve_train_topology_path() -> str:
    """P327 路由优先：优先从配置路由获取 train_topology 路径，失败回退旧路径（L8 降级）。"""
    try:
        import os
        from common.L3_0_base.config.config_router import get_config_path

        routed = get_config_path("train_topology", required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:
        _logger.warning("_resolve_train_topology_path 执行失败: %s", e)
    return "configs/services/training/train_topology.yaml"


# AdaptiveScheduler 已从 L3_0_base.base.scheduler.scheduler 导入


class DynamicTopologyExecutor(BaseModule):
    """
    动态自适应拓扑执行引擎主入口。

    使用方式：
        executor = DynamicTopologyExecutor()
        ctx = executor.build_context(text=text, vision=vision, hilbert=h, ...)
        result = executor.execute(ctx, extension_modules={...})
        combined_concepts = ctx.get_dict("combined_concepts", {})
    """

    def __init__(self, config_path: Optional[str] = None):
        if not config_path:
            config_path = _resolve_train_topology_path()
        self.loader = L1TopologyConfigLoader(config_path)
        self._raw_config: Optional[Dict] = None
        self._nodes: List[Dict] = []
        self._groups: Optional[List[List[str]]] = None
        self._dag: Optional[DAGBuilder] = None
        self._module_cache: Dict[str, Any] = {}
        self._ctx: Optional[SharedContext] = None
        self._router: Optional[ConditionalRouter] = None
        self._feedback: Optional["FeedbackCollector"] = None
        self._scheduler: Optional[FeedbackAdaptiveScheduler] = None
        self._step: int = 0
        self._initialized = False
        self._init_lock = threading.RLock()

    def _lazy_init(self) -> None:
        with self._init_lock:
            if self._initialized:
                return
            self._raw_config = self.loader.load()
            self._nodes = self._raw_config.get("nodes", [])

            for node in self._nodes:
                py_path, cls_name = self.loader.resolve_node_module(node)
                node["_python_path"] = py_path
                node["_class_name"] = cls_name

            self._dag = DAGBuilder(self._nodes).build()
            topo_levels = TopoSorter(self._dag).sort()
            self._groups = ParallelGrouper(self._dag, topo_levels).group()

            feedback_cfg = self._raw_config.get("feedback", {})
            persisted = self.loader.get_persisted_state()
            try:
                from common.L5_2_services.dynamic_topology.feedback import (
                    FeedbackCollector,
                    FeedbackAdaptiveScheduler,
                )
            except ImportError as e:
                _logger.debug("_lazy_init 执行失败: %s", e)
                FeedbackCollector = None
                FeedbackAdaptiveScheduler = None
            self._feedback = FeedbackCollector(feedback_cfg) if FeedbackCollector else None
            self._scheduler = FeedbackAdaptiveScheduler(feedback_cfg, persisted) if FeedbackAdaptiveScheduler else None

            self._initialized = True

    def build_context(
        self,
        text: Optional[str] = None,
        vision: Optional[torch.Tensor] = None,
        hilbert: Optional[Any] = None,
        model_hidden: Optional[torch.Tensor] = None,
        combined_concepts: Optional[Dict[str, float]] = None,
        loss: float = 0.0,
        coherence: float = 0.0,
        entropy: float = 0.0,
        curiosity_signal: float = 0.3,
        novelty_score: float = 0.0,
        **kwargs,
    ) -> SharedContext:
        ctx = SharedContext()

        ctx.set_scalar("global_step", float(self._step))
        ctx.set_scalar("loss", loss)
        ctx.set_scalar("coherence", coherence)
        ctx.set_scalar("entropy", entropy)
        ctx.set_scalar("curiosity_signal", curiosity_signal)
        ctx.set_scalar("novelty_score", novelty_score)

        if text is not None:
            ctx.set_object("text", text)
        if vision is not None:
            ctx.set_tensor("vision_embedding", vision)
        if hilbert is not None:
            ctx.set_object("hilbert", hilbert)
        if model_hidden is not None:
            ctx.set_tensor("model_hidden", model_hidden)

        if combined_concepts:
            ctx.set_dict("combined_concepts", dict(combined_concepts))
        else:
            ctx.set_dict("combined_concepts", {})

        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                ctx.set_tensor(k, v)
            elif isinstance(v, (int, float)):
                ctx.set_scalar(k, float(v))
            elif isinstance(v, dict):
                ctx.set_dict(k, v)
            else:
                ctx.set_object(k, v)

        self._ctx = ctx
        return ctx

    def execute(
        self,
        ctx: SharedContext,
        extension_modules: Optional[Dict[str, Any]] = None,
        injection_callback: Optional[Callable[[SharedContext], None]] = None,
    ) -> Dict[str, Any]:
        self._lazy_init()
        self._step += 1
        ctx.set_scalar("global_step", float(self._step))

        ext = extension_modules or {}
        results: Dict[str, Any] = {"executed": [], "skipped": [], "failed": []}
        all_module_concepts: List[Dict[str, float]] = []

        self._router = ConditionalRouter(ctx)

        for name, inst in ext.items():
            self._module_cache[name] = inst

        node_id_to_node = {n["id"]: n for n in self._nodes}
        for group in (self._groups or []):
            for node_id in group:
                node = node_id_to_node.get(node_id)
                if node is None:
                    continue

                should_run, reason = self._router.should_execute(node)
                if not should_run:
                    results["skipped"].append({"node_id": node_id, "reason": reason})
                    continue

                contrib = 0.5
                if self._feedback and self._scheduler:
                    contrib = self._feedback.compute_contribution(node_id)
                    decision, _ = self._scheduler.decide(node_id, contrib)
                    if decision == AdaptiveDecision.SKIP:
                        results["skipped"].append(
                            {
                                "node_id": node_id,
                                "reason": f"自适应跳过 (contrib={contrib:.3f})",
                            }
                        )
                        continue

                success, msg = self._execute_node(node, ctx, ext)
                if success:
                    results["executed"].append(
                        {"node_id": node_id, "msg": msg, "contrib": contrib}
                    )
                    concepts = ctx.get_dict(f"{node_id}_concepts", {})
                    if concepts:
                        all_module_concepts.append(concepts)
                else:
                    results["failed"].append({"node_id": node_id, "reason": msg})

        ctx.set_object("all_module_concepts", all_module_concepts)

        if injection_callback:
            try:
                injection_callback(ctx)
            except Exception as e:
                results["injection_error"] = str(e)

        if self._feedback:
            self._feedback.snapshot(self._step, ctx)

        writeback_cfg = self._raw_config.get("_config_refs", {}).get("writeback", {})
        interval = writeback_cfg.get("interval", 100)
        if self._step % interval == 0 and self._scheduler:
            persist_data = self._scheduler.get_persist_data()
            persist_data["total_steps"] = self._step
            self.loader.write_persisted_state(persist_data)

        return results

    def _execute_node(
        self,
        node: Dict,
        ctx: SharedContext,
        extension_modules: Dict[str, Any],
    ) -> Tuple[bool, str]:
        node_id = node["id"]

        if node_id in extension_modules:
            module = extension_modules[node_id]
        else:
            executor = NodeExecutor(self._module_cache)
            module = executor._get_module(
                node.get("_python_path", ""),
                node.get("_class_name", ""),
                node,
            )

        if module is None:
            return False, f"模块不可用: {node_id}"

        inputs = self._resolve_inputs(node.get("inputs", []), ctx)
        node_spec = copy.deepcopy(node)
        node_spec["_python_path"] = node.get("_python_path", "")

        exec_instance = NodeExecutor(self._module_cache)
        success, msg = exec_instance.execute(node_spec, ctx, self._resolve_source)

        if success:
            combined = ctx.get_dict("combined_concepts", {})
            for inp in node.get("inputs", []):
                src = inp.get("source", "")
                if src.startswith("context."):
                    key = src[8:]
                    val = ctx.get(key)
                    if isinstance(val, dict):
                        for k2, v2 in val.items():
                            if isinstance(v2, (int, float)):
                                combined[f"{node_id}_{k2}"] = (
                                    combined.get(f"{node_id}_{k2}", 0.0) + float(v2)
                                )
            ctx.set_dict("combined_concepts", combined)

        return success, msg

    def _resolve_inputs(
        self, inputs_spec: List[Dict], ctx: SharedContext
    ) -> Dict[str, Any]:
        result = {}
        for spec in inputs_spec:
            name = spec.get("name", "")
            src = spec.get("source", "")
            value = self._resolve_source(src, name)
            if value is not None:
                result[name] = value
        return result

    def _resolve_source(self, source: str, fallback_name: str = "") -> Any:
        if source.startswith("context."):
            key = source[8:]
            return self._ctx.get(key) if self._ctx else None
        elif source.startswith("constant."):
            val_str = source[9:]
            try:
                return float(val_str)
            except ValueError as e:
                _logger.warning("_resolve_source 执行失败: %s", e)
                return val_str
        elif source == "constant.1.0":
            return 1.0
        return None

    def get_stats(self) -> Dict[str, Any]:
        self._lazy_init()
        return {
            "total_nodes": len(self._nodes),
            "total_groups": len(self._groups) if self._groups else 0,
            "group_structure": self._groups or [],
            "initialized": self._initialized,
        }
