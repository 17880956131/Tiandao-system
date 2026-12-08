from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.infra.dynamic_topology_types import AdaptiveDecision

import importlib
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import torch

from common.L4_0_engines.cognitive.context.shared_context import SharedContext
import logging
_logger = logging.getLogger(__name__)


class ConditionalRouter(BaseModule):
    """根据条件过滤节点。"""

    def __init__(self, ctx: SharedContext):
        self.ctx = ctx

    def should_execute(self, node: Dict) -> Tuple[bool, str]:
        conditions = node.get("conditions", [])
        if not conditions:
            return True, "无条件"

        for cond in conditions:
            cond_type = cond.get("type", "")
            threshold = cond.get("threshold", 0)
            divisor = cond.get("divisor", 1)
            remainder = cond.get("remainder", 0)

            if cond_type == "if_dopamine_above":
                val = self.ctx.get_scalar("dopamine_level")
                if val < threshold:
                    return False, f"dopamine={val:.3f} < {threshold}，跳过"

            elif cond_type == "if_curiosity_below":
                val = self.ctx.get_scalar("curiosity_signal", 0.5)
                if val >= threshold:
                    return False, f"curiosity={val:.3f} >= {threshold}，跳过"

            elif cond_type == "if_bg_value_above":
                val = self.ctx.get_scalar("bg_value")
                if val < threshold:
                    return False, f"bg_value={val:.3f} < {threshold}，跳过"

            elif cond_type == "if_coherence_below":
                val = self.ctx.get_scalar("coherence")
                if val >= threshold:
                    return False, f"coherence={val:.3f} >= {threshold}，跳过"

            elif cond_type == "if_step_mod":
                step = int(self.ctx.get_scalar("global_step", 0))
                if step % divisor != remainder:
                    return False, f"step={step} % {divisor} != {remainder}，跳过"

        return True, "条件满足"


class ParallelGrouper(BaseModule):
    """将拓扑分层进一步细分为并行组。"""

    def __init__(self, dag: Any, topo_levels: List[List[str]]):
        self.dag = dag
        self.topo_levels = topo_levels

    def group(self) -> List[List[str]]:
        result: List[List[str]] = []

        for level in self.topo_levels:
            if not level:
                continue
            sub_groups = self._partition_by_dependency(level)
            for sg in sub_groups:
                if sg:
                    result.append(sg)

        return result

    def _partition_by_dependency(self, nodes: List[str]) -> List[List[str]]:
        remaining = set(nodes)
        groups: List[List[str]] = []

        while remaining:
            ready = [n for n in remaining if self._all_deps_done(n, remaining)]
            if not ready:
                ready = [next(iter(remaining))]

            groups.append(ready)
            remaining -= set(ready)

        return groups

    def _all_deps_done(self, node_id: str, remaining: Set[str]) -> bool:
        deps = self.dag.graph.get(node_id, set())
        return all(dep not in remaining for dep in deps)


class NodeExecutor(BaseModule):
    """执行单个拓扑节点。"""

    def __init__(self, module_cache: Dict[str, Any]):
        self.module_cache = module_cache

    def execute(
        self,
        node: Dict,
        ctx: SharedContext,
        resolve_fn: Callable[[str, str], Any],
    ) -> Tuple[bool, str]:
        node_id = node["id"]

        inputs = {}
        for inp in node.get("inputs", []):
            src = inp.get("source", "")
            name = inp.get("name", "")
            optional = inp.get("optional", False)

            value = resolve_fn(src, name)
            if value is None and not optional:
                return False, f"缺少必需输入: {name} (source={src})"
            if value is not None:
                inputs[name] = value

        python_path = node.get("_python_path", "")
        class_name = node.get("_class_name", "")
        module = self._get_module(python_path, class_name, node)

        if module is None:
            return False, f"模块不可用: {python_path}"

        try:
            if hasattr(module, "forward"):
                outputs = module.forward(**inputs)
            elif callable(module):
                outputs = module(**inputs)
            else:
                outputs = None

            self._write_outputs(node.get("outputs", []), outputs, ctx)

            score = 0.5
            if hasattr(module, "get_self_score"):
                try:
                    score = float(module.get_self_score())
                except Exception as e:
                    _logger.warning("execute 执行失败: %s", e)
            ctx.set_module_score(node_id, score)

            return True, "成功"

        except TypeError as e:
            try:
                if isinstance(outputs, dict):
                    self._write_outputs(node.get("outputs", []), outputs, ctx)
                    return True, f"成功 (TypeError 降级: {e})"
            except Exception as e:
                _logger.warning("execute 执行失败: %s", e)
            return False, f"执行失败 (TypeError): {e}"
        except Exception as e:
            return False, f"执行失败: {e}"

    def _get_module(
        self, python_path: str, class_name: str, node: Dict
    ) -> Optional[Any]:
        cache_key = python_path or node["id"]

        if cache_key in self.module_cache:
            return self.module_cache[cache_key]

        if not python_path or python_path.startswith("common.L5_0_core.unknown"):
            return None

        try:
            parts = python_path.rsplit(".", 1)
            module_path, attr_name = parts[0], parts[1]
            mod = importlib.import_module(module_path)
            cls = getattr(mod, attr_name, None)
            if cls is None:
                cls = getattr(mod, class_name, None)
            if cls is not None:
                instance = cls()
                self.module_cache[cache_key] = instance
                return instance
        except Exception as e:
            _logger.warning("_get_module 执行失败: %s", e)

        return None

    def _write_outputs(
        self, outputs_spec: List[Dict], raw_output: Any, ctx: SharedContext
    ) -> None:
        if raw_output is None:
            return

        if isinstance(raw_output, dict):
            for spec in outputs_spec:
                key = spec.get("target", "")
                src_key = spec.get("name", "")
                if not key:
                    continue
                context_key = key.replace("context.", "")
                if src_key in raw_output:
                    ctx.set_object(context_key, raw_output[src_key])
                elif isinstance(raw_output, torch.Tensor):
                    ctx.set_tensor(context_key, raw_output)
                    break
            if not outputs_spec:
                return
            first_key = outputs_spec[0].get("target", "").replace("context.", "")
            ctx.set_object(first_key, raw_output)

        elif isinstance(raw_output, torch.Tensor):
            if outputs_spec:
                key = outputs_spec[0].get("target", "").replace("context.", "")
                ctx.set_tensor(key, raw_output)
            else:
                ctx.set_tensor("tensor_output", raw_output)

        elif isinstance(raw_output, (int, float)):
            if outputs_spec:
                key = outputs_spec[0].get("target", "").replace("context.", "")
                ctx.set_scalar(key, float(raw_output))
            else:
                ctx.set_scalar("scalar_output", float(raw_output))
