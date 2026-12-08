# -*- coding: utf-8 -*-
"""
BaseFeature - 功能装配基类

由多个组件按拓扑结构组装而成的功能单元，负责协调组件执行。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..module.module import BaseModule
from .base_component import BaseComponent
from .topology import FeatureTopology, TopologyType


class BaseFeature(BaseModule):
    def __init__(self, name: str = None, config: Dict[str, Any] = None):
        super().__init__(name, config)
        self._components: Dict[str, BaseComponent] = {}
        self._topology: Optional[FeatureTopology] = None
        self._execution_order: List[str] = []

    @property
    def components(self) -> Dict[str, BaseComponent]:
        return dict(self._components)

    @property
    def topology(self) -> Optional[FeatureTopology]:
        return self._topology

    def register_component(self, name: str,
                           component: BaseComponent) -> None:
        if name in self._components:
            raise ValueError(f"组件已注册: {name}")
        self._components[name] = component

    def get_component(self, name: str) -> Optional[BaseComponent]:
        return self._components.get(name)

    def set_topology(self, topology: FeatureTopology) -> None:
        self._topology = topology
        if topology.topology_type == TopologyType.graph:
            self._execution_order = topology.topological_sort()
        else:
            self._execution_order = [node.name for node in topology.nodes]
        self._wire_components()

    def _wire_components(self) -> None:
        if self._topology is None:
            return
        for edge in self._topology.edges:
            source = self._components.get(edge.source)
            target = self._components.get(edge.target)
            if source and target:
                source.wire(target, edge.source_output, edge.target_input)

    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if not self._initialized:
            self.initialize()
        if self._topology is None:
            raise ValueError("未设置拓扑结构")

        results: Dict[str, Dict[str, Any]] = {}
        intermediate: Dict[str, Any] = dict(inputs)

        for node_name in self._execution_order:
            component = self._components.get(node_name)
            if component is None:
                continue

            node = self._topology.get_node(node_name)
            node_inputs = self._collect_node_inputs(
                node_name, node, intermediate, results
            )
            node_outputs = component.step(node_inputs)
            results[node_name] = node_outputs
            intermediate.update(node_outputs)

        return self._collect_output(intermediate, results)

    def _collect_node_inputs(
        self,
        node_name: str,
        node,
        intermediate: Dict[str, Any],
        results: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        if self._topology is None:
            return dict(intermediate)

        input_edges = self._topology.get_input_edges(node_name)
        if not input_edges:
            return dict(intermediate)

        node_inputs: Dict[str, Any] = {}
        for edge in input_edges:
            source_results = results.get(edge.source, {})
            value = source_results.get(
                edge.source_output, intermediate.get(edge.source_output)
            )
            node_inputs[edge.target_input] = value

        return node_inputs

    def _collect_output(
        self,
        intermediate: Dict[str, Any],
        results: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        if self._topology is None or self._topology.output_node is None:
            return dict(intermediate)

        output_name = self._topology.output_node
        output_results = results.get(output_name, {})
        if output_results:
            return output_results

        return dict(intermediate)

    def get_all_params(self) -> Dict[str, Dict[str, Any]]:
        all_params: Dict[str, Dict[str, Any]] = {}
        for name, component in self._components.items():
            all_params[name] = component.get_trainable_params()
        return all_params

    def set_all_params(self, params: Dict[str, Dict[str, Any]]) -> None:
        for name, component_params in params.items():
            component = self._components.get(name)
            if component:
                component.set_trainable_params(component_params)

    def train(self) -> None:
        self._train()
        for component in self._components.values():
            if hasattr(component, 'train'):
                component.train()

    def _train(self) -> None:
        pass

    def _initialize(self) -> None:
        for component in self._components.values():
            if not component.is_initialized():
                component.initialize()

    def _shutdown(self) -> None:
        for component in self._components.values():
            component.shutdown()

    def _reset(self) -> None:
        for component in self._components.values():
            component.reset()
