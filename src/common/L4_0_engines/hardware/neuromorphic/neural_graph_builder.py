# -*- coding: utf-8 -*-
"""CNP 阶段0：神经数据流图 IR 构建器（配置驱动，零硬编码）

职责：
    从现有全脑配置中抽取神经原语与连接关系，装配成
    `NeuralDataflowGraph`（硬件可映射 IR），供 FPGA/模拟/存算一体等后端消费。

数据来源（全部为既有配置，不新增/不改写）：
    configs/model/brain_regions/_index.yaml          脑区分片、融合点、反馈回路
    configs/model/brain_regions/*.yaml               各脑区组件 + wiring(input_sources/output_targets)
    configs/services/training/brain_trainable_components.yaml    可训练组件（含 LIF/STDP/Spiking/Liquid 原语 kwargs）
    configs/model/sensory/spike_encoding.yaml        感觉脉冲编码器（按模态的 dim/steps/threshold/decay）

命名口径（如实标注）：
    脑区存在两套词表且无权威映射——
      A) brain_regions 分片键（language/vision/memory/...，29 个）
      B) 可训练组件的 brain_region（sensory_input/neuron_foundation/...，16 个「系统」名）
    构建器保留两者，在 regions/节点 source 中记录 provenance，不臆造跨词表映射。

输出图结构：
    region::<名>      脑区锚点（A 词表为分片键；B 词表为系统名，存在时复用）
    prim::<组件名>    可训练神经原语节点
    spike::<模态>     感觉脉冲编码器节点
    边：data_flow（脑区间 wiring）/ feedback（反馈回路）/ membership（区域-原语归属）
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import yaml

from common.L3_0_base import BaseModule
from common.L4_0_engines.hardware.neuromorphic.neural_graph_ir import (
    EDGE_DATA_FLOW,
    EDGE_FEEDBACK,
    NODE_ADAPTIVE_LIF,
    NODE_LIF,
    NODE_LIQUID,
    NODE_REGION,
    NODE_SPIKE_ENCODER,
    NODE_SPIKING_MODEL,
    NODE_STDP,
    NeuralDataflowGraph,
    NeuralNode,
)

# 类名关键词 → 神经原语节点类型（按序匹配，先匹配者胜）
# 说明：仅依据 class_name 关键词分类（逻辑规则，非配置数据）；未命中即非原语。
PRIMITIVE_CLASS_RULES = (
    ("adaptivelif", NODE_ADAPTIVE_LIF),
    ("adaptive_lif", NODE_ADAPTIVE_LIF),
    ("spiketrain", NODE_SPIKE_ENCODER),
    ("spike_train", NODE_SPIKE_ENCODER),
    ("spiking", NODE_SPIKING_MODEL),
    ("stdp", NODE_STDP),
    ("liquid", NODE_LIQUID),
    ("lif", NODE_LIF),
)

REGION_PREFIX = "region::"
PRIMITIVE_PREFIX = "prim::"
SPIKE_PREFIX = "spike::"


PROJECT_ROOT_SIGNATURES = (
    os.path.join("configs", "brain_regions"),
    os.path.join("configs", "brain_trainable_components.yaml"),
)


def _is_project_root(path: str) -> bool:
    """工程根签名：同时具备脑区分片目录与可训练组件清单（避免误停在含零散 configs/ 的目录）。"""
    return all(os.path.exists(os.path.join(path, sig))
               for sig in PROJECT_ROOT_SIGNATURES)


def _find_project_root(start: Optional[str] = None) -> str:
    """向上查找具备工程根签名的目录；找不到则回退到按已知层数上溯。"""
    cur = os.path.abspath(start or os.path.dirname(__file__))
    for _ in range(12):
        if _is_project_root(cur):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return os.path.abspath(os.path.join(os.path.dirname(__file__), *([os.pardir] * 6)))


def classify_primitive(class_name: str) -> Optional[str]:
    """依据类名关键词判定神经原语类型；非原语返回 None。"""
    if not class_name:
        return None
    key = str(class_name).lower().replace("-", "_")
    for token, kind in PRIMITIVE_CLASS_RULES:
        if token in key:
            return kind
    return None


class NeuralGraphBuilder(BaseModule):
    """配置驱动的全脑神经数据流图 IR 构建器。"""

    def __init__(self, config_root: Optional[str] = None,
                 brain_regions_dir: Optional[str] = None,
                 trainable_components_path: Optional[str] = None,
                 spike_encoding_path: Optional[str] = None,
                 name: str = None, config: Dict[str, Any] = None):
        super().__init__(name=name or "neural_graph_builder", config=config)
        root = os.path.abspath(config_root) if config_root else _find_project_root()
        self.config_root = root
        self.brain_regions_dir = brain_regions_dir or os.path.join(
            root, "configs", "brain_regions")
        self.trainable_components_path = trainable_components_path or os.path.join(
            root, "configs", "brain_trainable_components.yaml")
        self.spike_encoding_path = spike_encoding_path or os.path.join(
            root, "configs", "sensory", "spike_encoding.yaml")
        self._output_target_map: Dict[str, str] = {}
        self._index: Dict[str, Any] = {}
        self._warnings: List[str] = []

    # ── 基础 IO ──
    def _load_yaml(self, path: str) -> Dict[str, Any]:
        if not os.path.isfile(path):
            self._warnings.append(f"配置缺失: {path}")
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            return data if isinstance(data, dict) else {}
        except Exception as e:  # noqa: BLE001 — L8
            self._warnings.append(f"读取失败 {path}: {e}")
            return {}

    @staticmethod
    def _region_id(name: str) -> str:
        return f"{REGION_PREFIX}{name}"

    def _ensure_region_node(self, graph: NeuralDataflowGraph, name: str,
                            provenance: str, **meta: Any) -> str:
        rid = self._region_id(name)
        if rid not in graph.nodes:
            graph.add_node(NeuralNode(
                node_id=rid, kind=NODE_REGION, brain_region=name,
                params={"provenance": provenance},
                source={"provenance": provenance},
            ))
        graph.ensure_region(name, provenance=provenance, **meta)
        return rid

    # ── 主流程 ──
    def build(self, graph_id: str = "whole_brain") -> NeuralDataflowGraph:
        self._output_target_map = {}
        self._warnings = []
        self._index = self._load_yaml(
            os.path.join(self.brain_regions_dir, "_index.yaml"))
        graph = NeuralDataflowGraph(graph_id=graph_id)
        for step in (self._add_region_nodes, self._add_region_edges,
                     self._add_spike_encoders, self._add_trainable_primitives,
                     self._add_membership_edges, self._add_feedback_edges):
            try:
                step(graph)
            except Exception as e:  # noqa: BLE001 — 单步失败不阻断整图（L8）
                self._warnings.append(f"{step.__name__} 失败: {e}")
        self._finalize_metadata(graph)
        return graph

    # ── 1) 脑区锚点（brain_regions 分片） ──
    def _add_region_nodes(self, graph: NeuralDataflowGraph) -> None:
        shard_map = self._index.get("shard_map", {}) or {}
        for region_name, filename in shard_map.items():
            cfg = self._load_yaml(os.path.join(self.brain_regions_dir, str(filename)))
            comp = cfg.get("component", {}) or {}
            wiring = cfg.get("wiring", {}) or {}
            outs = list(wiring.get("output_targets", []) or [])
            ins = list(wiring.get("input_sources", []) or [])
            node = NeuralNode(
                node_id=self._region_id(region_name), kind=NODE_REGION,
                brain_region=region_name,
                params={
                    "module_id": comp.get("module_id"),
                    "python_path": comp.get("python_path"),
                    "class_name": comp.get("class_name"),
                    "trainable": comp.get("trainable"),
                    "device_hint": wiring.get("device_hint"),
                },
                source={"provenance": "brain_regions",
                        "config": f"brain_regions/{filename}"},
            )
            graph.add_node(node)
            graph.ensure_region(
                region_name, provenance="brain_regions", config=str(filename),
                module_id=comp.get("module_id"), class_name=comp.get("class_name"),
                device_hint=wiring.get("device_hint"),
                input_sources=ins, output_targets=outs,
            )
            for target in outs:
                self._output_target_map[str(target)] = region_name

    # ── 2) 脑区间数据流（wiring 解析） ──
    def _add_region_edges(self, graph: NeuralDataflowGraph) -> None:
        for region_name, info in graph.regions.items():
            if info.get("provenance") != "brain_regions":
                continue
            externals: List[str] = []
            for src in info.get("input_sources", []) or []:
                producer = self._output_target_map.get(str(src))
                if producer and producer != region_name:
                    graph.connect(self._region_id(producer), self._region_id(region_name),
                                  edge_type=EDGE_DATA_FLOW, params={"via": str(src)})
                elif producer == region_name:
                    pass
                else:
                    externals.append(str(src))
            if externals:
                info["external_inputs"] = externals

    # ── 3) 感觉脉冲编码器（spike_encoding.yaml） ──
    def _add_spike_encoders(self, graph: NeuralDataflowGraph) -> None:
        cfg = self._load_yaml(self.spike_encoding_path)
        enc = cfg.get("spike_encoding", {}) or {}
        for modality, params in enc.items():
            if str(modality) == "global" or not isinstance(params, dict):
                continue
            graph.add_node(NeuralNode(
                node_id=f"{SPIKE_PREFIX}{modality}", kind=NODE_SPIKE_ENCODER,
                brain_region=str(modality), params=dict(params),
                source={"provenance": "spike_encoding",
                        "config": "sensory/spike_encoding.yaml"},
            ))
            self._ensure_region_node(graph, str(modality), "spike_encoding")
        if isinstance(enc.get("global"), dict):
            graph.metadata["spike_global"] = dict(enc["global"])

    # ── 4) 可训练神经原语（brain_trainable_components.yaml） ──
    def _add_trainable_primitives(self, graph: NeuralDataflowGraph) -> None:
        cfg = self._load_yaml(self.trainable_components_path)
        components = cfg.get("components", {}) or {}
        skipped = 0
        for comp_name, spec in components.items():
            if not isinstance(spec, dict):
                skipped += 1
                continue
            if spec.get("enabled") is False:
                skipped += 1
                continue
            kind = classify_primitive(spec.get("class_name", ""))
            if kind is None:
                skipped += 1
                continue
            region = str(spec.get("brain_region", "") or "")
            graph.add_node(NeuralNode(
                node_id=f"{PRIMITIVE_PREFIX}{comp_name}", kind=kind,
                brain_region=region, params=dict(spec.get("kwargs", {}) or {}),
                source={"provenance": "trainable_components",
                        "config": "brain_trainable_components.yaml",
                        "class_path": spec.get("class_path"),
                        "class_name": spec.get("class_name")},
            ))
            if region:
                self._ensure_region_node(graph, region, "trainable_components")
        graph.metadata["components_total"] = len(components)
        graph.metadata["components_skipped"] = skipped

    # ── 5) 区域-原语归属边 ──
    def _add_membership_edges(self, graph: NeuralDataflowGraph) -> None:
        for node in list(graph.nodes.values()):
            if not node.brain_region or node.kind == NODE_REGION:
                continue
            rid = self._region_id(node.brain_region)
            if rid in graph.nodes:
                graph.connect(rid, node.node_id, edge_type=EDGE_DATA_FLOW,
                              params={"relation": "membership"})

    # ── 6) 反馈回路（_index.yaml feedback_loops） ──
    def _add_feedback_edges(self, graph: NeuralDataflowGraph) -> None:
        loops = (self._index.get("wiring", {}) or {}).get("feedback_loops", []) or []
        for loop in loops:
            seq = [p.strip() for p in str(loop).split("->") if p.strip()]
            for a, b in zip(seq, seq[1:]):
                ra, rb = self._region_id(a), self._region_id(b)
                if ra in graph.nodes and rb in graph.nodes:
                    graph.connect(ra, rb, edge_type=EDGE_FEEDBACK,
                                  params={"loop": str(loop)})

    # ── 收尾元数据 ──
    def _finalize_metadata(self, graph: NeuralDataflowGraph) -> None:
        meta = self._index.get("_meta", {}) or {}
        wiring = self._index.get("wiring", {}) or {}
        vocab = sorted({info.get("provenance", "")
                        for info in graph.regions.values()})
        graph.metadata.update({
            "architecture": meta.get("architecture", "tiandao_whole_brain"),
            "source": ("brain_regions + brain_trainable_components + "
                       "sensory/spike_encoding"),
            "region_vocabularies": [v for v in vocab if v],
            "fusion_points": list(wiring.get("fusion_points", []) or []),
            "feedback_loops": list(wiring.get("feedback_loops", []) or []),
            "output_target_map_size": len(self._output_target_map),
        })
        if self._warnings:
            graph.metadata["build_warnings"] = list(self._warnings)
        graph.metadata["stats"] = graph.stats()


def build_whole_brain_graph(config_root: Optional[str] = None,
                            graph_id: str = "whole_brain") -> NeuralDataflowGraph:
    """便捷函数：装配全脑神经数据流图 IR。"""
    return NeuralGraphBuilder(config_root=config_root).build(graph_id=graph_id)


__all__ = ["NeuralGraphBuilder", "build_whole_brain_graph",
           "classify_primitive", "PRIMITIVE_CLASS_RULES",
           "REGION_PREFIX", "PRIMITIVE_PREFIX", "SPIKE_PREFIX"]
