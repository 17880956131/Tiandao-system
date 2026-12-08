# -*- coding: utf-8 -*-
"""CNP 阶段0：全脑神经原语 → 硬件可映射的神经数据流图 IR

设计动机（CNP 中央神经处理器路线）：
    现有全脑（17/22 脑区）在 CPU/XPU 上以 LIF + STDP 张量算子运行（P206 §3.2）。
    要下沉到神经形态硬件，必须先有一层与执行后端解耦的中间表示：显式刻画
    「神经元节点（阈值/衰减/步数）+ 突触边（权重形状）+ 脑区连接图」，
    从而可被 FPGA / 模拟 / 存算一体 / 参考芯片等后端消费（均不依赖 torch）。

形状约定（向下兼容 compute 侧 ComputationGraph）：
    - 节点：{id, type, params}
    - 边  ：{from, to, type}
本模块为纯数据结构，无 torch 依赖，可 JSON 序列化（供离线编译 / 硬件镜像）。

节点类型（kind）：
    region          脑区锚点（承载 wiring，是信号流的枢纽）
    lif             LIF 神经元（input_dim/threshold/decay/reset_value）
    adaptive_lif    自适应阈值 LIF
    spike_encoder   脉冲编码器（dim/steps/threshold/decay/firing_mode）
    stdp            STDP 学习规则（tau_pre/tau_post/a_plus/a_minus）
    spiking_model   脉冲网络模型（SpikingCNN/RNN 等）
    liquid          液态神经元系统
    module          普通可训练模块（CNP 上归控制核，非神经瓦片）
边类型（edge_type）：
    synapse         突触连接（跨神经元的权重通路）
    data_flow       脑区/信号数据流
    feedback        反馈回路
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from typing import Any, Dict, List, Optional

from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)

# ── 节点类型常量 ──
NODE_REGION = "region"
NODE_LIF = "lif"
NODE_ADAPTIVE_LIF = "adaptive_lif"
NODE_SPIKE_ENCODER = "spike_encoder"
NODE_STDP = "stdp"
NODE_SPIKING_MODEL = "spiking_model"
NODE_LIQUID = "liquid"
NODE_MODULE = "module"

# ── 边类型常量 ──
EDGE_SYNAPSE = "synapse"
EDGE_DATA_FLOW = "data_flow"
EDGE_FEEDBACK = "feedback"

# 神经原语节点类型集合（CNP 神经瓦片候选；其余归控制核）
PRIMITIVE_KINDS = (
    NODE_LIF,
    NODE_ADAPTIVE_LIF,
    NODE_SPIKE_ENCODER,
    NODE_STDP,
    NODE_SPIKING_MODEL,
    NODE_LIQUID,
)

# LIF 动力学参数字段（从 kwargs 中抽取，供硬件后端映射为胞体/电容/比较器）
LIF_PARAM_KEYS = (
    "input_dim",
    "num_neurons",
    "dim",
    "threshold",
    "decay",
    "reset_value",
    "steps",
    "tau",
    "tau_pre",
    "tau_post",
    "refractory_period",
    "firing_mode",
    "a_plus",
    "a_minus",
)


class NeuralNode(BaseModule):
    """神经数据流图节点（神经元 / 脑区 / 学习规则）。"""

    def __init__(self, node_id: str, kind: str = NODE_LIF,
                 brain_region: str = "", params: Optional[Dict[str, Any]] = None,
                 source: Optional[Dict[str, Any]] = None,
                 mappable: bool = True, name: str = None,
                 config: Dict[str, Any] = None):
        super().__init__(name=name or node_id, config=config)
        self.node_id = str(node_id)
        self.kind = str(kind)
        self.brain_region = str(brain_region or "")
        self.params: Dict[str, Any] = dict(params or {})
        self.source: Dict[str, Any] = dict(source or {})
        self.mappable = bool(mappable)

    @property
    def is_primitive(self) -> bool:
        return self.kind in PRIMITIVE_KINDS

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.node_id,
            "type": self.kind,
            "brain_region": self.brain_region,
            "params": copy.deepcopy(self.params),
            "source": copy.deepcopy(self.source),
            "mappable": self.mappable,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NeuralNode":
        return cls(
            node_id=data.get("id", data.get("node_id", "")),
            kind=data.get("type", data.get("kind", NODE_LIF)),
            brain_region=data.get("brain_region", ""),
            params=copy.deepcopy(data.get("params", {})),
            source=copy.deepcopy(data.get("source", {})),
            mappable=data.get("mappable", True),
        )


class SynapticEdge(BaseModule):
    """神经数据流图边（突触 / 数据流 / 反馈）。

    weight_shape 为「源输出维 × 目标输入维」的突触权重形状；配置层不可得时
    留空，并在 params 中标注 weight_shape_inferred=False（如实标注，不臆造）。
    """

    def __init__(self, src: str, dst: str, edge_type: str = EDGE_SYNAPSE,
                 weight_shape: Optional[List[int]] = None,
                 params: Optional[Dict[str, Any]] = None,
                 name: str = None, config: Dict[str, Any] = None):
        super().__init__(name=name or f"{src}->{dst}", config=config)
        self.src = str(src)
        self.dst = str(dst)
        self.edge_type = str(edge_type)
        self.weight_shape: List[int] = list(weight_shape or [])
        self.params: Dict[str, Any] = dict(params or {})

    def to_dict(self) -> Dict[str, Any]:
        return {
            "from": self.src,
            "to": self.dst,
            "type": self.edge_type,
            "weight_shape": list(self.weight_shape),
            "params": copy.deepcopy(self.params),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SynapticEdge":
        return cls(
            src=data.get("from", data.get("src", "")),
            dst=data.get("to", data.get("dst", "")),
            edge_type=data.get("type", EDGE_SYNAPSE),
            weight_shape=list(data.get("weight_shape", []) or []),
            params=copy.deepcopy(data.get("params", {})),
        )


class NeuralDataflowGraph(BaseModule):
    """全脑神经数据流图 —— 硬件可映射 IR（可 JSON 序列化）。"""

    VERSION = "1.0"

    def __init__(self, graph_id: str = "whole_brain",
                 metadata: Optional[Dict[str, Any]] = None,
                 name: str = None, config: Dict[str, Any] = None):
        super().__init__(name=name or graph_id, config=config)
        self.graph_id = str(graph_id)
        self.nodes: Dict[str, NeuralNode] = {}
        self.edges: List[SynapticEdge] = []
        self.regions: Dict[str, Dict[str, Any]] = {}
        self.metadata: Dict[str, Any] = dict(metadata or {})

    # ── 构建 ──
    def add_node(self, node: NeuralNode) -> str:
        self.nodes[node.node_id] = node
        return node.node_id

    def add_edge(self, edge: SynapticEdge) -> None:
        self.edges.append(edge)

    def connect(self, src: str, dst: str, edge_type: str = EDGE_SYNAPSE,
                weight_shape: Optional[List[int]] = None,
                params: Optional[Dict[str, Any]] = None) -> Optional[SynapticEdge]:
        if src not in self.nodes or dst not in self.nodes:
            return None
        edge = SynapticEdge(src, dst, edge_type, weight_shape, params)
        self.edges.append(edge)
        return edge

    def ensure_region(self, name: str, **info: Any) -> Dict[str, Any]:
        region = self.regions.setdefault(name, {})
        region.setdefault("nodes", [])
        region.update({k: v for k, v in info.items() if v is not None})
        return region

    def get_node(self, node_id: str) -> Optional[NeuralNode]:
        return self.nodes.get(node_id)

    def region_nodes(self, name: str) -> List[NeuralNode]:
        return [n for n in self.nodes.values() if n.brain_region == name]

    def neighbors(self, node_id: str, direction: str = "out") -> List[str]:
        if direction == "out":
            return [e.dst for e in self.edges if e.src == node_id]
        return [e.src for e in self.edges if e.dst == node_id]

    # ── 统计 / 校验 ──
    def stats(self) -> Dict[str, Any]:
        by_kind: Dict[str, int] = {}
        for n in self.nodes.values():
            by_kind[n.kind] = by_kind.get(n.kind, 0) + 1
        by_edge: Dict[str, int] = {}
        for e in self.edges:
            by_edge[e.edge_type] = by_edge.get(e.edge_type, 0) + 1
        return {
            "graph_id": self.graph_id,
            "version": self.VERSION,
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "region_count": len(self.regions),
            "primitive_count": sum(1 for n in self.nodes.values() if n.is_primitive),
            "mappable_count": sum(1 for n in self.nodes.values() if n.mappable),
            "nodes_by_kind": by_kind,
            "edges_by_type": by_edge,
        }

    def validate(self) -> Dict[str, Any]:
        errors: List[str] = []
        warnings: List[str] = []
        if not self.nodes:
            errors.append("图无任何节点")
        dangling = [e for e in self.edges
                    if e.src not in self.nodes or e.dst not in self.nodes]
        for e in dangling:
            errors.append(f"悬空边: {e.src} -> {e.dst}")
        connected = set()
        for e in self.edges:
            connected.add(e.src)
            connected.add(e.dst)
        orphans = [nid for nid in self.nodes if nid not in connected]
        if orphans:
            warnings.append(f"{len(orphans)} 个孤立节点（无任何连接）")
        primitives = [n for n in self.nodes.values() if n.is_primitive]
        if not primitives:
            warnings.append("无神经原语节点（无法映射神经瓦片）")
        return {
            "ok": not errors,
            "errors": errors,
            "warnings": warnings,
            "dangling_edges": len(dangling),
            "orphan_nodes": orphans,
        }

    # ── 序列化 ──
    def to_dict(self) -> Dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "version": self.VERSION,
            "metadata": copy.deepcopy(self.metadata),
            "regions": copy.deepcopy(self.regions),
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.edges],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NeuralDataflowGraph":
        graph = cls(
            graph_id=data.get("graph_id", "whole_brain"),
            metadata=copy.deepcopy(data.get("metadata", {})),
        )
        for nd in data.get("nodes", []) or []:
            graph.add_node(NeuralNode.from_dict(nd))
        for ed in data.get("edges", []) or []:
            graph.add_edge(SynapticEdge.from_dict(ed))
        graph.regions = copy.deepcopy(data.get("regions", {}) or {})
        return graph

    def fingerprint(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def summary(self) -> Dict[str, Any]:
        out = self.stats()
        out["fingerprint"] = self.fingerprint()
        out["metadata"] = copy.deepcopy(self.metadata)
        return out

    # ── 后端消费接口 ──
    def to_instructions(self) -> List[Dict[str, Any]]:
        """编译为后端可消费的指令序列（形状对齐 ArchitectureDecoder）。

        每条指令：{op, target, sources, params}。op 取节点 kind，
        sources 为入边源节点 id 列表（拓扑序由后端二次求解）。
        """
        incoming: Dict[str, List[str]] = {}
        for e in self.edges:
            incoming.setdefault(e.dst, []).append(e.src)
        instructions: List[Dict[str, Any]] = []
        for node in self.nodes.values():
            instructions.append({
                "op": node.kind,
                "target": node.node_id,
                "sources": sorted(set(incoming.get(node.node_id, []))),
                "params": copy.deepcopy(node.params),
            })
        return instructions

    def save(self, path: str) -> bool:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, ensure_ascii=False, indent=2, default=str)
            return True
        except Exception as e:  # noqa: BLE001 — L8
            self.logger.warning("IR 保存失败 %s: %s", path, e)
            return False

    @classmethod
    def load(cls, path: str) -> Optional["NeuralDataflowGraph"]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return cls.from_dict(json.load(f))
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("load 执行失败: %s", e)
            return None
