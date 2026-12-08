from __future__ import annotations
from common.L3_0_base import BaseModule
from typing import Any, Dict, List, Optional

import numpy as np
import logging
_logger = logging.getLogger(__name__)


class ComputationGraph(BaseModule):
    def __init__(self):
        self.nodes: List[Dict[str, Any]] = []
        self.edges: List[Dict[str, Any]] = []
        self.params: Dict[str, Any] = {}

    def add_node(self, node_id: int, node_type: str, params: Dict) -> None:
        self.nodes.append({"id": node_id, "type": node_type, "params": params})

    def add_edge(self, from_id: int, to_id: int, edge_type: str = "data_flow") -> None:
        self.edges.append({"from": from_id, "to": to_id, "type": edge_type})


class ArchitectureDecoder(BaseModule):
    OP_MAP = {
        "input": "load",
        "conv2d": "conv2d",
        "dense": "dense",
        "flatten": "flatten",
        "output": "store",
        "relu": "relu",
        "softmax": "softmax",
    }

    def __init__(self, hal=None):
        self.hal = hal
        self.graph: Optional[ComputationGraph] = None

    def validate_architecture(self, gene_sequence: List[Dict]) -> bool:
        node_ids = set()
        edge_sources = set()
        edge_targets = set()

        for gene in gene_sequence:
            if 'type' in gene and 'id' in gene:
                node_ids.add(gene['id'])
            if 'from_layer' in gene:
                edge_sources.add(gene['from_layer'])
                edge_targets.add(gene['to_layer'])

        if edge_sources - node_ids or edge_targets - node_ids:
            return False
        if not any(g.get('type') == 'input' for g in gene_sequence if 'id' in g):
            return False
        if not any(g.get('type') == 'output' for g in gene_sequence if 'id' in g):
            return False
        return True

    def decode(self, gene_sequence: List[Dict]) -> ComputationGraph:
        graph = ComputationGraph()
        self.graph = graph

        for gene in gene_sequence:
            if 'type' in gene and 'id' in gene:
                graph.add_node(gene['id'], gene['type'],
                               gene.get('parameters', {}))
            elif 'from_layer' in gene:
                graph.add_edge(gene['from_layer'], gene['to_layer'],
                               gene.get('type', 'data_flow'))
            elif 'name' in gene and 'value' in gene:
                graph.params[gene['name']] = gene['value']

        return graph

    def decode_to_instructions(self, gene_sequence: List[Dict]) -> List[Dict]:
        graph = self.decode(gene_sequence)
        instructions: List[Dict] = []

        id_to_index: Dict[int, int] = {}
        node_by_id: Dict[int, Dict] = {
            n["id"]: n for n in graph.nodes
        }

        for edge in graph.edges:
            id_to_index.setdefault(edge["from"], len(id_to_index))
            id_to_index.setdefault(edge["to"], len(id_to_index))

        for nid, node in node_by_id.items():
            op = self.OP_MAP.get(node["type"], "load")
            sources = []
            for edge in graph.edges:
                if edge["to"] == nid:
                    sources.append(f"t{id_to_index.get(edge['from'], 0)}")

            instructions.append({
                "op": op,
                "target": f"t{id_to_index.get(nid, nid)}",
                "sources": sources,
                "params": node.get("params", {}),
            })

        return instructions

    def decode_and_evaluate(self, gene_sequence: List[Dict],
                            input_data: Optional[np.ndarray] = None) -> Dict[str, Any]:
        instructions = self.decode_to_instructions(gene_sequence)

        hal_result = {}
        if self.hal is not None:
            try:
                hal_result = self.hal.execute_instruction_sequence(
                    instructions, input_data)
            except Exception as e:
                _logger.warning("decode_and_evaluate 执行失败: %s", e)

        return {
            "gene_sequence": gene_sequence,
            "instructions": instructions,
            "instruction_count": len(instructions),
            "computation_graph": self.graph,
            "hal_result": hal_result,
        }
