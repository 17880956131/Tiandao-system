import numpy as np
import networkx as nx
from typing import Dict, List, Tuple

from ._types import CausalRelation, CounterfactualResult
from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)


class CausalGraph(BaseModule):
    def __init__(self):
        self.graph = nx.DiGraph()
        self.relations: Dict[Tuple[str, str], CausalRelation] = {}
        self.nodes: List[str] = []
        self.edges: Dict[str, List[str]] = {}
        self.edge_weights: Dict[Tuple[str, str], float] = {}
        self.node_types: Dict[str, str] = {}
        self.adjacencies: Dict[str, List[str]] = {}
        self.created_at = None

    def add_relation(self, cause, effect, strength, confidence, mechanism):
        edge_key = (cause, effect)
        if edge_key in self.relations:
            relation = self.relations[edge_key]
            relation.strength = (relation.strength * relation.confidence +
                                 strength * confidence) / (relation.confidence + confidence)
            relation.confidence = min(1.0, relation.confidence + confidence * 0.1)
            relation.mechanism = f"{relation.mechanism}; {mechanism}"
        else:
            relation = CausalRelation(cause, effect, strength, confidence, mechanism)
            self.relations[edge_key] = relation
        self.graph.add_edge(cause, effect, strength=relation.strength,
                            confidence=relation.confidence, mechanism=relation.mechanism)

    def get_relations(self, node=None):
        if node:
            rels = []
            for succ in self.graph.successors(node):
                rels.append(self.relations.get((node, succ)))
            for pred in self.graph.predecessors(node):
                rels.append(self.relations.get((pred, node)))
            return [r for r in rels if r is not None]
        return list(self.relations.values())

    def get_path(self, source, target):
        try:
            return nx.shortest_path(self.graph, source, target)
        except nx.NetworkXNoPath as e:
            _logger.warning("get_path 执行失败: %s", e)
            return []

    def get_graph_statistics(self):
        return {
            'nodes': self.graph.number_of_nodes(),
            'edges': self.graph.number_of_edges(),
            'density': nx.density(self.graph),
            'relation_count': len(self.relations),
        }


class CausalDiscovery(BaseModule):
    def __init__(self):
        self.graph = CausalGraph()

    def discover_from_data(self, data):
        discovered = []
        variables = list(data.keys())
        for i, var1 in enumerate(variables):
            for j, var2 in enumerate(variables):
                if i != j:
                    correlation = np.corrcoef(data[var1], data[var2])[0, 1]
                    if abs(correlation) > 0.3:
                        strength = abs(correlation)
                        confidence = min(0.9, strength * 0.8 + 0.1)
                        mechanism = f"基于相关性分析(r={correlation:.3f})"
                        rel = CausalRelation(var1, var2, strength, confidence, mechanism)
                        self.graph.add_relation(var1, var2, strength, confidence, mechanism)
                        discovered.append(rel)
        return discovered

    def discover_from_observations(self, observations):
        discovered = []
        if len(observations) < 2:
            return discovered
        variables = set()
        for obs in observations:
            variables.update(obs.keys())
        for var1 in variables:
            for var2 in variables:
                if var1 == var2:
                    continue
                changes = []
                for i in range(1, len(observations)):
                    if var1 in observations[i] and var1 in observations[i-1]:
                        v1c = observations[i][var1] - observations[i-1][var1]
                        if abs(v1c) > 0.1:
                            if var2 in observations[i] and var2 in observations[i-1]:
                                v2c = observations[i][var2] - observations[i-1][var2]
                                if abs(v2c) > 0.1:
                                    changes.append((v1c, v2c))
                if changes:
                    consistent = sum(1 for c1, c2 in changes
                                     if (c1 > 0 and c2 > 0) or (c1 < 0 and c2 < 0))
                    consistency = consistent / len(changes)
                    if consistency > 0.7:
                        strength = consistency
                        confidence = min(0.9, consistency * 0.7 + 0.2)
                        mechanism = f"基于时间序列(一致性={consistency:.3f})"
                        rel = CausalRelation(var1, var2, strength, confidence, mechanism)
                        self.graph.add_relation(var1, var2, strength, confidence, mechanism)
                        discovered.append(rel)
        return discovered


class CounterfactualReasoner(BaseModule):
    def __init__(self, causal_graph):
        self.causal_graph = causal_graph

    def reason(self, factual, intervention):
        counterfactual = {**factual}
        for var, value in intervention.items():
            counterfactual[var] = value
        self._propagate_effects(counterfactual, intervention)
        difference = {}
        for key in set(factual.keys()) & set(counterfactual.keys()):
            if (isinstance(factual[key], (int, float))
                    and isinstance(counterfactual[key], (int, float))):
                difference[key] = counterfactual[key] - factual[key]
        confidence = self._calculate_confidence(factual, intervention)
        explanation = self._generate_explanation(factual, intervention, difference)
        return CounterfactualResult(
            factual=factual, counterfactual=counterfactual,
            difference=difference, confidence=confidence, explanation=explanation)

    def _propagate_effects(self, state, intervention):
        affected = set(intervention.keys())
        for _ in range(3):
            new_affected = set()
            for node in affected:
                for successor in self.causal_graph.graph.successors(node):
                    if successor not in intervention:
                        edge_data = self.causal_graph.graph[node][successor]
                        strength = edge_data['strength']
                        if node in state and successor in state:
                            effect = (state[node] - 0.5) * strength * 0.2
                            state[successor] = min(1.0, max(0.0, state[successor] + effect))
                            new_affected.add(successor)
            if not new_affected:
                break
            affected.update(new_affected)

    def _calculate_confidence(self, factual, intervention):
        int_nodes = set(intervention.keys())
        graph_nodes = set(self.causal_graph.graph.nodes())
        coverage = len(int_nodes & graph_nodes) / len(int_nodes) if int_nodes else 1.0
        path_conf = 0.0
        path_count = 0
        for cause in int_nodes:
            for effect in set(factual.keys()) - int_nodes:
                path = self.causal_graph.get_path(cause, effect)
                if len(path) >= 2:
                    pc = 1.0
                    for i in range(len(path) - 1):
                        key = (path[i], path[i+1])
                        if key in self.causal_graph.relations:
                            pc *= self.causal_graph.relations[key].confidence
                    path_conf += pc
                    path_count += 1
        avg_conf = path_conf / path_count if path_count > 0 else 0.5
        return min(1.0, max(0.1, coverage * 0.4 + avg_conf * 0.6))

    def _generate_explanation(self, factual, intervention, difference):
        exp = []
        int_desc = ", ".join([f"{k}={v}" for k, v in intervention.items()])
        exp.append(f"假设干预: {int_desc}")
        effects = []
        for key, diff in difference.items():
            if abs(diff) > 0.01:
                direction = "增加" if diff > 0 else "减少"
                effects.append(f"{key}{direction}了{abs(diff):.3f}")
        if effects:
            exp.append(f"导致: {', '.join(effects)}")
        paths = []
        for cause in intervention.keys():
            for effect in difference.keys():
                p = self.causal_graph.get_path(cause, effect)
                if len(p) >= 2:
                    paths.append(" → ".join(p))
        if paths:
            exp.append(f"因果路径: {'; '.join(paths)}")
        return " ".join(exp)


class CausalInference(BaseModule):
    def __init__(self):
        self.causal_graph = CausalGraph()
        self.causal_discovery = CausalDiscovery()
        self.counterfactual_reasoner = CounterfactualReasoner(self.causal_graph)
        self.name = self.__class__.__name__

    def learn_from_data(self, data):
        return self.causal_discovery.discover_from_data(data)

    def learn_from_observations(self, observations):
        return self.causal_discovery.discover_from_observations(observations)

    def add_relation(self, cause, effect, strength, confidence, mechanism):
        self.causal_graph.add_relation(cause, effect, strength, confidence, mechanism)

    def get_relations(self, node=None):
        return self.causal_graph.get_relations(node)

    def reason_counterfactual(self, factual, intervention):
        return self.counterfactual_reasoner.reason(factual, intervention)

    def predict_effect(self, cause, effect, cause_value):
        edge_key = (cause, effect)
        if edge_key not in self.causal_graph.relations:
            return {
                'predicted_value': None, 'confidence': 0.0,
                'error': 'Causal relation not found',
            }
        relation = self.causal_graph.relations[edge_key]
        predicted = 0.5 + (cause_value - 0.5) * relation.strength
        return {'predicted_value': predicted, 'confidence': relation.confidence,
                'mechanism': relation.mechanism}

    def get_graph(self):
        return self.causal_graph.graph

    def get_statistics(self):
        return {'graph': self.causal_graph.get_graph_statistics(),
                'relations': len(self.causal_graph.relations)}

    def reset(self):
        self.causal_graph = CausalGraph()
        self.causal_discovery = CausalDiscovery()
        self.counterfactual_reasoner = CounterfactualReasoner(self.causal_graph)


def create_causal_inference():
    return CausalInference()
