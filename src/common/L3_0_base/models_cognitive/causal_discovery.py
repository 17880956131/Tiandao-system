#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
因果发现系统
从观察数据中自动发现因果关系,实现因果推理能力
"""

import numpy as np
import logging
import time
from typing import Dict, Any, List, Optional, Set
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict

from common.L3_0_base import BaseModule


class CausalRelationType(Enum):
    """因果关系类型"""
    DIRECT_CAUSE = "direct_cause"
    INDIRECT_CAUSE = "indirect_cause"
    COMMON_CAUSE = "common_cause"
    COLLIDER = "collider"
    TEMPORAL_PRECEDENCE = "temporal_precedence"


from common.L1_0_definitions.types.cognitive.experience_types import CausalEdge


from common.L4_1_models.reasoning.causal_inference import CausalGraph


@dataclass
class Intervention:
    """干预"""

    variable: str
    value: Any
    effect_on: List[str]
    observed_effect: float


class CausalDiscoveryEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。CausalDiscoveryEngine是因果发现引擎(L3)，从数据中自动发现因果关系，支持多种因果发现算法。)
    因果发现引擎 - 从数据中自动发现因果关系"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(name='CausalDiscoveryEngine')
        self.config = config or {}

        self.min_causal_strength = self.config.get('min_causal_strength', 0.3)
        self.max_temporal_lag = self.config.get('max_temporal_lag', 5)
        self.conditional_independence_alpha = self.config.get(
            'conditional_independence_alpha', 0.05)

        self.causal_graph = CausalGraph()
        self.variable_stats: Dict[str, Dict[str, float]] = {}
        self.temporal_data: List[Dict[str, float]] = []
        self.max_temporal_data = 10000

        self.causal_discovery_history: List[Dict[str, Any]] = []

        self.logger.info("因果发现引擎初始化完成")

    def add_observation(self,
                        observation: Dict[str,
                                          float],
                        timestamp: Optional[float] = None):
        """添加观察数据"""

        if timestamp is None:
            timestamp = time.time()

            observation['__timestamp__'] = timestamp
            self.temporal_data.append(observation)

            if len(self.temporal_data) > self.max_temporal_data:
                self.temporal_data.pop(0)

        self._update_variable_stats(observation)

    def _update_variable_stats(self, observation: Dict[str, float]):
        """更新变量统计"""

        for var, value in observation.items():
            if var.startswith('__'):
                continue

            if var not in self.variable_stats:
                self.variable_stats[var] = {
                    'mean': 0.0,
                    'var': 0.0,
                    'count': 0,
                    'min': float('inf'),
                    'max': float('-inf')
                }

            stats = self.variable_stats[var]
            stats['count'] += 1
            old_mean = stats['mean']
            stats['mean'] = old_mean + (value - old_mean) / stats['count']
            stats['var'] = stats['var'] + \
                (value - old_mean) * (value - stats['mean'])
            stats['min'] = min(stats['min'], value)
            stats['max'] = max(stats['max'], value)

    def discover_causal_relations(
        self,
        variables: Optional[List[str]] = None,
        method: str = "pc_with_temporal"
    ) -> CausalGraph:
        """发现因果关系"""

        if variables is None:
            variables = [v for v in self.variable_stats.keys()
                         if not v.startswith('__')]

        if len(variables) < 2:
            self.logger.warning("变量数量不足,无法进行因果发现")
            return self.causal_graph

        self.logger.info("开始因果发现,变量数: %s", len(variables))

        if method == "pc_with_temporal":
            self._pc_algorithm_temporal(variables)
        elif method == "granger":
            self._granger_causality(variables)
        elif method == "correlation":
            self._correlation_based_discovery(variables)

        self._build_causal_graph(variables)

        discovery_result = {
            'method': method,
            'variables': variables,
            'edges_found': len(self.causal_graph.edges),
            'timestamp': time.time()
        }
        self.causal_discovery_history.append(discovery_result)

        return self.causal_graph

    def _pc_algorithm_temporal(self, variables: List[str]):
        """时序PC算法"""
        n_vars = len(variables)
        adj_matrix = np.ones((n_vars, n_vars))

        for i in range(n_vars):
            adj_matrix[i, i] = 0

        for i in range(n_vars):
            for j in range(i + 1, n_vars):
                if not self._has_causal_relation(variables[i], variables[j]):
                    adj_matrix[i, j] = 0
                    adj_matrix[j, i] = 0

        self._adjacency_matrix = adj_matrix
        self._variable_names = variables

    def _granger_causality(self, variables: List[str]):
        """Granger因果检验"""

        if len(self.temporal_data) < 100:
            self.logger.warning("数据量不足,使用简化Granger因果检验")
            self._simplified_granger(variables)
            return

        lag = min(5, len(self.temporal_data) // 20)

        for var1 in variables:
            for var2 in variables:
                if var1 == var2:
                    continue

                gc_score = self._compute_granger_score(var1, var2, lag)

                if gc_score > self.min_causal_strength:
                    edge = CausalEdge(
                        source=var1,
                        target=var2,
                        relation_type=CausalRelationType.DIRECT_CAUSE,
                        strength=gc_score,
                        confidence=gc_score,
                        temporal_lag=lag
                    )
                    self.causal_graph.edges.append(edge)

    def _compute_granger_score(self, cause: str, effect: str, lag: int) -> float:
        """计算Granger因果分数"""
        cause_vals = []
        effect_vals = []

        for obs in self.temporal_data:
            if cause in obs and effect in obs:
                cause_vals.append(obs[cause])
                effect_vals.append(obs[effect])

        if len(cause_vals) < lag * 2:
            return 0.0

        cause_arr = np.array(cause_vals)
        effect_arr = np.array(effect_vals)

        cause_lag = cause_arr[:-lag]
        effect_lag = effect_arr[:-lag]
        effect_target = effect_arr[lag:]

        if len(cause_lag) < 10:
            return 0.0

        X = np.column_stack([effect_lag, cause_lag])
        try:
            coeffs = np.linalg.lstsq(X, effect_target, rcond=None)[0]
            residual_full = effect_target - X @ coeffs
            residual_var = np.var(residual_full)
        except Exception:
            return 0.0

        X_reduced = effect_lag.reshape(-1, 1)
        try:
            coeffs_reduced = np.linalg.lstsq(
                X_reduced, effect_target, rcond=None)[0]
            residual_reduced = effect_target - X_reduced @ coeffs_reduced
            residual_reduced_var = np.var(residual_reduced)
        except Exception:
            return 0.0

        if residual_reduced_var == 0:
            return 0.0

        improvement = (residual_reduced_var - residual_var) / \
            residual_reduced_var
        score = max(0.0, min(1.0, improvement))

        return score

    def _simplified_granger(self, variables: List[str]):
        """简化Granger因果"""

        for var1 in variables:
            for var2 in variables:
                if var1 == var2:
                    continue

                correlation = self._compute_instantaneous_correlation(
                    var1, var2)
                temporal_precedence = self._check_temporal_precedence(
                    var1, var2)

                if correlation > 0.5 and temporal_precedence > 0.3:
                    score = correlation * 0.6 + temporal_precedence * 0.4
                    edge = CausalEdge(
                        source=var1,
                        target=var2,
                        relation_type=CausalRelationType.TEMPORAL_PRECEDENCE,
                        strength=score,
                        confidence=score * 0.8
                    )
                    self.causal_graph.edges.append(edge)

    def _compute_instantaneous_correlation(self, var1: str, var2: str) -> float:
        """计算瞬时相关"""
        vals1 = []
        vals2 = []

        for obs in self.temporal_data:
            if var1 in obs and var2 in obs:
                vals1.append(obs[var1])
                vals2.append(obs[var2])

        if len(vals1) < 10:
            return 0.0

        corr = np.corrcoef(vals1, vals2)[0, 1]
        return max(0.0, corr) if not np.isnan(corr) else 0.0

    def _check_temporal_precedence(self, cause: str, effect: str) -> float:
        """检查时间先后"""
        lag = 1
        precedence_scores = []

        for obs1, obs2 in zip(self.temporal_data[:-lag], self.temporal_data[lag:]):
            if cause in obs1 and effect in obs2:
                cause_val = obs1[cause]
                effect_val = obs2[effect]

                if abs(cause_val) > 1e-6 or abs(effect_val) > 1e-6:
                    sign_consistency = np.sign(
                        cause_val) == np.sign(effect_val)
                    precedence_scores.append(1.0 if sign_consistency else 0.0)

        return np.mean(precedence_scores) if precedence_scores else 0.0

    def _correlation_based_discovery(self, variables: List[str]):
        """基于相关的发现"""

        for var1 in variables:
            for var2 in variables:
                if var1 >= var2:
                    continue

                corr = self._compute_instantaneous_correlation(var1, var2)

                if corr > self.min_causal_strength:
                    edge = CausalEdge(
                        source=var1,
                        target=var2,
                        relation_type=CausalRelationType.DIRECT_CAUSE,
                        strength=corr,
                        confidence=corr * 0.7
                    )
                    self.causal_graph.edges.append(edge)

    def _has_causal_relation(self, var1: str, var2: str) -> bool:
        """检查是否有因果关系"""
        corr = self._compute_instantaneous_correlation(var1, var2)
        return corr > self.min_causal_strength

    def _build_causal_graph(self, variables: List[str]):
        """构建因果图"""
        self.causal_graph.nodes = set(variables)
        self.causal_graph.adjacencies = defaultdict(list)

        for edge in self.causal_graph.edges:
            self.causal_graph.adjacencies[edge.source].append(edge.target)

    def predict_effect(
        self,
        cause_variable: str,
        cause_value: float,
        effect_variable: str
    ) -> Dict[str, float]:
        """预测干预效果"""
        effect_edge = None
        for edge in self.causal_graph.edges:
            if edge.source == cause_variable and edge.target == effect_variable:
                effect_edge = edge
                break

        if effect_edge is None:
            return {'predicted_value': 0.0, 'confidence': 0.0}

        if effect_variable not in self.variable_stats:
            return {'predicted_value': 0.0, 'confidence': 0.0}

        stats = self.variable_stats[effect_variable]
        base_value = stats['mean']

        effect_strength = effect_edge.strength * effect_edge.confidence
        predicted_effect = (cause_value - stats['mean']) * effect_strength

        predicted_value = base_value + predicted_effect
        confidence = effect_edge.confidence * 0.8

        return {
            'predicted_value': predicted_value,
            'confidence': confidence,
            'effect_strength': effect_strength
        }

    def get_causal_explanation(
        self,
        target_variable: str,
        max_depth: int = 3
    ) -> Dict[str, Any]:
        """获取因果解释"""
        explanations = {
            'variable': target_variable,
            'direct_causes': [],
            'indirect_causes': [],
            'common_causes': [],
            'causal_chain': []
        }

        for edge in self.causal_graph.edges:
            if edge.target == target_variable:
                cause_info = {
                    'variable': edge.source,
                    'strength': edge.strength,
                    'type': edge.relation_type.value
                }

                if edge.relation_type == CausalRelationType.DIRECT_CAUSE:
                    explanations['direct_causes'].append(cause_info)
                else:
                    explanations['indirect_causes'].append(cause_info)

        explanations['direct_causes'].sort(
            key=lambda x: x['strength'], reverse=True)
        explanations['indirect_causes'].sort(
            key=lambda x: x['strength'], reverse=True)

        return explanations

    def refine_causal_graph(self, intervention: Intervention) -> bool:
        """通过干预数据精炼因果图"""
        self.logger.info("根据干预 %s = %s 精炼因果图", intervention.variable, intervention.value)

        pre_intervention_edges = len(self.causal_graph.edges)

        for edge in self.causal_graph.edges:
            if edge.target == intervention.variable:
                edge.strength *= 0.8
                edge.confidence *= 0.9

        self.causal_graph.edges = [
            e for e in self.causal_graph.edges
            if e.strength >= self.min_causal_strength
        ]

        post_intervention_edges = len(self.causal_graph.edges)
        refined = post_intervention_edges < pre_intervention_edges

        if refined:
            self.logger.info("因果图已精炼,删除了 %s 条边", pre_intervention_edges - post_intervention_edges)

        return refined

    def get_causal_metrics(self) -> Dict[str, Any]:
        """获取因果指标"""
        edges_by_type = defaultdict(int)
        total_strength = 0.0

        for edge in self.causal_graph.edges:
            edges_by_type[edge.relation_type.value] += 1
            total_strength += edge.strength

        return {
            'total_edges': len(self.causal_graph.edges),
            'total_nodes': len(self.causal_graph.nodes),
            'edges_by_type': dict(edges_by_type),
            'avg_strength': total_strength / max(len(self.causal_graph.edges), 1),
            'discovery_rounds': len(self.causal_discovery_history),
            'temporal_data_points': len(self.temporal_data)
        }

    def get_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        return {
            'causal_metrics': self.get_causal_metrics(),
            'graph_info': {
                'nodes': list(self.causal_graph.nodes),
                'edges': [
                    {
                        'source': e.source,
                        'target': e.target,
                        'strength': e.strength,
                        'type': e.relation_type.value
                    }
                    for e in self.causal_graph.edges[:10]
                ]
            },
            'variables_tracked': len(self.variable_stats)
        }
