# -*- coding: utf-8 -*-
"""
因果推理组件 - 杨立昆世界模型核心组件

核心功能：
1. 因果发现：从观测数据中学习因果关系
2. 因果推理：基于因果图进行推理
3. 反事实推理：假设"如果...会怎样"
4. 与世界模型集成：将因果知识注入预测
"""

from __future__ import annotations

import numpy as np
from typing import Optional, Dict, Any, List, Tuple, Set
from dataclasses import dataclass, field

from ..base_model import BaseCognitiveComponent
from common.L1_0_definitions.types.world_model.causal_reasoning_types import (
    CausalGraph,
    CausalRelation
)


class CausalReasoning(BaseCognitiveComponent):
    """因果推理引擎

    核心思想：
    - 维护因果图结构
    - 基于因果图进行前向/后向推理
    - 支持反事实推理
    - 与JEPA世界模型集成：因果知识影响预测
    """

    def __init__(
        self,
        state_dim: int = 256,
        max_variables: int = 100,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(state_dim)
        self.max_variables = max_variables

        self._causal_graph = CausalGraph()
        self._variable_index: Dict[str, int] = {}
        self._transition_matrices: Dict[Tuple[str, str], np.ndarray] = {}

        self._observation_history: List[Dict[str, float]] = []
        self._max_history = 1000

        self._initialize_default_causal_knowledge()

    def _initialize_default_causal_knowledge(self):
        """初始化默认因果知识（物理常识）"""
        self.add_causal_relation("velocity", "position", strength=0.8, delay=1)
        self.add_causal_relation("acceleration", "velocity", strength=0.9, delay=1)
        self.add_causal_relation("force", "acceleration", strength=0.95, delay=1)
        self.add_causal_relation("action", "force", strength=0.7, delay=1)
        self.add_causal_relation("position", "observation", strength=0.6, delay=0)

    def add_causal_relation(self, cause: str, effect: str,
                           strength: float = 1.0, delay: int = 1,
                           conditions: Optional[List[str]] = None) -> None:
        """添加因果关系"""
        if cause not in self._causal_graph.nodes:
            self._causal_graph.nodes.append(cause)
            self._causal_graph.edges[cause] = []
            self._variable_index[cause] = len(self._causal_graph.nodes) - 1

        if effect not in self._causal_graph.nodes:
            self._causal_graph.nodes.append(effect)
            self._causal_graph.edges[effect] = []
            self._variable_index[effect] = len(self._causal_graph.nodes) - 1

        self._causal_graph.edges[cause].append(effect)
        self._causal_graph.edge_weights[(cause, effect)] = strength

    def causal_inference(self, observed: Dict[str, float],
                        target: str) -> Dict[str, float]:
        """前向因果推理

        Args:
            observed: 观测到的变量及其值
            target: 目标推理变量

        Returns:
            推理结果（变量名 -> 估计值）
        """
        result = observed.copy()

        queue = list(observed.keys())
        visited = set(observed.keys())

        max_iterations = len(self._causal_graph.nodes)

        for _ in range(max_iterations):
            if target in result:
                break

            if not queue:
                break

            current = queue.pop(0)

            if current not in self._causal_graph.edges:
                continue

            for effect in self._causal_graph.edges[current]:
                if effect in visited:
                    continue

                strength = self._causal_graph.edge_weights.get(
                    (current, effect), 1.0
                )

                inferred_value = result[current] * strength
                result[effect] = inferred_value
                visited.add(effect)
                queue.append(effect)

        return result

    def counterfactual_reasoning(self, initial_state: Dict[str, float],
                               intervention: Dict[str, float],
                               outcome: str) -> Dict[str, float]:
        """反事实推理

        Args:
            initial_state: 初始状态
            intervention: 干预（如 do(X=5)）
            outcome: 关注的结果变量

        Returns:
            反事实结果
        """
        counterfactual = initial_state.copy()

        for var, value in intervention.items():
            counterfactual[var] = value

        ancestors = self._get_ancestors(outcome)

        for var in ancestors:
            if var in intervention:
                continue

            causes = self._get_direct_causes(var)

            if not causes:
                continue

            inferred_value = 0.0
            total_strength = 0.0

            for cause, strength in causes:
                if cause in counterfactual:
                    inferred_value += counterfactual[cause] * strength
                    total_strength += abs(strength)

            if total_strength > 0:
                counterfactual[var] = inferred_value / len(causes)

        return counterfactual

    def _get_ancestors(self, node: str, max_depth: int = 10) -> Set[str]:
        """获取节点的祖先节点"""
        ancestors = set()
        queue = [node]
        visited = set()

        for _ in range(max_depth):
            if not queue:
                break

            current = queue.pop(0)

            if current in visited:
                continue

            visited.add(current)
            ancestors.add(current)

            for parent in self._causal_graph.nodes:
                if current in self._causal_graph.edges.get(parent, []):
                    queue.append(parent)

        return ancestors

    def _get_direct_causes(self, effect: str) -> List[Tuple[str, float]]:
        """获取直接原因"""
        causes = []

        for cause, effects in self._causal_graph.edges.items():
            if effect in effects:
                strength = self._causal_graph.edge_weights.get((cause, effect), 1.0)
                causes.append((cause, strength))

        return causes

    def update_from_observation(self, observation: Dict[str, float]) -> None:
        """从观测更新因果知识"""
        self._observation_history.append(observation)

        if len(self._observation_history) > self._max_history:
            self._observation_history.pop(0)

        if len(self._observation_history) >= 10:
            self._discover_causal_relations()

    def _discover_causal_relations(self) -> None:
        """从历史数据中发现因果关系（简化版格兰杰因果）"""
        if len(self._observation_history) < 10:
            return

        variables = list(self._observation_history[0].keys())

        for i, var1 in enumerate(variables):
            for var2 in variables[i + 1:]:
                if self._check_granger_causality(var1, var2):
                    self.add_causal_relation(var1, var2, strength=0.7)

    def _check_granger_causality(self, cause: str, effect: str) -> bool:
        """格兰杰因果检验（简化版）"""
        recent = self._observation_history[-100:]

        cause_values = [obs.get(cause, 0.0) for obs in recent]
        effect_values = [obs.get(effect, 0.0) for obs in recent]

        if len(cause_values) < 10 or len(effect_values) < 10:
            return False

        corr = np.corrcoef(cause_values[:-1], effect_values[1:])[0, 1]

        return abs(corr) > 0.5

    def get_causal_explanation(self, variable: str) -> str:
        """生成因果解释"""
        causes = self._get_direct_causes(variable)

        if not causes:
            return f"{variable} 无已知原因"

        explanations = []
        for cause, strength in causes:
            explanations.append(f"{cause} →[{strength:.2f}]→ {variable}")

        return "; ".join(explanations)

    def predict_with_causal_knowledge(self, state: np.ndarray,
                                     action: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """利用因果知识增强预测

        Args:
            state: 当前状态
            action: 动作

        Returns:
            (预测状态, 因果解释)
        """
        state_dict = self._vector_to_dict(state)

        if action is not None:
            action_dict = self._vector_to_dict(action)
            state_dict.update(action_dict)

        predicted_dict = self.causal_inference(state_dict, "position")

        predicted_state = self._dict_to_vector(predicted_dict, len(state))

        explanation = {
            'variables_predicted': list(predicted_dict.keys()),
            'causal_explanations': {}
        }

        for var in predicted_dict:
            explanation['causal_explanations'][var] = self.get_causal_explanation(var)

        return predicted_state, explanation

    def _vector_to_dict(self, vector: np.ndarray) -> Dict[str, float]:
        """将向量转换为字典"""
        result = {}
        for i, val in enumerate(vector):
            result[f"var_{i}"] = float(val)
        return result

    def _dict_to_vector(self, d: Dict[str, float], size: int) -> np.ndarray:
        """将字典转换为向量"""
        vector = np.zeros(size)
        for i in range(min(size, len(d))):
            vector[i] = d.get(f"var_{i}", 0.0)
        return vector


class HierarchicalCausalReasoning(BaseCognitiveComponent):
    """分层因果推理 - 不同抽象层次的因果关系"""

    def __init__(
        self,
        state_dim: int = 256,
        num_levels: int = 3,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(state_dim)
        self.num_levels = num_levels

        self._level_reasoners: List[CausalReasoning] = []

        for _ in range(num_levels):
            self._level_reasoners.append(
                CausalReasoning(state_dim=state_dim // (i + 1) if i > 0 else state_dim)
            )

    def reason_at_level(self, level: int, observed: Dict[str, float],
                       target: str) -> Dict[str, float]:
        """在指定层次进行推理"""
        if 0 <= level < self.num_levels:
            return self._level_reasoners[level].causal_inference(observed, target)
        return {}

    def hierarchical_inference(self, low_level_obs: Dict[str, float],
                             high_level_target: str) -> Dict[str, Dict]:
        """分层推理：先在高层次推理，再细化到低层次"""
        results = {}

        for level in range(self.num_levels - 1, -1, -1):
            obs_at_level = self._abstract_observation(low_level_obs, level)
            target_at_level = self._abstract_target(high_level_target, level)

            result = self.reason_at_level(level, obs_at_level, target_at_level)
            results[f"level_{level}"] = result

        return results

    def _abstract_observation(self, obs: Dict[str, float], level: int) -> Dict[str, float]:
        """抽象观测（高层次只看关键变量）"""
        if level == 0:
            return obs

        abstracted = {}
        for i, (k, v) in enumerate(obs.items()):
            if i % (level + 1) == 0:
                abstracted[k] = v

        return abstracted

    def _abstract_target(self, target: str, level: int) -> str:
        """抽象目标"""
        return target


class CausalWorldModel(BaseCognitiveComponent):
    """因果增强的世界模型

    将因果推理与世界模型深度融合：
    1. 因果知识影响预测
    2. 预测结果验证因果假设
    3. 支持反事实推理
    """

    def __init__(
        self,
        state_dim: int = 256,
        action_dim: int = 10,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(state_dim)
        self.action_dim = action_dim

        self._causal_engine = CausalReasoning(state_dim=state_dim)
        self._hierarchical_causal = HierarchicalCausalReasoning(state_dim=state_dim)

        self._world_model_weights = None
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化世界模型权重"""
        self._world_model_weights = np.random.randn(
            self._state_dim + self.action_dim,
            self._state_dim
        ) * 0.02

    def predict(self, state: np.ndarray, action: np.ndarray,
               use_causal: bool = True) -> Tuple[np.ndarray, Dict]:
        """因果增强的预测"""
        state = np.asarray(state).flatten()
        action = np.asarray(action).flatten()

        x = np.concatenate([state, action])
        base_prediction = x @ self._world_model_weights

        if use_causal:
            causal_pred, explanation = self._causal_engine.predict_with_causal_knowledge(
                state, action
            )

            fused_prediction = base_prediction * 0.7 + causal_pred * 0.3

            return fused_prediction, {
                'base_prediction': base_prediction,
                'causal_prediction': causal_pred,
                'explanation': explanation,
                'causal_influence': 0.3
            }

        return base_prediction, {'explanation': 'base_only'}

    def counterfactual_predict(self, state: np.ndarray,
                             intervention: Dict[str, float],
                             outcome_var: str) -> Dict[str, Any]:
        """反事实预测"""
        state_dict = self._vector_to_dict(state)

        cf_result = self._causal_engine.counterfactual_reasoning(
            state_dict, intervention, outcome_var
        )

        predicted_state = self._dict_to_vector(cf_result, len(state))

        return {
            'counterfactual_state': predicted_state,
            'intervention': intervention,
            'outcome': cf_result
        }

    def _vector_to_dict(self, vector: np.ndarray) -> Dict[str, float]:
        result = {}
        for i, val in enumerate(vector):
            result[f"var_{i}"] = float(val)
        return result

    def _dict_to_vector(self, d: Dict[str, float], size: int) -> np.ndarray:
        vector = np.zeros(size)
        for i in range(min(size, len(d))):
            vector[i] = d.get(f"var_{i}", 0.0)
        return vector
