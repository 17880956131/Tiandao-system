#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""主动学习系统"""

import numpy as np
import logging
import time
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
import random

from common.L3_0_base import BaseModule


class LearningStrategy(Enum):
    EXPLORATION = "exploration"
    EXPLOITATION = "exploitation"
    UNCERTAINTY_SAMPLING = "uncertainty_sampling"
    QUERY_BY_COMMITTEE = "query_by_committee"
    EXPECTED_MODEL_CHANGE = "expected_model_change"
    EXPECTED_ERROR_REDUCTION = "expected_error_reduction"


@dataclass
class QueryCandidate:
    query_id: str
    query_text: str
    query_type: str
    expected_info_gain: float
    uncertainty: float
    cost: float
    feasibility: float
    priority: float
    created_at: float = field(default_factory=time.time)


@dataclass
class LearningSession:
    session_id: str
    start_time: float
    queries_generated: int = 0
    queries_executed: int = 0
    knowledge_gained: float = 0.0
    strategy: LearningStrategy = LearningStrategy.EXPLORATION


class ActiveLearningSystem(BaseModule):
    """主动学习系统"""
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(name='ActiveLearningSystem')
        self.config = config or {}
        self.strategy = LearningStrategy(self.config.get('strategy', 'uncertainty_sampling'))
        self.query_budget = self.config.get('query_budget', 100)
        self.cost_weight = self.config.get('cost_weight', 0.1)
        self.uncertainty_threshold = self.config.get('uncertainty_threshold', 0.3)
        self.current_session: Optional[LearningSession] = None
        self.query_history: List[QueryCandidate] = []
        self.max_history = 500
        self.knowledge_base: Dict[str, float] = {}
        self.uncertainty_estimates: Dict[str, float] = {}
        self.model_predictions: Dict[str, List[float]] = {}
        self.committee_models: List[Callable] = []
        self.use_committee = self.config.get('use_committee', False)
        self.query_generators: Dict[str, Callable] = {}
        self._register_default_generators()

    def _register_default_generators(self):
        self.query_generators['concept_explanation'] = self._generate_concept_query
        self.query_generators['cause_effect'] = self._generate_causal_query
        self.query_generators['comparison'] = self._generate_comparison_query
        self.query_generators['prediction'] = self._generate_prediction_query
        self.query_generators['validation'] = self._generate_validation_query

    def start_learning_session(self, topic: str = "general") -> LearningSession:
        session = LearningSession(session_id=f"session_{topic}_{int(time.time() * 1000)}", start_time=time.time(), strategy=self.strategy)
        self.current_session = session
        return session

    def end_learning_session(self) -> Dict[str, Any]:
        if self.current_session is None:
            return {'status': 'no_active_session'}
        summary = {'session_id': self.current_session.session_id, 'duration': time.time() - self.current_session.start_time,
                   'queries_generated': self.current_session.queries_generated, 'queries_executed': self.current_session.queries_executed,
                   'knowledge_gained': self.current_session.knowledge_gained}
        self.current_session = None
        return summary

    def generate_queries(self, context: Dict[str, Any], count: int = 5) -> List[QueryCandidate]:
        if self.current_session is None:
            self.start_learning_session()
        queries = []
        concept = context.get('current_concept', '')
        known_concepts = context.get('known_concepts', [])
        query_types = ['concept_explanation', 'cause_effect', 'comparison', 'prediction', 'validation']
        for qtype in query_types:
            if qtype in self.query_generators:
                query = self.query_generators[qtype](concept, known_concepts)
                if query:
                    queries.append(query)
        for _ in range(count - len(queries)):
            random_type = random.choice(query_types)
            if random_type in self.query_generators:
                query = self.query_generators[random_type](concept, known_concepts)
                if query:
                    queries.append(query)
        queries = sorted(queries, key=lambda q: q.priority, reverse=True)[:count]
        self.current_session.queries_generated += len(queries)
        self.query_history.extend(queries)
        if len(self.query_history) > self.max_history:
            self.query_history = self.query_history[-self.max_history:]
        return queries[:count]

    def _generate_concept_query(self, concept: str, known_concepts: List[str]) -> Optional[QueryCandidate]:
        if not concept:
            return None
        query_text = f"详细解释'{concept}'的概念和原理"
        uncertainty = self._estimate_uncertainty(concept)
        info_gain = self._estimate_info_gain(concept, 'explanation')
        priority = self._calculate_priority(info_gain, uncertainty, 1.0, 0.9)
        return QueryCandidate(query_id=f"q_concept_{int(time.time() * 1000)}", query_text=query_text, query_type='concept_explanation',
                            expected_info_gain=info_gain, uncertainty=uncertainty, cost=1.0, feasibility=0.9, priority=priority)

    def _generate_causal_query(self, concept: str, known_concepts: List[str]) -> Optional[QueryCandidate]:
        if not concept:
            return None
        related = known_concepts[0] if known_concepts else "相关现象"
        query_text = f"'{concept}'和'{related}'之间有什么因果关系"
        uncertainty = self._estimate_uncertainty(f"{concept}_cause")
        info_gain = self._estimate_info_gain(concept, 'causal')
        priority = self._calculate_priority(info_gain, uncertainty, 1.5, 0.7)
        return QueryCandidate(query_id=f"q_causal_{int(time.time() * 1000)}", query_text=query_text, query_type='cause_effect',
                            expected_info_gain=info_gain, uncertainty=uncertainty, cost=1.5, feasibility=0.7, priority=priority)

    def _generate_comparison_query(self, concept: str, known_concepts: List[str]) -> Optional[QueryCandidate]:
        if len(known_concepts) < 1:
            return None
        compare_target = known_concepts[0] if known_concepts else "其他方法"
        query_text = f"比较'{concept}'和'{compare_target}'的异同"
        uncertainty = self._estimate_uncertainty(f"{concept}_compare")
        info_gain = self._estimate_info_gain(concept, 'comparison')
        priority = self._calculate_priority(info_gain, uncertainty, 1.2, 0.8)
        return QueryCandidate(query_id=f"q_compare_{int(time.time() * 1000)}", query_text=query_text, query_type='comparison',
                            expected_info_gain=info_gain, uncertainty=uncertainty, cost=1.2, feasibility=0.8, priority=priority)

    def _generate_prediction_query(self, concept: str, known_concepts: List[str]) -> Optional[QueryCandidate]:
        if not concept:
            return None
        query_text = f"如果'{concept}'的条件发生变化,会发生什么"
        uncertainty = self._estimate_uncertainty(f"{concept}_predict")
        info_gain = self._estimate_info_gain(concept, 'prediction')
        priority = self._calculate_priority(info_gain, uncertainty, 2.0, 0.6)
        return QueryCandidate(query_id=f"q_predict_{int(time.time() * 1000)}", query_text=query_text, query_type='prediction',
                            expected_info_gain=info_gain, uncertainty=uncertainty, cost=2.0, feasibility=0.6, priority=priority)

    def _generate_validation_query(self, concept: str, known_concepts: List[str]) -> Optional[QueryCandidate]:
        if not concept:
            return None
        query_text = f"验证'{concept}'的理解是否正确,有什么反例"
        uncertainty = self._estimate_uncertainty(f"{concept}_validate")
        info_gain = self._estimate_info_gain(concept, 'validation')
        priority = self._calculate_priority(info_gain, uncertainty, 1.0, 0.85)
        return QueryCandidate(query_id=f"q_validate_{int(time.time() * 1000)}", query_text=query_text, query_type='validation',
                            expected_info_gain=info_gain, uncertainty=uncertainty, cost=1.0, feasibility=0.85, priority=priority)

    def _estimate_uncertainty(self, concept: str) -> float:
        if concept in self.uncertainty_estimates:
            return self.uncertainty_estimates[concept]
        if concept in self.model_predictions and len(self.model_predictions[concept]) >= 2:
            variance = np.var(self.model_predictions[concept])
            uncertainty = min(1.0, variance)
            self.uncertainty_estimates[concept] = uncertainty
            return uncertainty
        base_uncertainty = random.uniform(0.3, 0.8)
        self.uncertainty_estimates[concept] = base_uncertainty
        return base_uncertainty

    def _estimate_info_gain(self, concept: str, query_type: str) -> float:
        uncertainty = self._estimate_uncertainty(concept)
        type_weights = {'explanation': 0.8, 'causal': 0.9, 'comparison': 0.7, 'prediction': 0.95, 'validation': 0.6}
        return min(1.0, uncertainty * type_weights.get(query_type, 0.5))

    def _calculate_priority(self, info_gain: float, uncertainty: float, cost: float, feasibility: float) -> float:
        if self.strategy == LearningStrategy.EXPLORATION:
            iw, uw, cw, fw = 0.3, 0.4, 0.1, 0.2
        elif self.strategy == LearningStrategy.EXPLOITATION:
            iw, uw, cw, fw = 0.5, 0.2, 0.2, 0.1
        elif self.strategy == LearningStrategy.UNCERTAINTY_SAMPLING:
            iw, uw, cw, fw = 0.2, 0.6, 0.1, 0.1
        else:
            iw, uw, cw, fw = 0.25, 0.25, 0.25, 0.25
        return info_gain * iw + uncertainty * uw + (1.0 / (cost + 0.1)) * self.cost_weight * cw + feasibility * fw

    def select_best_query(self, queries: List[QueryCandidate]) -> Optional[QueryCandidate]:
        return max(queries, key=lambda q: q.priority) if queries else None

    def execute_query(self, query: QueryCandidate) -> Dict[str, Any]:
        self.current_session.queries_executed += 1
        return {'query_id': query.query_id, 'query_text': query.query_text, 'execution_time': time.time(), 'result': None, 'knowledge_extracted': 0.0}

    def update_after_learning(self, query: QueryCandidate, result: Dict[str, Any]):
        knowledge_gain = result.get('knowledge_extracted', 0.0)
        if self.current_session:
            self.current_session.knowledge_gained += knowledge_gain
        concept = query.query_text.split("'")[1] if "'" in query.query_text else 'unknown'
        if concept in self.uncertainty_estimates:
            self.uncertainty_estimates[concept] *= 0.9
        if concept not in self.knowledge_base:
            self.knowledge_base[concept] = 0.0
        self.knowledge_base[concept] += knowledge_gain

    def update_model_committee(self, model_predictions: Dict[str, List[float]]):
        self.model_predictions = model_predictions
        if len(self.committee_models) >= 3:
            self.committee_models.pop(0)
        self.committee_models.append(model_predictions)

    def query_by_committee(self, concept: str) -> float:
        if len(self.committee_models) < 2:
            return self._estimate_uncertainty(concept)
        disagreements = [np.var(preds) for preds in self.model_predictions.values() if len(preds) >= 2]
        return np.mean(disagreements) if disagreements else 0.5

    def should_ask(self, concept: str, current_accuracy: float) -> bool:
        uncertainty = self._estimate_uncertainty(concept)
        if uncertainty > self.uncertainty_threshold:
            return True
        if current_accuracy < 0.8 and uncertainty > 0.2:
            return True
        if len(self.query_history) < 10:
            return True
        return False

    def get_learning_metrics(self) -> Dict[str, Any]:
        queries_by_type = {}
        for q in self.query_history:
            queries_by_type[q.query_type] = queries_by_type.get(q.query_type, 0) + 1
        avg_priority = np.mean([q.priority for q in self.query_history[-100:]]) if self.query_history else 0.0
        return {'total_queries': len(self.query_history), 'queries_by_type': queries_by_type, 'avg_priority': avg_priority,
                'knowledge_concepts': len(self.knowledge_base), 'avg_uncertainty': np.mean(list(self.uncertainty_estimates.values())) if self.uncertainty_estimates else 0.0,
                'committee_size': len(self.committee_models)}

    def get_status(self) -> Dict[str, Any]:
        session_info = None
        if self.current_session:
            session_info = {'session_id': self.current_session.session_id, 'duration': time.time() - self.current_session.start_time,
                         'queries_generated': self.current_session.queries_generated, 'queries_executed': self.current_session.queries_executed,
                         'knowledge_gained': self.current_session.knowledge_gained}
        return {'strategy': self.strategy.value, 'current_session': session_info, 'learning_metrics': self.get_learning_metrics(),
                'top_uncertainty_concepts': dict(sorted(self.uncertainty_estimates.items(), key=lambda x: x[1], reverse=True)[:5])}
