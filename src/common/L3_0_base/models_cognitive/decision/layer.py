# -*- coding: utf-8 -*-
"""
集成决策层 - Integrated Decision Layer
整合模型融合、动作规划和决策系统
类型定义已拆分到 decision_types.py
"""

from __future__ import annotations

import numpy as np
import time
from typing import Dict, Any, List, Optional

from common.L3_0_base.base.service.service_locator import get_service


class IntegratedDecisionLayer:
    """集成决策层"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self._initialize_components()
        self.performance_metrics = {'total_time': [], 'fusion_time': [], 'cognitive_time': [], 'decision_time': [], 'action_planning_time': []}
        self.decision_history = []
        self.max_history_length = 100
        print("[IntegratedDecisionLayer] 集成决策层初始化完成")

    def _initialize_components(self):
        try:
            from common.L4_1_models.cognitive.optimization.model_fusion import (
                ModelFusion,
                FusionStrategy
            )
        except ImportError:
            ModelFusion = None
            FusionStrategy = None
        try:
            from common.L4_1_models.cognitive.protocol.integrator import CognitiveIntegrator
        except ImportError:
            CognitiveIntegrator = None
        try:
            from common.L4_1_models.cognitive.action_planner import ActionPlanner
        except ImportError:
            ActionPlanner = None
        fusion_config = self.config.get('fusion', {})
        self.model_fusion = ModelFusion(fusion_strategy=FusionStrategy(fusion_config.get('strategy', 'attention_fusion')), output_dim=fusion_config.get('output_dim', 512)) if ModelFusion else None
        cognitive_config = self.config.get('cognitive', {})
        self.integrator = CognitiveIntegrator(config=cognitive_config) if CognitiveIntegrator else None
        planner_config = self.config.get('planner', {})
        self.action_planner = ActionPlanner(feature_dim=planner_config.get('feature_dim', 256), device=planner_config.get('device', 'cpu')) if ActionPlanner else None
        if self.action_planner:
            self.action_planner.initialize()
        self.decision_system, self.decision_validator = self._create_decision_system()

    def _create_decision_system(self):
        _ds = get_service("decision_system")
        if _ds and "create_decision_system" in _ds:
            return _ds["create_decision_system"]()
        return None, None

    def make_decision(self, perception_data: Optional[Dict[str, Any]] = None, cognitive_state: Optional[Dict[str, Any]] = None, context: Optional[Dict[str, Any]] = None) -> DecisionResult:
        try:
            from common.L4_1_models.cognitive.types.decision import DecisionResult
        except ImportError:
            DecisionResult = None
        total_start_time = time.time()
        cognitive_start_time = time.time()
        if cognitive_state is None and perception_data:
            cognitive_state = self.cognitive_integrator.process_cognitive_input(perception_data=perception_data, context=context)
        cognitive_time = time.time() - cognitive_start_time
        self.performance_metrics['cognitive_time'].append(cognitive_time)
        fusion_start_time = time.time()
        fusion_result = self._perform_model_fusion(perception_data, cognitive_state)
        fusion_time = time.time() - fusion_start_time
        self.performance_metrics['fusion_time'].append(fusion_time)
        decision_start_time = time.time()
        decision = self._generate_decision(perception_data, cognitive_state, fusion_result)
        decision_time = time.time() - decision_start_time
        self.performance_metrics['decision_time'].append(decision_time)
        action_start_time = time.time()
        action_plan = self._generate_action_plan(fusion_result, decision)
        action_time = time.time() - action_start_time
        self.performance_metrics['action_planning_time'].append(action_time)
        decision_result = DecisionResult(
            decision_type=decision.get('decision_type', 'unknown'), decision_content=decision, action_plan=action_plan,
            fusion_info={'confidence_scores': fusion_result.confidence_scores if fusion_result else None, 'fusion_weights': fusion_result.fusion_weights if fusion_result else None, 'processing_time': fusion_time},
            confidence=decision.get('confidence', 0.0), confidence_scores=decision.get('confidence_scores')) if DecisionResult else decision
        self.decision_history.append(decision_result)
        if len(self.decision_history) > self.max_history_length:
            self.decision_history.pop(0)
        total_time = time.time() - total_start_time
        self.performance_metrics['total_time'].append(total_time)
        return decision_result

    def _perform_model_fusion(self, perception_data: Optional[Dict[str, Any]], cognitive_state: Optional[Any]) -> Optional[FusionResult]:
        if not perception_data:
            return None
        fusion_inputs = {}
        if 'visual_state' in perception_data and perception_data['visual_state']:
            visual_state = perception_data['visual_state']
            if hasattr(visual_state, 'raw_features') and visual_state.raw_features:
                visual_features = visual_state.raw_features.get('features')
                if visual_features is not None:
                    fusion_inputs['visual_features'] = visual_features
        if 'language_features' in perception_data and perception_data['language_features']:
            language_features = perception_data['language_features'].get('semantic_features')
            if language_features is not None:
                fusion_inputs['language_features'] = language_features
        if cognitive_state and hasattr(cognitive_state, 'integrated_state'):
            integrated_state = cognitive_state.integrated_state
            if integrated_state:
                fusion_inputs['cognitive_features'] = self._extract_cognitive_features(integrated_state)
        if fusion_inputs:
            import torch
            torch_inputs = {}
            for key, value in fusion_inputs.items():
                torch_inputs[key] = torch.from_numpy(value).float() if isinstance(value, np.ndarray) else value
            return self.model_fusion(torch_inputs) if self.model_fusion else None
        return None

    def _extract_cognitive_features(self, integrated_state: Dict[str, Any]) -> np.ndarray:
        features = []
        if 'priority_goals' in integrated_state:
            for goal in integrated_state['priority_goals']:
                features.extend([hash(goal) % 256])
        if 'confidence_level' in integrated_state:
            features.append(integrated_state['confidence_level'])
        if 'cognitive_load' in integrated_state:
            features.append(integrated_state['cognitive_load'])
        feature_dim = 256
        feature_vector = np.zeros(feature_dim)
        feature_vector[:len(features)] = features
        return feature_vector

    def _generate_decision(self, perception_data: Optional[Dict[str, Any]], cognitive_state: Optional[Any], fusion_result: Optional[FusionResult]) -> Dict[str, Any]:
        decision_input = {}
        if perception_data:
            if 'visual_state' in perception_data and perception_data['visual_state']:
                visual_state = perception_data['visual_state']
                decision_input['visual'] = {'what': visual_state.what, 'confidence': visual_state.confidence, 'position': visual_state.position}
            if 'language_features' in perception_data:
                decision_input['text'] = perception_data['language_features'].get('summary', '')
        if cognitive_state and hasattr(cognitive_state, 'integrated_state'):
            integrated_state = cognitive_state.integrated_state
            if integrated_state:
                decision_input['cognitive'] = {'priority_goals': integrated_state.get('priority_goals', []), 'confidence_level': integrated_state.get('confidence_level', 0.0)}
        if fusion_result:
            decision_input['fusion'] = {'features': fusion_result.fused_features.cpu().numpy().tolist(), 'confidence_scores': fusion_result.confidence_scores}
        decision = self.decision_system.decide(decision_input)
        validation = self.decision_validator.validate_decision(decision)
        if validation['is_valid']:
            return decision
        return {'decision_type': 'default', 'action': 'request_more_info', 'validation_errors': validation['validation_results']}

    def _generate_action_plan(self, fusion_result: Optional[FusionResult], decision: Dict[str, Any]) -> List[np.ndarray]:
        if not fusion_result:
            return [np.random.randn(128) for _ in range(3)]
        if not self.action_planner:
            return [np.random.randn(128) for _ in range(3)]
        fused_features = fusion_result.fused_features.cpu().numpy()
        return self.action_planner.generate_action_sequence(fused_features)

    def learn_from_feedback(self, decision_result: DecisionResult, actual_outcome: Any, success: bool):
        self.decision_system.learn_from_feedback(decision_result.decision_content, actual_outcome, success)

    def get_decision_history(self, limit: int = 10) -> List[DecisionResult]:
        return self.decision_history[-limit:]

    def get_performance_metrics(self) -> Dict[str, Any]:
        metrics = {}
        for key, values in self.performance_metrics.items():
            if values:
                metrics[key] = {'mean': np.mean(values), 'std': np.std(values), 'min': np.min(values), 'max': np.max(values), 'count': len(values)}
        return metrics

    def get_system_status(self) -> Dict[str, Any]:
        return {'decision_system': self.decision_system.get_performance_metrics(), 'action_planner': self.action_planner.get_model_info() if self.action_planner else {},
                'integrator': self.cognitive_integrator.get_cognitive_state(), 'performance_metrics': self.get_performance_metrics(),
                'decision_history_length': len(self.decision_history)}

    def reset(self):
        self.decision_history.clear()
        self.performance_metrics = {'total_time': [], 'fusion_time': [], 'cognitive_time': [], 'decision_time': [], 'action_planning_time': []}
        self.cognitive_integrator.reset()
        print("[IntegratedDecisionLayer] 系统已重置")

    def validate_decision(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        return self.decision_validator.validate_decision(decision)


class DecisionPipeline:
    """决策处理流水线"""
    def __init__(self, decision_layer=None):
        self.decision_layer = decision_layer
        self.pipeline_steps = ['cognitive_processing', 'model_fusion', 'decision_generation', 'action_planning', 'decision_validation']
        self.step_status = {step: False for step in self.pipeline_steps}

    def run_pipeline(self, perception_data: Optional[Dict[str, Any]] = None, cognitive_state: Optional[Dict[str, Any]] = None, context: Optional[Dict[str, Any]] = None) -> DecisionResult:
        for step in self.pipeline_steps:
            self.step_status[step] = False
        decision_result = self.decision_layer.make_decision(perception_data=perception_data, cognitive_state=cognitive_state, context=context)
        self.step_status['cognitive_processing'] = True
        self.step_status['model_fusion'] = decision_result.fusion_info is not None
        self.step_status['decision_generation'] = True
        self.step_status['action_planning'] = len(decision_result.action_plan) > 0
        self.step_status['decision_validation'] = True
        return decision_result

    def get_pipeline_status(self) -> Dict[str, bool]:
        return self.step_status.copy()

    def reset_pipeline(self):
        for step in self.pipeline_steps:
            self.step_status[step] = False


def create_integrated_decision_layer(config: Optional[Dict[str, Any]] = None) -> IntegratedDecisionLayer:
    return IntegratedDecisionLayer(config=config)


def create_decision_pipeline(decision_layer: Optional[IntegratedDecisionLayer] = None, config: Optional[Dict[str, Any]] = None) -> DecisionPipeline:
    if decision_layer is None:
        decision_layer = create_integrated_decision_layer(config=config)
    return DecisionPipeline(decision_layer)
