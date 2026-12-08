#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型集成流程管理模块
负责将认知分支预测器与其他系统模型对接
数据类已拆分到 integration_types.py
辅助函数已拆分到 integration_helpers.py
"""

import logging
import time
from typing import Dict, Any, Optional, List

from common.L1_0_definitions.types.integration_types import (
    IntegrationPhase, ModelType, IntegrationTask, IntegrationResult,
    create_result
)

from common.L3_0_base import BaseModule


class ModelIntegrationFlow(BaseModule):
    """模型集成流程管理器"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(name='ModelIntegrationFlow')
        try:
            from common.L4_1_models.cognitive.integration.flow.config import get_integration_flow_config
            from common.L4_1_models.cognitive.integration.helpers import reset_stats
        except ImportError:
            get_integration_flow_config = None
            reset_stats = None
        self.config_loader = get_integration_flow_config() if get_integration_flow_config else None
        self.config = config or (self.config_loader.get_config() if self.config_loader else {})
        self.logger.setLevel(logging.INFO)
        self.max_concurrent_tasks = self.config_loader.get_max_concurrent_tasks() if self.config_loader else 5
        self.task_timeout = self.config_loader.get_task_timeout() if self.config_loader else 30
        self.confidence_threshold = self.config_loader.get_confidence_threshold() if self.config_loader else 0.5
        self.execution_mode = self.config_loader.get_execution_mode() if self.config_loader else "auto"
        self.models: Dict[str, Any] = {}
        self.adapters: Dict[str, Any] = {}
        self.predictors: Dict[str, Any] = {}
        self.current_phase = IntegrationPhase.INITIALIZATION
        self.active_task: Optional[IntegrationTask] = None
        self.task_history: List[IntegrationResult] = []
        self.performance_stats = reset_stats() if reset_stats else {}
        self.logger.info("模型集成流程管理器初始化完成")

    def register_model(self, model_id: str, model_instance: Any, model_type: ModelType):
        """注册模型实例"""
        self.models[model_id] = {'instance': model_instance, 'type': model_type, 'registered_at': time.time()}
        self.logger.info(f"注册模型: {model_id} ({model_type.value})")

    def register_predictor(self, predictor_id: str, predictor_instance: Any):
        """注册预测器"""
        self.predictors[predictor_id] = predictor_instance
        self.logger.info(f"注册预测器: {predictor_id}")

    def register_adapter(self, adapter_id: str, adapter_instance: Any):
        """注册适配器"""
        self.adapters[adapter_id] = adapter_instance
        self.logger.info(f"注册适配器: {adapter_id}")

    def integrate_branch_predictor(self, predictor):
        """集成认知分支预测器"""
        self.register_predictor('cognitive_branch_predictor', predictor)
        markov_chain = self._get_model_by_type(ModelType.COGNITIVE, 'markov')
        if markov_chain:
            predictor.set_markov_chain(markov_chain)
            self.logger.info("已将马尔可夫链集成到分支预测器")
        cognitive_matrix = self._get_model_by_type(ModelType.COGNITIVE, 'matrix')
        if cognitive_matrix:
            predictor.set_cognitive_matrix(cognitive_matrix)
            self.logger.info("已将认知矩阵集成到分支预测器")

    def execute_integration_flow(self, task: IntegrationTask) -> IntegrationResult:
        """执行完整的集成流程"""
        try:
            from common.L4_1_models.cognitive.integration.helpers import update_stats
        except ImportError:
            update_stats = None
        start_time = time.time()
        self.active_task = task
        self._update_phase(IntegrationPhase.INITIALIZATION)
        try:
            self._update_phase(IntegrationPhase.MODEL_SELECTION)
            selected_model = self._select_model(task)
            if not selected_model:
                return self._create_result(task, False, None, "unknown", error="无法选择合适的模型")
            model_id = selected_model['id']
            model_instance = selected_model['instance']
            self._update_phase(IntegrationPhase.PREDICTION)
            prediction = self._predict_branch(task, model_id)
            self._update_phase(IntegrationPhase.EXECUTION)
            execution_result = self._execute_model(model_instance, task, prediction)
            self._update_phase(IntegrationPhase.FEEDBACK)
            self._process_feedback(task, prediction, execution_result)
            self._update_phase(IntegrationPhase.COMPLETION)
            latency_ms = (time.time() - start_time) * 1000
            confidence = prediction.get('confidence', 0.5)
            if update_stats:
                update_stats(self.performance_stats, True, latency_ms, confidence)
            return self._create_result(task, True, execution_result, model_id, confidence=confidence, latency_ms=latency_ms)
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            if update_stats:
                update_stats(self.performance_stats, False, latency_ms)
            self.logger.error(f"集成流程执行失败: {e}")
            return self._create_result(task, False, None, "unknown", error=str(e), latency_ms=latency_ms)

    def _select_model(self, task: IntegrationTask) -> Optional[Dict[str, Any]]:
        """选择合适的模型"""
        task_type = task.task_type.lower()
        routing_config = self.config_loader.get_task_routing_config(task_type) if self.config_loader else None
        if routing_config:
            model_ids = routing_config.get('models', [])
            for model_id in model_ids:
                if model_id in self.models and 'markov' not in model_id.lower():
                    model_info = self.models[model_id]
                    return {'id': model_id, 'instance': model_info['instance'], 'type': model_info['type']}
        else:
            supported_models = self.config_loader.get_supported_models_for_task(task_type) if self.config_loader else []
            for model_id in supported_models:
                if model_id in self.models and 'markov' not in model_id.lower():
                    model_info = self.models[model_id]
                    return {'id': model_id, 'instance': model_info['instance'], 'type': model_info['type']}
        for model_id, model_info in self.models.items():
            if 'markov' not in model_id.lower():
                return {'id': model_id, 'instance': model_info['instance'], 'type': model_info['type']}
        return None

    def _predict_branch(self, task: IntegrationTask, model_id: str) -> Dict[str, Any]:
        """使用分支预测器进行预测"""
        predictor = self.predictors.get('cognitive_branch_predictor')
        if not predictor:
            self.logger.warning("未注册分支预测器，使用默认预测")
            return {'predicted_outcome': 'taken', 'confidence': 0.5, 'branch_point': model_id}
        try:
            cognitive_context = task.metadata.get('cognitive_context', {})
            prediction = predictor.predict_branch(model_id, task.inputs, cognitive_context)
            return {'predicted_outcome': prediction.predicted_outcome.value, 'confidence': prediction.confidence, 'branch_point': model_id, 'components': prediction.components}
        except Exception as e:
            self.logger.warning(f"分支预测失败: {e}，使用默认预测")
            return {'predicted_outcome': 'taken', 'confidence': 0.5, 'branch_point': model_id}

    def _execute_model(self, model: Any, task: IntegrationTask, prediction: Dict[str, Any]) -> Any:
        """执行模型处理"""
        try:
            from common.L4_1_models.cognitive.integration.helpers import enhance_inputs
        except ImportError:
            enhance_inputs = None
        try:
            inputs = enhance_inputs(task.inputs, prediction) if (enhance_inputs and prediction['predicted_outcome'] == 'taken') else task.inputs
            if hasattr(model, 'process'):
                result = model.process(inputs)
            elif callable(model):
                result = model(inputs)
            else:
                raise RuntimeError(f"模型不支持执行: {type(model).__name__}")
            return result
        except Exception as e:
            self.logger.error(f"模型执行失败: {e}")
            raise

    def _process_feedback(self, task: IntegrationTask, prediction: Dict[str, Any], execution_result: Any):
        """处理反馈并更新预测器"""
        predictor = self.predictors.get('cognitive_branch_predictor')
        if not predictor:
            return
        try:
            from common.L4_1_models.cognitive.integration.helpers import (
                evaluate_execution_result, str_to_outcome
            )
        except ImportError:
            evaluate_execution_result = None
            str_to_outcome = None
        try:
            from .cognitive_branch_prediction_integration import PredictionResult
            actual_outcome = evaluate_execution_result(execution_result, task.expected_output) if evaluate_execution_result else 'taken'
            pred_result = PredictionResult(
                branch_point=prediction['branch_point'],
                predicted_outcome=str_to_outcome(prediction['predicted_outcome']) if str_to_outcome else prediction['predicted_outcome'],
                confidence=prediction['confidence']
            )
            predictor.update_prediction(prediction['branch_point'], actual_outcome, execution_result, pred_result)
            self.logger.debug(f"预测器已更新: {prediction['branch_point']} -> {actual_outcome}")
        except Exception as e:
            self.logger.warning(f"反馈处理失败: {e}")

    def _get_model_by_type(self, model_type: ModelType, keyword: str = '') -> Optional[Any]:
        """根据类型获取模型"""
        for model_id, model_info in self.models.items():
            if model_info['type'] == model_type:
                if keyword and keyword.lower() in model_id.lower():
                    return model_info['instance']
                elif not keyword:
                    return model_info['instance']
        return None

    def _update_phase(self, phase: IntegrationPhase):
        """更新当前阶段"""
        self.current_phase = phase
        self.logger.debug(f"进入阶段: {phase.value}")

    def _create_result(self, task: IntegrationTask, success: bool, output: Any, model_id: str,
                      confidence: float = 0.0, latency_ms: float = 0.0, error: Optional[str] = None) -> IntegrationResult:
        """创建集成结果"""
        result = create_result(task.task_id, success, output, model_id, confidence=confidence, latency_ms=latency_ms, error=error)
        self.task_history.append(result)
        return result

    def get_performance_report(self) -> Dict[str, Any]:
        """获取性能报告"""
        try:
            from common.L4_1_models.cognitive.integration.helpers import get_performance_report
        except ImportError:
            get_performance_report = None
        if get_performance_report:
            return get_performance_report(self.performance_stats, self.task_history)
        return {}

    def get_available_models(self) -> List[Dict[str, Any]]:
        """获取可用模型列表"""
        return [{'model_id': model_id, 'model_type': model_info['type'].value, 'registered_at': model_info['registered_at']}
                for model_id, model_info in self.models.items()]

    def reset(self):
        """重置状态"""
        try:
            from common.L4_1_models.cognitive.integration.helpers import reset_stats
        except ImportError:
            reset_stats = None
        self.current_phase = IntegrationPhase.INITIALIZATION
        self.active_task = None
        self.task_history.clear()
        self.performance_stats = reset_stats() if reset_stats else {}
        self.logger.info("模型集成流程管理器已重置")


def create_model_integration_flow(config: Optional[Dict[str, Any]] = None) -> ModelIntegrationFlow:
    """创建模型集成流程管理器实例"""
    return ModelIntegrationFlow(config)
