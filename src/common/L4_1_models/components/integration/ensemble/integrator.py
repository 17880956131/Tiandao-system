# -*- coding: utf-8 -*-
"""
世界模型集成模块 - 实现视频中的三种平均方法

核心功能:
1. 输出集成 (Ensemble): 对多个模型的输出进行平均/投票
2. 参数平均 (Parameter Averaging): 对相似结构模型的参数进行加权平均
3. 初始化平均 (Initialization Averaging): 用现有模型初始化新模型
4. 能量模型加权集成 (Energy-Weighted): 结合杨立昆能量模型思想
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import numpy as np
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass
from enum import Enum
import warnings

from common.L3_0_base import BaseModelEnsemble, EnsembleOutput
from common.L3_0_base.base.model.ensemble import EnsembleStrategy, ModelWeight
from common.L1_0_definitions.types.world_model.ensemble_types import ModelType, EnsembleResult


class L4WMIntegrationEnsemble(BaseModelEnsemble):
    """集成基类（继承 tiandao.base.BaseModelEnsemble，保留旧接口）"""

    def __init__(self, models: Dict[str, Any], weights: Optional[Dict[str, float]] = None):
        super().__init__(models=models, weights=weights)

    def predict(self, state: Any, action: Any = None, horizon: int = 1,
               return_individual: bool = False) -> EnsembleResult:
        raise NotImplementedError

    def get_status(self) -> Dict[str, Any]:
        return super().get_status()


class OutputEnsemble(L4WMIntegrationEnsemble):
    """
    输出集成 - 对多个模型的输出进行平均/投票

    适用于: 结构差异较大的模型, 无法直接参数平均的情况
    (例如: WorldModel, PDEWorldModel, VisionWorldModel 等)
    """

    def __init__(self, models: Dict[str, Any],
                 strategy: EnsembleStrategy = EnsembleStrategy.WEIGHTED_MEAN,
                 weights: Optional[Dict[str, float]] = None):
        super().__init__(models, weights)
        self.strategy = strategy

    def predict(self, state: Any, action: Any = None, horizon: int = 1,
               return_individual: bool = False) -> EnsembleResult:
        """
        集成预测

        Args:
            state: 当前状态
            action: 动作
            horizon: 预测步数
            return_individual: 是否返回每个模型的预测

        Returns:
            EnsembleResult: 集成结果
        """
        individual_preds = []
        confidences = []
        
        # 收集每个模型的预测
        for name, model in self.models.items():
            try:
                pred = model.predict(state, action, horizon)
                individual_preds.append(pred)
                confidences.append(self.weights.get(name, 1.0))
            except Exception as e:
                warnings.warn(f"Model {name} prediction failed: {e}")
        
        if not individual_preds:
            raise ValueError("No models could predict successfully")

        # 提取预测向量
        pred_vectors = []
        for pred in individual_preds:
            if hasattr(pred, 'next_state'):
                pred_vectors.append(pred.next_state)
            elif isinstance(pred, np.ndarray):
                pred_vectors.append(pred)
            else:
                pred_vectors.append(np.array(pred))

        # 根据策略集成
        if self.strategy == EnsembleStrategy.MEAN:
            final_pred = np.mean(pred_vectors, axis=0)
            final_conf = np.mean(confidences)
        elif self.strategy == EnsembleStrategy.WEIGHTED_MEAN:
            weights_arr = np.array([self.weights.get(name, 1.0) for name in self.model_names[:len(pred_vectors)]])
            weights_arr = weights_arr / np.sum(weights_arr)
            final_pred = np.average(pred_vectors, axis=0, weights=weights_arr)
            final_conf = np.average(confidences, weights=weights_arr)
        elif self.strategy == EnsembleStrategy.MAX_CONFIDENCE:
            best_idx = np.argmax(confidences)
            final_pred = pred_vectors[best_idx]
            final_conf = confidences[best_idx]
        else:  # 默认平均
            final_pred = np.mean(pred_vectors, axis=0)
            final_conf = np.mean(confidences)

        result = EnsembleResult(
            prediction=final_pred,
            confidence=final_conf,
            individual_predictions=pred_vectors if return_individual else None,
            weights_used=[self.weights.get(name, 1.0) for name in self.model_names[:len(pred_vectors)]]
        )
        
        return result


class ParameterAverager(BaseModule):
    """
    参数平均器 - 对相似结构模型的参数进行加权平均

    适用于: 结构相同的神经网络模型
    (例如: SimplifiedWorldModel, FastWorldModel)
    """

    def __init__(self):
        pass

    def check_compatibility(self, models: List[Any]) -> Tuple[bool, str]:
        """
        检查模型是否可以参数平均

        Args:
            models: 模型列表

        Returns:
            (是否兼容, 原因说明)
        """
        if len(models) < 2:
            return False, "Need at least 2 models"

        # 检查是否有PyTorch模型
        has_torch = any(hasattr(m, 'state_dict') for m in models)
        has_numpy = any(hasattr(m, '_transition_matrix') for m in models)

        if has_torch and has_numpy:
            return False, "Cannot average PyTorch and NumPy models together"

        if has_torch:
            return self._check_pytorch_compatibility(models)
        else:
            return self._check_numpy_compatibility(models)

    def _check_pytorch_compatibility(self, models: List[Any]) -> Tuple[bool, str]:
        """检查PyTorch模型兼容性"""
        try:
            first_params = set(models[0].state_dict().keys())
            for i, model in enumerate(models[1:], 1):
                params = set(model.state_dict().keys())
                if params != first_params:
                    return False, f"Model {i} has different parameter structure"
            return True, "Compatible"
        except Exception as e:
            return False, f"Compatibility check failed: {e}"

    def _check_numpy_compatibility(self, models: List[Any]) -> Tuple[bool, str]:
        """检查NumPy模型兼容性"""
        try:
            # 检查是否有相同结构的矩阵
            first_model = models[0]
            if hasattr(first_model, '_transition_matrix'):
                first_shape = first_model._transition_matrix.shape
                for i, model in enumerate(models[1:], 1):
                    if hasattr(model, '_transition_matrix'):
                        if model._transition_matrix.shape != first_shape:
                            return False, f"Model {i} has different matrix shape"
                return True, "Compatible"
            return False, "No common numerical parameters found"
        except Exception as e:
            return False, f"Compatibility check failed: {e}"

    def average_parameters(self, models: List[Any],
                          weights: Optional[List[float]] = None,
                          target_model: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """
        参数平均

        Args:
            models: 模型列表
            weights: 权重列表, 如果为None则平均
            target_model: 目标模型, 如果提供则加载平均后的参数

        Returns:
            平均后的参数字典 (如果没有提供target_model)
        """
        is_compat, reason = self.check_compatibility(models)
        if not is_compat:
            raise ValueError(f"Models are not compatible: {reason}")

        if weights is None:
            weights = [1.0 / len(models)] * len(models)

        # 归一化权重
        total = sum(weights)
        weights = [w / total for w in weights]

        # 判断是PyTorch还是NumPy模型
        if hasattr(models[0], 'state_dict'):
            return self._average_pytorch(models, weights, target_model)
        else:
            return self._average_numpy(models, weights, target_model)

    def _average_pytorch(self, models: List[Any], weights: List[float],
                        target_model: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """PyTorch模型参数平均"""
        import torch

        avg_params = {}
        param_keys = models[0].state_dict().keys()

        for key in param_keys:
            param_sum = None
            for model, weight in zip(models, weights):
                param = model.state_dict()[key].cpu().numpy() * weight
                if param_sum is None:
                    param_sum = param
                else:
                    param_sum += param
            avg_params[key] = torch.from_numpy(param_sum)

        if target_model is not None:
            target_model.load_state_dict(avg_params)
            return None
        return avg_params

    def _average_numpy(self, models: List[Any], weights: List[float],
                      target_model: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """NumPy模型参数平均"""
        avg_params = {}

        if hasattr(models[0], '_transition_matrix'):
            sum_matrix = None
            for model, weight in zip(models, weights):
                mat = model._transition_matrix * weight
                if sum_matrix is None:
                    sum_matrix = mat
                else:
                    sum_matrix += mat
            avg_params['_transition_matrix'] = sum_matrix

            if target_model is not None:
                target_model._transition_matrix = sum_matrix
                return None

        return avg_params


class InitializationAverager(BaseModule):
    """
    初始化平均器 - 用现有模型初始化新模型

    适用于: 开发新模型时, 让新模型"站在巨人肩上"
    """

    def __init__(self):
        self.parameter_averager = ParameterAverager()

    def initialize_from_existing(self, new_model: Any,
                                  existing_models: List[Any],
                                  weights: Optional[List[float]] = None) -> Any:
        """
        用现有模型初始化新模型

        Args:
            new_model: 新模型实例
            existing_models: 现有模型列表
            weights: 权重列表

        Returns:
            初始化后的新模型
        """
        print(f"Initializing new model from {len(existing_models)} existing models...")
        
        # 使用参数平均器
        self.parameter_averager.average_parameters(existing_models, weights, new_model)
        
        print("Initialization complete!")
        return new_model

    def warm_start(self, new_model: Any,
                   best_model: Any,
                   other_models: Optional[List[Any]] = None,
                   blend_factor: float = 0.7) -> Any:
        """
        热启动 - 主要从一个最佳模型初始化, 少量融合其他模型

        Args:
            new_model: 新模型
            best_model: 最佳模型 (主要来源)
            other_models: 其他模型 (少量融合)
            blend_factor: 最佳模型权重

        Returns:
            初始化后的新模型
        """
        if other_models:
            # 有其他模型，使用参数平均
            all_models = [best_model]
            all_weights = [blend_factor]

            other_weight = (1.0 - blend_factor) / len(other_models)
            for model in other_models:
                all_models.append(model)
                all_weights.append(other_weight)

            return self.initialize_from_existing(new_model, all_models, all_weights)
        else:
            # 只有最佳模型，直接复制参数
            print("Warm start: only best model provided, copying parameters directly")
            if hasattr(best_model, 'state_dict') and hasattr(new_model, 'load_state_dict'):
                # PyTorch模型
                new_model.load_state_dict(best_model.state_dict())
            elif hasattr(best_model, '_transition_matrix') and hasattr(new_model, '_transition_matrix'):
                # NumPy模型
                new_model._transition_matrix = best_model._transition_matrix.copy()
            # 其他情况：留给用户处理
            return new_model


class EnergyWeightedEnsemble(L4WMIntegrationEnsemble):
    """
    能量模型加权集成 - 结合杨立昆世界模型思想

    核心思路:
    - 每个模型的输出作为候选预测
    - 用能量模型评估每个预测的合理性
    - 能量越低的预测权重越高
    """

    def __init__(self, models: Dict[str, Any],
                 energy_model: Any,
                 base_weights: Optional[Dict[str, float]] = None):
        """
        初始化能量加权集成

        Args:
            models: 模型字典
            energy_model: 能量模型实例
            base_weights: 基础权重
        """
        super().__init__(models, base_weights)
        self.energy_model = energy_model

    def predict(self, state: Any, action: Any = None, horizon: int = 1,
               return_individual: bool = False) -> EnsembleResult:
        """
        能量加权预测

        Args:
            state: 当前状态
            action: 动作
            horizon: 预测步数
            return_individual: 是否返回每个模型的预测

        Returns:
            EnsembleResult: 集成结果
        """
        individual_preds = []
        energies = []
        model_list = []

        # 收集每个模型的预测并计算能量
        for name, model in self.models.items():
            try:
                pred = model.predict(state, action, horizon)
                individual_preds.append(pred)
                model_list.append(name)

                # 提取预测向量
                if hasattr(pred, 'next_state'):
                    pred_vec = pred.next_state
                elif isinstance(pred, np.ndarray):
                    pred_vec = pred
                else:
                    pred_vec = np.array(pred)

                # 计算能量
                energy = self.energy_model.compute_energy(state, action, pred_vec)
                energies.append(energy)
            except Exception as e:
                warnings.warn(f"Model {name} prediction failed: {e}")

        if not individual_preds:
            raise ValueError("No models could predict successfully")

        # 能量转换为权重 (能量越低权重越高)
        energies_arr = np.array(energies)
        # 软max转换为概率权重
        energy_weights = np.exp(-energies_arr)  # 能量越低权重越高
        energy_weights = energy_weights / np.sum(energy_weights)

        # 提取预测向量
        pred_vectors = []
        for pred in individual_preds:
            if hasattr(pred, 'next_state'):
                pred_vectors.append(pred.next_state)
            elif isinstance(pred, np.ndarray):
                pred_vectors.append(pred)
            else:
                pred_vectors.append(np.array(pred))

        # 基础权重与能量权重结合
        base_w = np.array([self.weights.get(name, 1.0) for name in model_list])
        base_w = base_w / np.sum(base_w)
        final_weights = 0.5 * base_w + 0.5 * energy_weights
        final_weights = final_weights / np.sum(final_weights)

        # 加权平均
        final_pred = np.average(pred_vectors, axis=0, weights=final_weights)
        avg_energy = np.average(energies_arr, weights=final_weights)
        final_conf = max(0.0, 1.0 - avg_energy)

        result = EnsembleResult(
            prediction=final_pred,
            confidence=final_conf,
            energies=energies,
            individual_predictions=pred_vectors if return_individual else None,
            weights_used=final_weights.tolist()
        )

        return result


class WorldModelIntegrator(BaseModule):
    """
    世界模型集成器 - 整合所有功能

    提供一站式接口:
    - 输出集成 (多种策略)
    - 参数平均 (相似结构模型)
    - 初始化平均 (新模型开发)
    - 能量加权 (与杨立昆架构结合)
    """

    def __init__(self):
        self.output_ensemble: Optional[OutputEnsemble] = None
        self.energy_ensemble: Optional[EnergyWeightedEnsemble] = None
        self.parameter_averager = ParameterAverager()
        self.initialization_averager = InitializationAverager()

    def setup_output_ensemble(self, models: Dict[str, Any],
                              strategy: EnsembleStrategy = EnsembleStrategy.WEIGHTED_MEAN,
                              weights: Optional[Dict[str, float]] = None) -> OutputEnsemble:
        """
        设置输出集成

        Args:
            models: 模型字典
            strategy: 集成策略
            weights: 权重字典

        Returns:
            OutputEnsemble: 输出集成器
        """
        self.output_ensemble = OutputEnsemble(models, strategy, weights)
        return self.output_ensemble

    def setup_energy_ensemble(self, models: Dict[str, Any],
                             energy_model: Any,
                             base_weights: Optional[Dict[str, float]] = None) -> EnergyWeightedEnsemble:
        """
        设置能量加权集成

        Args:
            models: 模型字典
            energy_model: 能量模型
            base_weights: 基础权重

        Returns:
            EnergyWeightedEnsemble: 能量加权集成器
        """
        self.energy_ensemble = EnergyWeightedEnsemble(models, energy_model, base_weights)
        return self.energy_ensemble

    def average_parameters(self, models: List[Any],
                         weights: Optional[List[float]] = None,
                         target_model: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """参数平均"""
        return self.parameter_averager.average_parameters(models, weights, target_model)

    def initialize_new_model(self, new_model: Any,
                           existing_models: List[Any],
                           weights: Optional[List[float]] = None) -> Any:
        """初始化新模型"""
        return self.initialization_averager.initialize_from_existing(new_model, existing_models, weights)

    def predict(self, state: Any, action: Any = None, horizon: int = 1,
               use_energy: bool = False,
               return_individual: bool = False) -> EnsembleResult:
        """
        集成预测

        Args:
            state: 当前状态
            action: 动作
            horizon: 预测步数
            use_energy: 是否使用能量加权
            return_individual: 是否返回每个模型的预测

        Returns:
            EnsembleResult: 集成结果
        """
        if use_energy and self.energy_ensemble is not None:
            return self.energy_ensemble.predict(state, action, horizon, return_individual)
        elif self.output_ensemble is not None:
            return self.output_ensemble.predict(state, action, horizon, return_individual)
        else:
            raise ValueError("No ensemble setup. Call setup_output_ensemble() first.")

    def get_recommendation(self) -> Dict[str, Any]:
        """
        获得集成策略推荐

        Returns:
            推荐信息
        """
        return {
            "quick_start": "Start with OutputEnsemble for all models",
            "similar_models": "Use ParameterAverager for Simplified + Fast",
            "physics_heavy": "Give PDEWorldModel higher weight for physics tasks",
            "vision_heavy": "Give VisionWorldModel higher weight for vision tasks",
            "lecun_style": "Use EnergyWeightedEnsemble for uncertainty-aware predictions",
            "new_model": "Use InitializationAverager for warm-starting new models"
        }
