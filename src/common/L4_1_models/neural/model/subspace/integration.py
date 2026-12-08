# -*- coding: utf-8 -*-
"""
模型-子空间集成层

将现有模型与通用子空间系统连接，实现跨模型知识迁移和统一表征
"""
from common.L3_0_base import BaseModule

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Optional, Tuple
import logging

from common.L4_1_models.neural.subspace.universal import (
    UniversalSubspace, SubspaceType, SubspaceProjector,
    KnowledgeTransferEngine, get_global_subspace
)
from common.L4_1_models.neural.subspace.alignment import SubspaceAlignment

logger = logging.getLogger(__name__)


class SubspaceIntegratedModel(nn.Module):
    """
    子空间集成模型包装器
    
    将任意模型与通用子空间连接，提供统一的接口
    """
    
    def __init__(self, 
                 base_model: nn.Module,
                 model_type: str,
                 modality: SubspaceType,
                 subspace: Optional[UniversalSubspace] = None):
        super().__init__()
        
        self.base_model = base_model
        self.model_type = model_type
        self.modality = modality
        self.subspace = subspace or get_global_subspace()
        self.projector = SubspaceProjector(self.subspace)
        
        logger.info(f"子空间集成模型创建: {model_type} -> {modality.value}")
    
    def forward(self, inputs: Any, 
               return_subspace: bool = True) -> Dict[str, Any]:
        """
        前向传播
        
        Args:
            inputs: 模型输入
            return_subspace: 是否返回子空间表征
        
        Returns:
            包含原始输出和子空间表征的字典
        """
        # 基础模型前向传播
        output = self.base_model(inputs)
        
        result = {
            'raw_output': output,
            'model_type': self.model_type,
            'modality': self.modality.value
        }
        
        # 投影到子空间
        if return_subspace:
            subspace_repr = self.projector.project(output, self.model_type, self.modality)
            result['subspace_representation'] = subspace_repr
        
        return result
    
    def get_subspace_representation(self, inputs: Any) -> torch.Tensor:
        """获取子空间表征"""
        output = self.base_model(inputs)
        return self.projector.project(output, self.model_type, self.modality)


class MultiModelSubspaceFusion(nn.Module):
    """
    多模型子空间融合器
    
    将多个模型的输出融合到统一子空间
    """
    
    def __init__(self, subspace: Optional[UniversalSubspace] = None):
        super().__init__()
        
        self.subspace = subspace or get_global_subspace()
        self.registered_models: Dict[str, Tuple[nn.Module, SubspaceType]] = {}
        self.projectors: Dict[str, SubspaceProjector] = {}
        
        logger.info("多模型子空间融合器初始化完成")
    
    def register_model(self, model: nn.Module, model_id: str, modality: SubspaceType):
        """
        注册模型到融合器
        
        Args:
            model: 模型实例
            model_id: 模型唯一标识
            modality: 模态类型
        """
        self.registered_models[model_id] = (model, modality)
        self.projectors[model_id] = SubspaceProjector(self.subspace)
        logger.info(f"模型注册到融合器: {model_id}")
    
    def forward(self, inputs: Dict[str, Any], 
               model_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        融合多个模型的输出
        
        Args:
            inputs: 各模型的输入字典 {model_id: input}
            model_ids: 指定要使用的模型ID列表（None表示使用所有已注册模型）
        
        Returns:
            融合结果字典
        """
        if model_ids is None:
            model_ids = list(self.registered_models.keys())
        
        # 获取各模型的子空间表征
        subspace_features: Dict[SubspaceType, torch.Tensor] = {}
        
        for model_id in model_ids:
            if model_id not in self.registered_models:
                logger.warning(f"模型未注册: {model_id}")
                continue
            
            model, modality = self.registered_models[model_id]
            model_input = inputs.get(model_id)
            
            if model_input is None:
                logger.warning(f"未提供模型 {model_id} 的输入")
                continue
            
            # 获取模型输出并投影到子空间
            model.eval()
            with torch.no_grad():
                output = model(model_input)
            
            projected = self.subspace.project_to_subspace(
                self._extract_tensor(output), modality
            )
            
            # 如果该模态已有特征，进行融合
            if modality in subspace_features:
                subspace_features[modality] = torch.cat([
                    subspace_features[modality], projected
                ], dim=0)
            else:
                subspace_features[modality] = projected
        
        # 融合所有模态特征
        fused = self.subspace.fuse_multimodal(subspace_features)
        
        return {
            'fused_representation': fused,
            'modal_features': subspace_features,
            'num_modalities': len(subspace_features),
            'model_ids': model_ids
        }
    
    def _extract_tensor(self, output: Any) -> torch.Tensor:
        """从模型输出中提取张量"""
        if isinstance(output, torch.Tensor):
            return output
        elif isinstance(output, dict):
            for key in ['output', 'features', 'last_hidden_state', 'representation']:
                if key in output and isinstance(output[key], torch.Tensor):
                    return output[key]
            # 返回第一个张量值
            for value in output.values():
                if isinstance(value, torch.Tensor):
                    return value
        elif isinstance(output, (list, tuple)):
            for item in output:
                if isinstance(item, torch.Tensor):
                    return item
        return torch.tensor([0.0])


class ModelEnsembleWithSubspace(BaseModule):
    """
    基于通用子空间的模型集成
    
    使用子空间进行模型集成和知识迁移
    """
    
    def __init__(self, subspace: Optional[UniversalSubspace] = None):
        self.subspace = subspace or get_global_subspace()
        self.models: Dict[str, nn.Module] = {}
        self.transfer_engine = KnowledgeTransferEngine(self.subspace)
        self.alignment = SubspaceAlignment(self.subspace)
        
        logger.info("子空间模型集成系统初始化完成")
    
    def add_model(self, model: nn.Module, model_id: str):
        """添加模型到集成系统"""
        self.models[model_id] = model
        logger.info(f"模型添加到集成系统: {model_id}")
    
    def remove_model(self, model_id: str) -> bool:
        """从集成系统中移除模型"""
        if model_id in self.models:
            del self.models[model_id]
            logger.info(f"模型从集成系统移除: {model_id}")
            return True
        return False
    
    def ensemble_predict(self, inputs: Dict[str, Any], 
                        aggregation: str = 'weighted') -> torch.Tensor:
        """
        集成预测
        
        Args:
            inputs: 各模型的输入字典
            aggregation: 聚合方式 ('weighted', 'mean', 'max', 'attention')
        
        Returns:
            集成预测结果
        """
        predictions = []
        weights = []
        
        for model_id, model in self.models.items():
            model_input = inputs.get(model_id)
            if model_input is None:
                continue
            
            model.eval()
            with torch.no_grad():
                output = model(model_input)
            
            # 投影到子空间
            projected = self.subspace.project_to_subspace(
                self._extract_tensor(output), SubspaceType.UNIFIED
            )
            
            predictions.append(projected)
            weights.append(self._compute_model_weight(model_id))
        
        if not predictions:
            return torch.tensor([0.0])
        
        # 聚合
        num_models = len(predictions)
        predictions_tensor = torch.stack(predictions, dim=0)
        weights_tensor = torch.tensor(weights, dtype=torch.float32)
        
        batch_size = predictions_tensor.shape[1]
        
        if aggregation == 'weighted':
            weights_tensor = weights_tensor / weights_tensor.sum()
            weights_tensor = weights_tensor.view(num_models, 1, 1).repeat(1, batch_size, 1)
            result = torch.sum(predictions_tensor.squeeze(2) * weights_tensor, dim=0)
        elif aggregation == 'mean':
            result = predictions_tensor.mean(dim=0).squeeze(1)
        elif aggregation == 'max':
            result = predictions_tensor.max(dim=0).values.squeeze(1)
        elif aggregation == 'attention':
            # 使用注意力机制聚合
            attention = self._compute_ensemble_attention(predictions_tensor)
            attention = attention.view(num_models, batch_size, 1)
            result = torch.sum(predictions_tensor.squeeze(2) * attention, dim=0)
        else:
            result = predictions_tensor.mean(dim=0).squeeze(1)
        
        return result
    
    def _compute_model_weight(self, model_id: str) -> float:
        """计算模型权重（可扩展为基于性能的权重）"""
        return 1.0 / len(self.models)
    
    def _compute_ensemble_attention(self, predictions: torch.Tensor) -> torch.Tensor:
        """计算集成注意力权重"""
        # 简化的注意力机制：基于特征相似度
        # predictions shape: [num_models, batch_size, 1, subspace_dim]
        mean_pred = predictions.mean(dim=0, keepdim=True)
        similarities = torch.cosine_similarity(predictions, mean_pred, dim=-1)
        return F.softmax(similarities, dim=0)
    
    def transfer_knowledge_between_models(self, 
                                         source_model_id: str,
                                         target_model_id: str,
                                         source_input: Any,
                                         target_input: Any) -> Dict[str, Any]:
        """
        在模型之间迁移知识
        
        Args:
            source_model_id: 源模型ID
            target_model_id: 目标模型ID
            source_input: 源模型输入
            target_input: 目标模型输入
        
        Returns:
            迁移结果
        """
        if source_model_id not in self.models:
            return {'success': False, 'error': f"源模型不存在: {source_model_id}"}
        
        if target_model_id not in self.models:
            return {'success': False, 'error': f"目标模型不存在: {target_model_id}"}
        
        # 获取源模型输出
        source_model = self.models[source_model_id]
        source_model.eval()
        with torch.no_grad():
            source_output = source_model(source_input)
        
        # 执行知识迁移
        target_model = self.models[target_model_id]
        enhanced = self.transfer_engine.transfer(source_output, target_model, target_input)
        
        return {
            'success': True,
            'enhanced_representation': enhanced,
            'statistics': self.transfer_engine.get_transfer_statistics()
        }
    
    def align_models(self, model_ids: List[str], 
                    inputs: Dict[str, Any]) -> torch.Tensor:
        """
        对齐多个模型到子空间
        
        Args:
            model_ids: 要对齐的模型ID列表
            inputs: 各模型的输入
        
        Returns:
            对齐损失
        """
        features = []
        
        for model_id in model_ids:
            if model_id not in self.models:
                continue
            
            model = self.models[model_id]
            model_input = inputs.get(model_id)
            if model_input is None:
                continue
            
            model.eval()
            with torch.no_grad():
                output = model(model_input)
            
            features.append(self._extract_tensor(output))
        
        if len(features) < 2:
            return torch.tensor(0.0)
        
        return self.alignment.compute_alignment_loss(features)
    
    def _extract_tensor(self, output: Any) -> torch.Tensor:
        """从模型输出中提取张量"""
        if isinstance(output, torch.Tensor):
            return output
        elif isinstance(output, dict):
            for key in ['output', 'features', 'last_hidden_state', 'representation']:
                if key in output and isinstance(output[key], torch.Tensor):
                    return output[key]
            for value in output.values():
                if isinstance(value, torch.Tensor):
                    return value
        elif isinstance(output, (list, tuple)):
            for item in output:
                if isinstance(item, torch.Tensor):
                    return item
        return torch.tensor([0.0])


def integrate_model_with_subspace(model: nn.Module, 
                                  model_type: str,
                                  modality: SubspaceType,
                                  subspace: Optional[UniversalSubspace] = None
                                  ) -> SubspaceIntegratedModel:
    """
    将模型与通用子空间集成
    
    Args:
        model: 基础模型
        model_type: 模型类型标识
        modality: 模态类型
        subspace: 通用子空间实例（可选）
    
    Returns:
        子空间集成模型
    """
    return SubspaceIntegratedModel(model, model_type, modality, subspace)


def create_subspace_ensemble(subspace: Optional[UniversalSubspace] = None
                             ) -> ModelEnsembleWithSubspace:
    """
    创建基于子空间的模型集成系统
    
    Args:
        subspace: 通用子空间实例（可选）
    
    Returns:
        ModelEnsembleWithSubspace 实例
    """
    return ModelEnsembleWithSubspace(subspace)


__all__ = [
    'SubspaceIntegratedModel',
    'MultiModelSubspaceFusion',
    'ModelEnsembleWithSubspace',
    'integrate_model_with_subspace',
    'create_subspace_ensemble'
]
