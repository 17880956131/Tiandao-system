# -*- coding: utf-8 -*-
"""
通用子空间模型适配器

将UniversalSubspace包装成符合IModel接口的形式，
使其能被模型工厂正确注册和管理。
"""

from __future__ import annotations

import torch
from typing import Dict, Any

from common.L3_0_base import IModel


class UniversalSubspaceAdapter(IModel):
    """
    通用子空间模型适配器
    
    实现IModel接口，将通用子空间系统集成到模型工厂中
    """
    
    def __init__(self):
        super().__init__()
        self.subspace = None
        self._config = {}
    
    def initialize(self, config: Dict[str, Any] = None) -> bool:
        """初始化通用子空间模型"""
        if config:
            self._config.update(config)

        try:
            from common.L4_1_models.neural.subspace.universal import UniversalSubspace
        except ImportError:
            UniversalSubspace = None

        try:
            # [P0 规范收口] 默认维度 512→256（规范潜空间 unified_latent[B,256]，P911 C1）；
            # 配置显式传 subspace_dim=512 仍可构造（deprecated 回退路径，规则 V 不删）。
            self.subspace = UniversalSubspace(
                subspace_dim=self._config.get('subspace_dim', 256),
                num_heads=self._config.get('num_heads', 8),
                projection_depth=self._config.get('projection_depth', 2)
            )
            self._initialized = True
            self.logger.info("通用子空间模型适配器初始化完成")
            return True
        except Exception as e:
            self.logger.error(f"通用子空间模型适配器初始化失败: {e}")
            return False
    
    def process(self, input_data: Any) -> Any:
        """处理输入数据"""
        if not self._initialized or self.subspace is None:
            self.logger.error("通用子空间模型未初始化")
            return None

        try:
            from common.L4_1_models.neural.subspace.universal import SubspaceType
        except ImportError:
            SubspaceType = None

        try:
            # 支持多种输入格式
            if isinstance(input_data, dict):
                if SubspaceType is None:
                    return None
                # 输入是模态特征字典
                features = {}
                for key, value in input_data.items():
                    # 尝试将字符串键转换为SubspaceType
                    try:
                        modality = SubspaceType(key)
                    except ValueError:
                        modality = SubspaceType.UNIFIED
                    
                    # 转换为张量
                    if isinstance(value, torch.Tensor):
                        features[modality] = value
                    elif isinstance(value, (list, tuple)):
                        features[modality] = torch.tensor(value, dtype=torch.float32)
                    else:
                        features[modality] = torch.tensor([value], dtype=torch.float32)
                
                return self.subspace.fuse_multimodal(features)
            
            elif isinstance(input_data, torch.Tensor):
                if SubspaceType is None:
                    return None
                return self.subspace.project_to_subspace(input_data, SubspaceType.UNIFIED)
            
            elif isinstance(input_data, (list, tuple)):
                if SubspaceType is None:
                    return None
                tensor = torch.tensor(input_data, dtype=torch.float32)
                return self.subspace.project_to_subspace(tensor, SubspaceType.UNIFIED)
            
            else:
                self.logger.warning(f"不支持的输入格式: {type(input_data)}")
                return None
        
        except Exception as e:
            self.logger.error(f"通用子空间处理失败: {e}")
            return None
    
    def get_status(self) -> Dict[str, Any]:
        """获取模型状态"""
        if not self._initialized or self.subspace is None:
            return {"status": "not_initialized"}
        
        return {
            "status": "initialized",
            "subspace_dim": self.subspace.subspace_dim,
            "num_heads": self.subspace.num_heads,
            "memory_size": len(self.subspace.feature_memory),
            "config": self._config
        }
    
    def shutdown(self) -> bool:
        """关闭模型"""
        try:
            self.subspace = None
            self._initialized = False
            self.logger.info("通用子空间模型适配器已关闭")
            return True
        except Exception as e:
            self.logger.error(f"关闭通用子空间模型适配器失败: {e}")
            return False
    
    def project_to_subspace(self, features: torch.Tensor, modality: SubspaceType) -> torch.Tensor:
        """投影到子空间"""
        if not self._initialized or self.subspace is None:
            raise RuntimeError("通用子空间模型未初始化")
        return self.subspace.project_to_subspace(features, modality)
    
    def fuse_multimodal(self, features: Dict[SubspaceType, torch.Tensor]) -> torch.Tensor:
        """融合多模态特征"""
        if not self._initialized or self.subspace is None:
            raise RuntimeError("通用子空间模型未初始化")
        return self.subspace.fuse_multimodal(features)
    
    def transfer_knowledge(self, source_features: torch.Tensor, 
                          target_features: torch.Tensor) -> torch.Tensor:
        """跨模型知识迁移"""
        if not self._initialized or self.subspace is None:
            raise RuntimeError("通用子空间模型未初始化")
        return self.subspace.transfer_knowledge(source_features, target_features)
    
    def update_memory(self, features: torch.Tensor, importance: float = 1.0):
        """更新记忆库"""
        if not self._initialized or self.subspace is None:
            raise RuntimeError("通用子空间模型未初始化")
        self.subspace.update_memory(features, importance)


__all__ = ['UniversalSubspaceAdapter']
