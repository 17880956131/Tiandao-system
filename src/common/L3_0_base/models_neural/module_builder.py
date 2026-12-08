# -*- coding: utf-8 -*-
"""
配置驱动的 nn.Module 构建工具

解决 nn.Module 改造中的硬编码构建问题：
- 禁止在 __init__ 中直接硬编码 self.xxx = nn.Linear(...)
- 改为通过 YAML/JSON 配置动态注册层
- 满足 PyTorch 的注册约束（必须在 __init__ 中 add_module）
"""

import torch
import torch.nn as nn
import logging
from typing import Dict, List, Any, Optional, Union

logger = logging.getLogger("ModuleBuilder")


class ModuleBuilder:
    """配置驱动的 nn.Module 构建工具
    
    使用示例:
        class MyModel(nn.Module):
            def __init__(self, layer_config: dict = None):
                nn.Module.__init__(self)
                if layer_config is None:
                    layer_config = self._default_config()
                    logger.debug("使用默认层配置，建议通过 layer_config 参数注入")
                ModuleBuilder.build_layers(self, layer_config, context={'dim': 128})
    """

    @staticmethod
    def build_layers(container: nn.Module, 
                     layer_configs: List[Dict[str, Any]], 
                     context: Optional[Dict[str, Any]] = None):
        """根据配置动态构建层并注册到 container
        
        Args:
            container: 目标 nn.Module（层将注册为 container.xxx）
            layer_configs: 层配置列表，每项为 dict，格式：
                {
                    'name': 'feature_projection',
                    'type': 'Linear',
                    'args': {'in_features': 128, 'out_features': 128}
                }
            context: 上下文变量，用于替换 ${xxx} 占位符
        """
        if not layer_configs:
            logger.warning("layer_configs 为空，未构建任何层")
            return {}

        built_layers = {}
        for spec in layer_configs:
            if not isinstance(spec, dict):
                logger.warning(f"跳过无效的层配置: {spec}")
                continue
            
            name = spec.get('name')
            layer_type = spec.get('type')
            
            if not name or not layer_type:
                logger.warning(f"层配置缺少 name 或 type: {spec}")
                continue
            
            try:
                layer = ModuleBuilder._create_layer(spec, context)
                built_layers[name] = layer
                container.add_module(name, layer)
            except Exception as e:
                logger.error(f"构建层 {name} ({layer_type}) 失败: {e}")
                raise
        
        return built_layers

    @staticmethod
    def _create_layer(spec: Dict[str, Any], 
                      context: Optional[Dict[str, Any]] = None) -> nn.Module:
        """根据单个配置创建层"""
        layer_type = spec['type']
        args = spec.get('args', {}).copy()
        
        if context:
            args = ModuleBuilder._resolve_placeholders(args, context)
        
        if hasattr(nn, layer_type):
            layer_class = getattr(nn, layer_type)
        else:
            parts = layer_type.split('.')
            module = nn
            for part in parts:
                module = getattr(module, part)
            layer_class = module
        
        return layer_class(**args)

    @staticmethod
    def _resolve_placeholders(args: Dict[str, Any], 
                              context: Dict[str, Any]) -> Dict[str, Any]:
        """解析参数中的 ${xxx} 占位符"""
        resolved = {}
        for key, value in args.items():
            if isinstance(value, str) and value.startswith('${') and value.endswith('}'):
                var_name = value[2:-1]
                if var_name in context:
                    resolved[key] = context[var_name]
                else:
                    logger.warning(f"上下文变量 {var_name} 未定义，保留原值")
                    resolved[key] = value
            else:
                resolved[key] = value
        return resolved

    @staticmethod
    def get_trainable_info(module: nn.Module) -> Dict[str, Any]:
        """获取模块的可训练参数信息"""
        info = {
            'total_parameters': sum(p.numel() for p in module.parameters()),
            'trainable_parameters': sum(p.numel() for p in module.parameters() if p.requires_grad),
            'layers': {}
        }
        
        for name, child in module.named_children():
            if isinstance(child, nn.Module):
                params = sum(p.numel() for p in child.parameters())
                if params > 0:
                    info['layers'][name] = {
                        'type': child.__class__.__name__,
                        'parameters': params
                    }
        
        return info


def build_from_config(module_class: type,
                      layer_configs: List[Dict[str, Any]],
                      context: Optional[Dict[str, Any]] = None,
                      **kwargs) -> nn.Module:
    """便捷的工厂函数：从配置直接构建模块
    
    Args:
        module_class: nn.Module 子类
        layer_configs: 层配置列表
        context: 上下文变量
        **kwargs: 传递给 module_class.__init__ 的其他参数
    
    Returns:
        构建好的 nn.Module 实例
    """
    instance = module_class(**kwargs)
    ModuleBuilder.build_layers(instance, layer_configs, context)
    return instance