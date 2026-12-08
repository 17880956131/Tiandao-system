# -*- coding: utf-8 -*-
"""
全脑装配器组件扫描适配器

从 DynamicBrainAssembler 中扫描所有可训练组件，
提取组件实例、元数据、训练配置，供统一训练桥接器使用。
"""

import logging
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger("auto_trainable_adapter")


def scan_assembler_components(assembler: Any) -> Dict[str, Dict[str, Any]]:
    """扫描全脑装配器中的所有可训练组件。

    扫描优先级（从高到低）：
      1. _regions 中的脑区组件
      2. _neurotransmitter 递质系统
      3. _brain_fluid 液态编排器
      4. _learnable_defaults 可训练默认值
      5. 其他可训练属性

    Args:
        assembler: DynamicBrainAssembler 实例

    Returns:
        {组件名: {'instance': nn.Module, 'meta': {name, lr, weight_decay, priority, region}}}
    """
    components: Dict[str, Dict[str, Any]] = {}

    # 1. 扫描 _regions 中的脑区组件
    if hasattr(assembler, '_regions') and assembler._regions:
        region_comps = _scan_regions(assembler._regions)
        components.update(region_comps)

    # 2. 扫描神经递质系统
    if hasattr(assembler, '_neurotransmitter') and assembler._neurotransmitter:
        nt_comps = _scan_neurotransmitter(assembler._neurotransmitter)
        components.update(nt_comps)

    # 3. 扫描液态编排器
    if hasattr(assembler, '_brain_fluid') and assembler._brain_fluid:
        fluid_comps = _scan_brain_fluid(assembler._brain_fluid)
        components.update(fluid_comps)

    # 4. 扫描皮层行波适配器等附加模块
    for attr_name in ['_cortical_wave_adapter', '_consciousness_metrics']:
        if hasattr(assembler, attr_name):
            obj = getattr(assembler, attr_name)
            if obj is not None and _is_trainable(obj):
                name = attr_name.lstrip('_')
                components[name] = {
                    'instance': obj,
                    'meta': {'name': name, 'lr': 1e-3, 'weight_decay': 1e-5, 'priority': 65, 'region': 'cortex'},
                }

    logger.debug("从装配器扫描到 %d 个可训练组件", len(components))
    return components


def _scan_regions(regions: Dict) -> Dict[str, Dict[str, Any]]:
    """扫描 _regions 字典中的所有组件。"""
    components = {}
    priority_base = 60

    for region_name, region_obj in regions.items():
        # RegionActivation 对象
        comp_dict = getattr(region_obj, 'components', None)
        if comp_dict is None:
            continue

        for comp_name, comp_instance in comp_dict.items():
            if comp_instance is None:
                continue
            if not _is_trainable(comp_instance):
                continue

            full_name = f"{region_name}.{comp_name}"
            level = getattr(region_obj, 'level', 'dormant')
            lr = _get_lr_for_level(level)

            components[full_name] = {
                'instance': comp_instance,
                'meta': {
                    'name': full_name,
                    'lr': lr,
                    'weight_decay': 1e-5,
                    'priority': priority_base + _region_priority_offset(region_name),
                    'region': region_name,
                    'activation_level': level,
                },
            }

    return components


def _scan_neurotransmitter(neurotransmitter: Dict) -> Dict[str, Dict[str, Any]]:
    """扫描神经递质系统。"""
    components = {}
    for name, instance in neurotransmitter.items():
        if instance is None:
            continue
        if not _is_trainable(instance):
            continue
        components[f"neurotransmitter.{name}"] = {
            'instance': instance,
            'meta': {
                'name': f"neurotransmitter.{name}",
                'lr': 1e-4,
                'weight_decay': 1e-6,
                'priority': 62,
                'region': 'brainstem',
                'system': 'neurotransmitter',
            },
        }
    return components


def _scan_brain_fluid(brain_fluid: Any) -> Dict[str, Dict[str, Any]]:
    """扫描液态编排器及其子组件。"""
    components = {}
    if _is_trainable(brain_fluid):
        components['brain_fluid'] = {
            'instance': brain_fluid,
            'meta': {
                'name': 'brain_fluid',
                'lr': 5e-4,
                'weight_decay': 1e-5,
                'priority': 63,
                'region': 'global',
                'system': 'brain_fluid',
            },
        }

    # 递归扫描子组件（SNN、液态神经元等）
    for attr_name in ['_snn_processor', '_liquid_neurons', '_coordination_engine']:
        if hasattr(brain_fluid, attr_name):
            obj = getattr(brain_fluid, attr_name)
            if obj is not None and _is_trainable(obj):
                name = attr_name.lstrip('_')
                components[f"brain_fluid.{name}"] = {
                    'instance': obj,
                    'meta': {
                        'name': f"brain_fluid.{name}",
                        'lr': 5e-4,
                        'weight_decay': 1e-5,
                        'priority': 64,
                        'region': 'global',
                        'system': 'brain_fluid',
                    },
                }

    return components


def _is_trainable(obj: Any) -> bool:
    """判断一个对象是否可训练（继承 nn.Module 且有可训练参数）。"""
    import torch.nn as nn
    if not isinstance(obj, nn.Module):
        return False
    try:
        return any(p.requires_grad for p in obj.parameters())
    except Exception as e:
        logger.warning("_is_trainable 执行失败: %s", e)
        return hasattr(obj, 'train_step') or hasattr(obj, 'forward')


def _get_lr_for_level(level: str) -> float:
    """根据激活级别返回学习率。"""
    lr_map = {
        'core': 1e-3,
        'primary': 5e-4,
        'secondary': 1e-4,
        'baseline': 5e-5,
        'dormant': 1e-6,
    }
    return lr_map.get(level, 1e-4)


def _region_priority_offset(region_name: str) -> int:
    """根据脑区名称返回优先级偏移。"""
    core_regions = {'thalamus', 'basal_ganglia', 'hippocampus', 'cerebellum',
                    'amygdala', 'prefrontal', 'frontal'}
    if region_name in core_regions:
        return 1
    return 5
