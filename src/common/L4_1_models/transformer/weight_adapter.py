# -*- coding: utf-8 -*-
"""
第三方权重加载与循环Transformer适配工具

[P169] 支持加载预训练权重，并适配到循环Transformer架构中

功能：
1. 加载第三方预训练权重（如GPT、LLaMA等格式）
2. 权重形状适配（层数、维度对齐）
3. 循环机制权重初始化（循环门控、位置编码等）
4. 部分权重加载（只加载匹配的层）
5. 权重冻结与解冻策略

使用方式：
    from common.L4_1_models.transformer.weight_adapter import load_pretrained_weights
    
    model = FourHeadLanguageModel(...)
    load_pretrained_weights(
        model=model,
        weight_path='path/to/pretrained_weights.pt',
        num_loops=4,
        freeze_base_layers=True,
    )
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional, Dict, Any, List, Tuple
import logging

logger = logging.getLogger(__name__)


def load_pretrained_weights(
    model: nn.Module,
    weight_path: str,
    num_loops: int = 1,
    freeze_base_layers: bool = False,
    freeze_loop_layers: bool = False,
    strict: bool = False,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """加载预训练权重并适配到循环Transformer
    
    Args:
        model: 目标模型
        weight_path: 预训练权重文件路径
        num_loops: 循环次数
        freeze_base_layers: 是否冻结基础层（预训练权重）
        freeze_loop_layers: 是否冻结循环相关层
        strict: 是否严格匹配（不匹配时报错）
        device: 设备
        
    Returns:
        加载结果统计
    """
    result = {
        'total_params': 0,
        'loaded_params': 0,
        'skipped_params': 0,
        'mismatched_params': 0,
        'frozen_params': 0,
        'details': [],
    }
    
    # 加载权重
    try:
        if weight_path.endswith('.pt') or weight_path.endswith('.pth'):
            state_dict = torch.load(weight_path, map_location=device or 'cpu')
        elif weight_path.endswith('.bin'):
            state_dict = torch.load(weight_path, map_location=device or 'cpu')
        elif weight_path.endswith('.safetensors'):
            try:
                from safetensors.torch import load_file
                state_dict = load_file(weight_path)
            except ImportError as e:
                logger.debug("load_pretrained_weights 执行失败: %s", e)
                logger.error("safetensors not installed, cannot load .safetensors files")
                return result
        else:
            logger.error(f"Unsupported weight format: {weight_path}")
            return result
    except Exception as e:
        logger.error(f"Failed to load weights from {weight_path}: {e}")
        return result
    
    # 如果是checkpoint格式，提取state_dict
    if isinstance(state_dict, dict) and 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']
    elif isinstance(state_dict, dict) and 'model' in state_dict:
        state_dict = state_dict['model']
    
    # 获取模型当前的state_dict
    model_state = model.state_dict()
    result['total_params'] = len(model_state)
    
    # 权重匹配和加载
    loaded_keys = []
    skipped_keys = []
    mismatched_keys = []
    
    for key, value in model_state.items():
        if key in state_dict:
            pretrained_value = state_dict[key]
            
            # 检查形状是否匹配
            if pretrained_value.shape == value.shape:
                model_state[key] = pretrained_value
                loaded_keys.append(key)
                result['loaded_params'] += 1
            else:
                # 形状不匹配，尝试适配
                adapted_value = adapt_weight_shape(pretrained_value, value.shape)
                if adapted_value is not None:
                    model_state[key] = adapted_value
                    loaded_keys.append(key)
                    result['loaded_params'] += 1
                    result['details'].append(f"Adapted: {key} {pretrained_value.shape} -> {value.shape}")
                else:
                    mismatched_keys.append(key)
                    result['mismatched_params'] += 1
                    result['details'].append(f"Mismatched: {key} {pretrained_value.shape} != {value.shape}")
        else:
            # 键不匹配，尝试模糊匹配
            matched_key = find_matching_key(key, state_dict.keys())
            if matched_key is not None:
                pretrained_value = state_dict[matched_key]
                if pretrained_value.shape == value.shape:
                    model_state[key] = pretrained_value
                    loaded_keys.append(key)
                    result['loaded_params'] += 1
                    result['details'].append(f"Remapped: {matched_key} -> {key}")
                else:
                    skipped_keys.append(key)
                    result['skipped_params'] += 1
            else:
                skipped_keys.append(key)
                result['skipped_params'] += 1
    
    # 加载权重到模型
    model.load_state_dict(model_state, strict=strict)
    
    # 冻结策略
    if freeze_base_layers:
        frozen_count = freeze_base_model_layers(model, num_loops)
        result['frozen_params'] += frozen_count
        result['details'].append(f"Frozen {frozen_count} base layer parameters")
    
    if freeze_loop_layers:
        frozen_count = freeze_loop_layers(model)
        result['frozen_params'] += frozen_count
        result['details'].append(f"Frozen {frozen_count} loop layer parameters")
    
    logger.info(f"Weight loading complete: {result['loaded_params']}/{result['total_params']} loaded, "
                f"{result['skipped_params']} skipped, {result['mismatched_params']} mismatched")
    
    return result


def adapt_weight_shape(
    weight: torch.Tensor,
    target_shape: Tuple[int, ...]
) -> Optional[torch.Tensor]:
    """适配权重形状
    
    Args:
        weight: 原始权重
        target_shape: 目标形状
        
    Returns:
        适配后的权重，无法适配时返回None
    """
    if weight.shape == target_shape:
        return weight
    
    # 对于2D权重（Linear层），尝试裁剪或填充
    if weight.dim() == 2 and len(target_shape) == 2:
        src_out, src_in = weight.shape
        tgt_out, tgt_in = target_shape
        
        # 裁剪输出维度
        if src_out > tgt_out:
            weight = weight[:tgt_out, :]
        elif src_out < tgt_out:
            # 填充输出维度（用均值初始化）
            padding = weight.mean(dim=0, keepdim=True).expand(tgt_out - src_out, -1)
            weight = torch.cat([weight, padding], dim=0)
        
        # 裁剪输入维度
        if weight.shape[1] > tgt_in:
            weight = weight[:, :tgt_in]
        elif weight.shape[1] < tgt_in:
            # 填充输入维度（用均值初始化）
            padding = weight.mean(dim=1, keepdim=True).expand(-1, tgt_in - weight.shape[1])
            weight = torch.cat([weight, padding], dim=1)
        
        return weight
    
    # 对于1D权重（偏置、LayerNorm等），尝试裁剪或填充
    if weight.dim() == 1 and len(target_shape) == 1:
        src_size = weight.shape[0]
        tgt_size = target_shape[0]
        
        if src_size > tgt_size:
            return weight[:tgt_size]
        elif src_size < tgt_size:
            padding = weight.mean().expand(tgt_size - src_size)
            return torch.cat([weight, padding])
    
    return None


def find_matching_key(
    target_key: str,
    available_keys: List[str]
) -> Optional[str]:
    """查找匹配的键（模糊匹配）
    
    Args:
        target_key: 目标键
        available_keys: 可用键列表
        
    Returns:
        匹配的键，未找到时返回None
    """
    # 直接匹配
    if target_key in available_keys:
        return target_key
    
    # 尝试去掉前缀匹配
    target_parts = target_key.split('.')
    for available_key in available_keys:
        available_parts = available_key.split('.')
        # 检查后缀是否匹配
        if len(target_parts) >= 2 and len(available_parts) >= 2:
            if target_parts[-2:] == available_parts[-2:]:
                return available_key
    
    return None


def freeze_base_model_layers(model: nn.Module, num_loops: int = 1) -> int:
    """冻结基础模型层（预训练权重）
    
    Args:
        model: 模型
        num_loops: 循环次数
        
    Returns:
        冻结的参数数量
    """
    frozen_count = 0
    
    # 不冻结循环相关层
    loop_keywords = ['loop_gate', 'loop_position_encoding', 'loop_norm', 'loop_controller']
    
    for name, param in model.named_parameters():
        # 检查是否是循环相关层
        is_loop_layer = any(keyword in name for keyword in loop_keywords)
        
        if not is_loop_layer:
            param.requires_grad = False
            frozen_count += 1
    
    return frozen_count


def freeze_loop_layers(model: nn.Module) -> int:
    """冻结循环相关层
    
    Args:
        model: 模型
        
    Returns:
        冻结的参数数量
    """
    frozen_count = 0
    loop_keywords = ['loop_gate', 'loop_position_encoding', 'loop_norm', 'loop_controller']
    
    for name, param in model.named_parameters():
        is_loop_layer = any(keyword in name for keyword in loop_keywords)
        if is_loop_layer:
            param.requires_grad = False
            frozen_count += 1
    
    return frozen_count


def unfreeze_all_layers(model: nn.Module) -> int:
    """解冻所有层
    
    Args:
        model: 模型
        
    Returns:
        解冻的参数数量
    """
    unfrozen_count = 0
    for param in model.parameters():
        param.requires_grad = True
        unfrozen_count += 1
    return unfrozen_count


def print_trainable_params(model: nn.Module) -> Dict[str, Any]:
    """打印可训练参数统计
    
    Args:
        model: 模型
        
    Returns:
        参数统计
    """
    total_params = 0
    trainable_params = 0
    frozen_params = 0
    
    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
        else:
            frozen_params += param.numel()
    
    stats = {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'frozen_params': frozen_params,
        'trainable_ratio': trainable_params / total_params if total_params > 0 else 0,
    }
    
    logger.info(f"Parameter stats: total={total_params:,}, trainable={trainable_params:,}, "
                f"frozen={frozen_params:,}, ratio={stats['trainable_ratio']:.2%}")
    
    return stats
