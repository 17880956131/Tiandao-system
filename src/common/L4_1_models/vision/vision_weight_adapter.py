# -*- coding: utf-8 -*-
"""
视觉权重适配器 — 支持ViT/CLIP/Qwen-VL等视觉模型权重加载

[P171] 专门用于视觉区域的第三方权重加载和适配
支持：
- ViT (Vision Transformer)
- CLIP (Contrastive Language-Image Pretraining)
- Qwen-VL (Qwen Vision Language)
- ResNet (通用CNN)
- 通用视觉编码器

键名映射规则：
  ViT: patch_embed → v.patch_embd, blocks → v.blk, norm → v.post_ln
  CLIP: visual.patch_embedding → v.patch_embd, visual.transformer → v.blk
  Qwen-VL: v.patch_embd, v.blk.0~11, v.post_ln, mm.0, mm.2
"""
from __future__ import annotations

import torch
import torch.nn as nn
import logging
from typing import Optional, Dict, Any, Tuple, List
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class VisionLoadResult:
    """视觉权重加载结果"""
    status: str = 'pending'  # success / failed / skipped
    total_params: int = 0
    loaded_params: int = 0
    skipped_params: int = 0
    mismatched_params: int = 0
    model_type: str = 'unknown'
    message: str = ''
    details: List[str] = field(default_factory=list)
    
    @property
    def load_rate(self) -> float:
        if self.total_params == 0:
            return 0.0
        return self.loaded_params / self.total_params * 100


class VisionWeightAdapter:
    """视觉权重适配器
    
    支持多种视觉模型权重格式的加载和适配。
    """
    
    # 支持的视觉模型类型
    SUPPORTED_TYPES = ['vit', 'clip', 'qwen_vl', 'resnet', 'generic']
    
    # ViT键名映射
    VIT_KEY_MAPPING = {
        'patch_embed.proj.weight': 'patch_embed.proj.weight',
        'patch_embed.proj.bias': 'patch_embed.proj.bias',
        'cls_token': 'cls_token',
        'pos_embed': 'pos_embed',
        'blocks.': 'blocks.',
        'norm.weight': 'norm.weight',
        'norm.bias': 'norm.bias',
    }
    
    # CLIP键名映射
    CLIP_KEY_MAPPING = {
        'visual.conv1.weight': 'patch_embed.proj.weight',
        'visual.class_embedding': 'cls_token',
        'visual.positional_embedding': 'pos_embed',
        'visual.ln_pre': 'norm',
        'visual.transformer.resblocks.': 'blocks.',
        'visual.ln_post': 'post_norm',
        'visual.proj': 'proj',
    }
    
    # Qwen-VL键名映射
    QWEN_VL_KEY_MAPPING = {
        'v.patch_embd.w': 'patch_embed.proj.weight',
        'v.patch_embd.b': 'patch_embed.proj.bias',
        'v.blk.': 'blocks.',
        'v.post_ln.weight': 'norm.weight',
        'v.post_ln.bias': 'norm.bias',
        'mm.0.weight': 'mm_proj.0.weight',
        'mm.0.bias': 'mm_proj.0.bias',
        'mm.2.weight': 'mm_proj.2.weight',
        'mm.2.bias': 'mm_proj.2.bias',
    }
    
    def __init__(self, device: str = 'cpu'):
        self.device = device
    
    def load_vision_weights(
        self,
        model: nn.Module,
        weight_path: str,
        model_type: str = 'auto',
        strict: bool = False,
    ) -> VisionLoadResult:
        """加载视觉模型权重
        
        Args:
            model: 视觉编码器模型
            weight_path: 权重文件路径
            model_type: 模型类型 (auto/vit/clip/qwen_vl/resnet/generic)
            strict: 是否严格加载
            
        Returns:
            VisionLoadResult
        """
        result = VisionLoadResult()
        
        try:
            # 加载权重文件
            state_dict = self._load_weight_file(weight_path)
            if state_dict is None:
                result.status = 'failed'
                result.message = f'Failed to load weight file: {weight_path}'
                return result
            
            # 自动检测模型类型
            if model_type == 'auto':
                model_type = self._detect_model_type(state_dict)
            result.model_type = model_type
            
            logger.info(f"Detected vision model type: {model_type}")
            
            # 获取键名映射
            key_mapping = self._get_key_mapping(model_type)
            
            # 获取模型的state_dict
            model_state = model.state_dict()
            result.total_params = len(model_state)
            
            # 应用键名映射并加载
            loaded, skipped, mismatched = self._apply_mapping_and_load(
                model_state, state_dict, key_mapping, strict
            )
            
            result.loaded_params = loaded
            result.skipped_params = skipped
            result.mismatched_params = mismatched
            
            # 加载回模型
            model.load_state_dict(model_state, strict=False)
            
            result.status = 'success'
            result.message = f'Loaded {loaded}/{result.total_params} params ({result.load_rate:.1f}%)'
            
        except Exception as e:
            result.status = 'failed'
            result.message = str(e)
            logger.error(f"Failed to load vision weights: {e}")
        
        return result
    
    def _load_weight_file(self, weight_path: str) -> Optional[Dict[str, torch.Tensor]]:
        """加载权重文件"""
        try:
            if weight_path.endswith(('.pt', '.pth')):
                state_dict = torch.load(weight_path, map_location=self.device)
            elif weight_path.endswith('.bin'):
                state_dict = torch.load(weight_path, map_location=self.device)
            elif weight_path.endswith('.safetensors'):
                try:
                    from safetensors.torch import load_file
                    state_dict = load_file(weight_path)
                except ImportError as e:
                    logger.debug("_load_weight_file 执行失败: %s", e)
                    logger.error("safetensors not installed")
                    return None
            else:
                logger.error(f"Unsupported file format: {weight_path}")
                return None
            
            # 提取state_dict
            if isinstance(state_dict, dict):
                if 'state_dict' in state_dict:
                    state_dict = state_dict['state_dict']
                elif 'model' in state_dict:
                    state_dict = state_dict['model']
                elif 'visual' in state_dict and isinstance(state_dict['visual'], dict):
                    state_dict = state_dict['visual']
            
            return state_dict
            
        except Exception as e:
            logger.error(f"Failed to load weight file: {e}")
            return None
    
    def _detect_model_type(self, state_dict: Dict[str, torch.Tensor]) -> str:
        """自动检测模型类型"""
        keys = list(state_dict.keys())
        
        # Qwen-VL检测
        if any('v.patch_embd' in k or 'v.blk.' in k for k in keys):
            return 'qwen_vl'
        
        # CLIP检测
        if any('visual.conv1' in k or 'visual.transformer' in k for k in keys):
            return 'clip'
        
        # ViT检测
        if any('patch_embed' in k or 'blocks.' in k for k in keys):
            return 'vit'
        
        # ResNet检测
        if any('conv1' in k and 'layer1' in k for k in keys):
            return 'resnet'
        
        return 'generic'
    
    def _get_key_mapping(self, model_type: str) -> Dict[str, str]:
        """获取键名映射"""
        if model_type == 'vit':
            return self.VIT_KEY_MAPPING
        elif model_type == 'clip':
            return self.CLIP_KEY_MAPPING
        elif model_type == 'qwen_vl':
            return self.QWEN_VL_KEY_MAPPING
        else:
            return {}  # generic: 直接匹配
    
    def _apply_mapping_and_load(
        self,
        model_state: Dict[str, torch.Tensor],
        pretrained_state: Dict[str, torch.Tensor],
        key_mapping: Dict[str, str],
        strict: bool,
    ) -> Tuple[int, int, int]:
        """应用键名映射并加载权重"""
        loaded = 0
        skipped = 0
        mismatched = 0
        
        # 构建反向映射（预训练键名 → 模型键名）
        reverse_mapping = {}
        for pretrained_key, model_key in key_mapping.items():
            if pretrained_key.endswith('.'):
                # 前缀映射
                for pk in pretrained_state.keys():
                    if pk.startswith(pretrained_key):
                        suffix = pk[len(pretrained_key):]
                        reverse_mapping[pk] = model_key + suffix
            else:
                reverse_mapping[pretrained_key] = model_key
        
        # 加载权重
        for pretrained_key, pretrained_value in pretrained_state.items():
            # 查找映射后的键名
            model_key = reverse_mapping.get(pretrained_key, pretrained_key)
            
            if model_key in model_state:
                if model_state[model_key].shape == pretrained_value.shape:
                    model_state[model_key] = pretrained_value.to(self.device)
                    loaded += 1
                else:
                    mismatched += 1
                    logger.debug(f"Shape mismatch: {model_key} "
                               f"model={model_state[model_key].shape} "
                               f"pretrained={pretrained_value.shape}")
            else:
                # 尝试模糊匹配
                matched = self._fuzzy_match(model_state, model_key, pretrained_value)
                if matched:
                    loaded += 1
                else:
                    skipped += 1
        
        return loaded, skipped, mismatched
    
    def _fuzzy_match(
        self,
        model_state: Dict[str, torch.Tensor],
        target_key: str,
        value: torch.Tensor,
    ) -> bool:
        """模糊匹配键名"""
        for model_key in model_state.keys():
            # 检查是否包含关系
            if target_key in model_key or model_key in target_key:
                if model_state[model_key].shape == value.shape:
                    model_state[model_key] = value.to(self.device)
                    return True
        return False
    
    def freeze_vision_backbone(self, model: nn.Module) -> int:
        """冻结视觉骨干网络，保留投影层可训练"""
        frozen_count = 0
        
        # 冻结关键词
        freeze_keywords = ['patch_embed', 'blocks.', 'cls_token', 'pos_embed', 'norm']
        trainable_keywords = ['mm_proj', 'proj', 'head', 'adapter']
        
        for name, param in model.named_parameters():
            should_freeze = any(kw in name for kw in freeze_keywords)
            should_train = any(kw in name for kw in trainable_keywords)
            
            if should_freeze and not should_train:
                param.requires_grad = False
                frozen_count += 1
        
        return frozen_count
