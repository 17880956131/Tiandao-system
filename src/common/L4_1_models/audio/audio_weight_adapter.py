# -*- coding: utf-8 -*-
"""
听觉权重适配器 — 支持Whisper/TTS等听觉模型权重加载

[P171] 专门用于听觉区域的第三方权重加载和适配
支持：
- Whisper (ASR语音识别)
- ParaSpeech / VITS (TTS语音合成)
- Wav2Vec2 (语音表征)
- 通用音频编码器

键名映射规则：
  Whisper: encoder.conv1 → audio_encoder.conv1, encoder.layers → audio_encoder.layers
  Wav2Vec2: feature_extractor → audio_encoder.feature_extractor, encoder → audio_encoder.transformer
"""
from __future__ import annotations

import torch
import torch.nn as nn
import logging
from typing import Optional, Dict, Any, Tuple, List
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class AudioLoadResult:
    """听觉权重加载结果"""
    status: str = 'pending'
    total_params: int = 0
    loaded_params: int = 0
    skipped_params: int = 0
    mismatched_params: int = 0
    model_type: str = 'unknown'
    component: str = 'asr'  # asr / tts / encoder
    message: str = ''
    details: List[str] = field(default_factory=list)
    
    @property
    def load_rate(self) -> float:
        if self.total_params == 0:
            return 0.0
        return self.loaded_params / self.total_params * 100


class AudioWeightAdapter:
    """听觉权重适配器
    
    支持多种听觉模型权重格式的加载和适配。
    分为ASR（语音识别）和TTS（语音合成）两个组件。
    """
    
    SUPPORTED_TYPES = ['whisper', 'wav2vec2', 'paraspeech', 'vits', 'generic']
    
    # Whisper键名映射
    WHISPER_KEY_MAPPING = {
        'encoder.conv1': 'audio_encoder.conv1',
        'encoder.conv2': 'audio_encoder.conv2',
        'encoder.layers.': 'audio_encoder.layers.',
        'encoder.layer_norm': 'audio_encoder.layer_norm',
        'decoder.embed_tokens': 'decoder.embed_tokens',
        'decoder.layers.': 'decoder.layers.',
        'decoder.layer_norm': 'decoder.layer_norm',
    }
    
    # Wav2Vec2键名映射
    WAV2VEC2_KEY_MAPPING = {
        'feature_extractor.conv_layers.': 'audio_encoder.feature_extractor.',
        'feature_projection.layer_norm': 'audio_encoder.feature_projection.layer_norm',
        'feature_projection.projection': 'audio_encoder.feature_projection.projection',
        'encoder.layers.': 'audio_encoder.transformer.layers.',
        'encoder.layer_norm': 'audio_encoder.transformer.layer_norm',
    }
    
    def __init__(self, device: str = 'cpu'):
        self.device = device
    
    def load_asr_weights(
        self,
        model: nn.Module,
        weight_path: str,
        model_type: str = 'auto',
        strict: bool = False,
    ) -> AudioLoadResult:
        """加载ASR（语音识别）权重"""
        result = self._load_audio_weights(
            model=model,
            weight_path=weight_path,
            model_type=model_type,
            component='asr',
            strict=strict,
        )
        return result
    
    def load_tts_weights(
        self,
        model: nn.Module,
        weight_path: str,
        model_type: str = 'auto',
        strict: bool = False,
    ) -> AudioLoadResult:
        """加载TTS（语音合成）权重"""
        result = self._load_audio_weights(
            model=model,
            weight_path=weight_path,
            model_type=model_type,
            component='tts',
            strict=strict,
        )
        return result
    
    def _load_audio_weights(
        self,
        model: nn.Module,
        weight_path: str,
        model_type: str,
        component: str,
        strict: bool,
    ) -> AudioLoadResult:
        """加载听觉模型权重（内部方法）"""
        result = AudioLoadResult(component=component)
        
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
            
            logger.info(f"Detected audio model type: {model_type} ({component})")
            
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
            logger.error(f"Failed to load audio weights: {e}")
        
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
                elif 'encoder' in state_dict and isinstance(state_dict['encoder'], dict):
                    # Whisper格式
                    pass
            
            return state_dict
            
        except Exception as e:
            logger.error(f"Failed to load weight file: {e}")
            return None
    
    def _detect_model_type(self, state_dict: Dict[str, torch.Tensor]) -> str:
        """自动检测模型类型"""
        keys = list(state_dict.keys())
        
        # Whisper检测
        if any('encoder.conv1' in k or 'encoder.layers' in k for k in keys):
            return 'whisper'
        
        # Wav2Vec2检测
        if any('feature_extractor' in k or 'feature_projection' in k for k in keys):
            return 'wav2vec2'
        
        # VITS/ParaSpeech检测
        if any('decoder' in k and 'upsample' in k for k in keys):
            return 'vits'
        
        return 'generic'
    
    def _get_key_mapping(self, model_type: str) -> Dict[str, str]:
        """获取键名映射"""
        if model_type == 'whisper':
            return self.WHISPER_KEY_MAPPING
        elif model_type == 'wav2vec2':
            return self.WAV2VEC2_KEY_MAPPING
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
        
        # 构建反向映射
        reverse_mapping = {}
        for pretrained_key, model_key in key_mapping.items():
            if pretrained_key.endswith('.'):
                for pk in pretrained_state.keys():
                    if pk.startswith(pretrained_key):
                        suffix = pk[len(pretrained_key):]
                        reverse_mapping[pk] = model_key + suffix
            else:
                reverse_mapping[pretrained_key] = model_key
        
        # 加载权重
        for pretrained_key, pretrained_value in pretrained_state.items():
            model_key = reverse_mapping.get(pretrained_key, pretrained_key)
            
            if model_key in model_state:
                if model_state[model_key].shape == pretrained_value.shape:
                    model_state[model_key] = pretrained_value.to(self.device)
                    loaded += 1
                else:
                    mismatched += 1
            else:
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
            if target_key in model_key or model_key in target_key:
                if model_state[model_key].shape == value.shape:
                    model_state[model_key] = value.to(self.device)
                    return True
        return False
    
    def freeze_asr_encoder(self, model: nn.Module) -> int:
        """冻结ASR编码器，保留解码器可训练"""
        frozen_count = 0
        freeze_keywords = ['audio_encoder', 'feature_extractor', 'conv']
        trainable_keywords = ['decoder', 'head', 'adapter']
        
        for name, param in model.named_parameters():
            should_freeze = any(kw in name for kw in freeze_keywords)
            should_train = any(kw in name for kw in trainable_keywords)
            
            if should_freeze and not should_train:
                param.requires_grad = False
                frozen_count += 1
        
        return frozen_count
    
    def freeze_tts_vocoder(self, model: nn.Module) -> int:
        """冻结TTS声码器，保留声学模型可训练"""
        frozen_count = 0
        freeze_keywords = ['vocoder', 'upsample', 'postnet']
        trainable_keywords = ['encoder', 'decoder', 'duration', 'pitch']
        
        for name, param in model.named_parameters():
            should_freeze = any(kw in name for kw in freeze_keywords)
            should_train = any(kw in name for kw in trainable_keywords)
            
            if should_freeze and not should_train:
                param.requires_grad = False
                frozen_count += 1
        
        return frozen_count
