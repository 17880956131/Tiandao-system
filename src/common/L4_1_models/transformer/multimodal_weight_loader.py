# -*- coding: utf-8 -*-
"""
统一多模态权重加载器

[P171] 支持加载语言、视觉、听觉、世界模型等多种模态的第三方权重
支持双模式：加载第三方权重 / 从零自训练

功能：
1. 统一的多模态权重加载接口
2. 每个模态有专门的权重适配器
3. 配置文件驱动加载
4. 支持冻结/解冻策略
5. 权重版本管理和进化跟踪

使用方式：
    from common.L4_1_models.transformer.multimodal_weight_loader import MultimodalWeightLoader
    
    from common.L3_0_base.config.config_router import get_config_path
    loader = MultimodalWeightLoader(config_path=get_config_path("multimodal_weights"))
    results = loader.load_all(model=whole_brain_model)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import os
import yaml
from common.L4_1_models.transformer.generation_cycle_mixin import (
    GenerationCycleMixin,
)
from common.L4_1_models.transformer.generation_evolution_mixin import (
    GenerationEvolutionMixin,
)
import logging
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field
from common.L1_0_definitions.strict_init import handle_init_error

logger = logging.getLogger(__name__)


@dataclass
class ModalityWeightConfig:
    """单模态权重配置"""
    modality: str  # language / vision / audio / world_model
    enabled: bool = True
    model_path: Optional[str] = None
    model_type: Optional[str] = None  # qwen / llama / vit / whisper / h3 等
    freeze: bool = False  # 是否冻结加载的权重
    num_loops: int = 1  # 循环次数（语言区域）
    extra_config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadResult:
    """单模态加载结果"""
    modality: str
    status: str  # success / skipped / failed
    total_params: int = 0
    loaded_params: int = 0
    skipped_params: int = 0
    mismatched_params: int = 0
    frozen_params: int = 0
    message: str = ""
    details: List[str] = field(default_factory=list)
    
    @property
    def load_rate(self) -> float:
        if self.total_params == 0:
            return 0.0
        return self.loaded_params / self.total_params * 100


class MultimodalWeightLoader(GenerationCycleMixin, GenerationEvolutionMixin):
    """多模态权重加载器（[P189] 支持世代循环加载）"""
    """统一多模态权重加载器
    
    支持加载多种模态的第三方权重到全脑模型的对应区域。
    """
    
    # 支持的模态类型
    SUPPORTED_MODALITIES = {
        'language': {
            'description': '语言区域',
            'default_adapter': 'language',
            'target_attr': 'language_area',
        },
        'vision': {
            'description': '视觉区域',
            'default_adapter': 'vision',
            'target_attr': 'visual_area',
        },
        'audio': {
            'description': '听觉区域',
            'default_adapter': 'audio',
            'target_attr': 'auditory_area',
        },
        'world_model': {
            'description': '世界模型区域',
            'default_adapter': 'world_model',
            'target_attr': 'world_model_area',
        },
    }
    
    def __init__(
        self,
        config_path: Optional[str] = None,
        config_dict: Optional[Dict[str, Any]] = None,
        device: str = 'cpu',
    ):
        """初始化多模态权重加载器
        
        Args:
            config_path: 配置文件路径（YAML）
            config_dict: 配置字典（与config_path二选一）
            device: 设备
        """
        self.device = device
        self.configs: Dict[str, ModalityWeightConfig] = {}
        self.results: Dict[str, LoadResult] = {}
        self._generations_config: list = []
        self._current_generation: int = 0
        self._current_generation_name: str = ""
        
        # 加载配置
        if config_path and os.path.exists(config_path):
            self._load_config_from_file(config_path)
        elif config_dict:
            self._load_config_from_dict(config_dict)
        else:
            logger.warning("No config provided, loader initialized empty")
    
    def _load_config_from_file(self, config_path: str):
        """从YAML文件加载配置"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f) or {}
            self._load_config_from_dict(config)
            logger.info(f"Loaded config from {config_path}")
        except Exception as e:  # noqa: BLE001
            handle_init_error("multimodal_weight_loader", e, logger=logger)
            logger.error(f"Failed to load config from {config_path}: {e}")
    
    def _load_config_from_dict(self, config: Dict[str, Any]):
        """从字典加载配置"""
        multimodal_config = config.get('multimodal_weights', config)
        
        # [P189] 解析世代循环配置（language_generations）
        gen_cfg = multimodal_config.get('language_generations', {})
        if isinstance(gen_cfg, dict) and gen_cfg.get('enabled'):
            self._generations_config = gen_cfg.get('generations', [])
            self._current_generation = int(gen_cfg.get('current_generation', 1))

        for modality, modality_config in multimodal_config.items():
            if modality not in self.SUPPORTED_MODALITIES:
                logger.warning(f"Unsupported modality: {modality}")
                continue
            
            if isinstance(modality_config, dict):
                self.configs[modality] = ModalityWeightConfig(
                    modality=modality,
                    enabled=modality_config.get('enabled', True),
                    model_path=modality_config.get('model_path'),
                    model_type=modality_config.get('model_type'),
                    freeze=modality_config.get('freeze', False),
                    num_loops=modality_config.get('num_loops', 1),
                    extra_config=modality_config.get('extra_config', {}),
                )
    
    def load_all(
        self,
        model: nn.Module,
        verbose: bool = True,
    ) -> Dict[str, LoadResult]:
        """加载所有已配置的模态权重
        
        Args:
            model: 全脑模型（或包含各脑区的模型）
            verbose: 是否打印详细信息
            
        Returns:
            各模态的加载结果
        """
        if verbose:
            print("=" * 60)
            print("多模态权重加载")
            print("=" * 60)
        
        for modality, config in self.configs.items():
            if not config.enabled:
                self.results[modality] = LoadResult(
                    modality=modality,
                    status='skipped',
                    message='Modality disabled in config',
                )
                if verbose:
                    print(f"\n⏭️  {modality}: 已禁用，跳过")
                continue
            
            if not config.model_path or not os.path.exists(config.model_path):
                self.results[modality] = LoadResult(
                    modality=modality,
                    status='skipped',
                    message=f'Model path not found: {config.model_path}',
                )
                if verbose:
                    print(f"\n⏭️  {modality}: 模型文件不存在，跳过 ({config.model_path})")
                continue
            
            if verbose:
                print(f"\n📦 加载 {modality} 权重...")
                print(f"  模型路径: {config.model_path}")
                print(f"  模型类型: {config.model_type}")
                print(f"  冻结权重: {config.freeze}")
            
            result = self._load_modality(model, config, verbose)
            self.results[modality] = result
            
            if verbose:
                if result.status == 'success':
                    print(f"  ✅ 加载成功: {result.load_rate:.1f}% 参数已加载")
                    if result.frozen_params > 0:
                        print(f"  ❄️  已冻结: {result.frozen_params} 参数")
                else:
                    print(f"  ❌ 加载失败: {result.message}")
        
        if verbose:
            self._print_summary()
        
        return self.results
    
    def _load_modality(
        self,
        model: nn.Module,
        config: ModalityWeightConfig,
        verbose: bool,
    ) -> LoadResult:
        """加载单个模态的权重"""
        result = LoadResult(modality=config.modality, status='pending')
        
        try:
            # 获取目标区域
            target_attr = self.SUPPORTED_MODALITIES[config.modality]['target_attr']
            target_model = getattr(model, target_attr, None)
            
            if target_model is None:
                # 尝试直接用model本身（语言区域）
                if config.modality == 'language':
                    target_model = model
                else:
                    result.status = 'failed'
                    result.message = f'Target area not found: {target_attr}'
                    return result
            
            # 根据模态类型选择加载方式
            if config.modality == 'language':
                result = self._load_language_weights(target_model, config, result)
            elif config.modality == 'vision':
                result = self._load_vision_weights(target_model, config, result)
            elif config.modality == 'audio':
                result = self._load_audio_weights(target_model, config, result)
            elif config.modality == 'world_model':
                result = self._load_world_model_weights(target_model, config, result)
            else:
                result.status = 'failed'
                result.message = f'Unsupported modality: {config.modality}'
            
            # 冻结权重
            if config.freeze and result.status == 'success':
                result.frozen_params = self._freeze_loaded_weights(target_model, config)
            
        except Exception as e:  # noqa: BLE001
            handle_init_error("multimodal_weight_loader", e, logger=logger)
            result.status = 'failed'
            result.message = str(e)
            logger.error(f"Failed to load {config.modality} weights: {e}")
        
        return result
    
    def _load_language_weights(
        self,
        model: nn.Module,
        config: ModalityWeightConfig,
        result: LoadResult,
    ) -> LoadResult:
        """加载语言模型权重（支持GGUF/PT/Bin/Safetensors格式）"""
        try:
            # 检查是否是GGUF格式（Ollama模型）
            is_gguf = (
                config.model_path and (
                    config.model_path.endswith('.gguf') or
                    'blobs' in config.model_path or
                    config.extra_config.get('format') == 'gguf'
                )
            )

            if is_gguf:
                # 使用GGUF加载器
                result = self._load_gguf_language_weights(model, config, result)
            else:
                # 使用传统的weight_adapter
                from common.L4_1_models.transformer.weight_adapter import load_pretrained_weights

                load_result = load_pretrained_weights(
                    model=model,
                    weight_path=config.model_path,
                    num_loops=config.num_loops,
                    freeze_base_layers=config.freeze,
                    strict=False,
                    device=self.device,
                )

                result.total_params = load_result.get('total_params', 0)
                result.loaded_params = load_result.get('loaded_params', 0)
                result.skipped_params = load_result.get('skipped_params', 0)
                result.mismatched_params = load_result.get('mismatched_params', 0)
                result.status = 'success'
                result.details = load_result.get('details', [])

        except ImportError as e:
            logger.debug("_load_language_weights 执行失败: %s", e)
            # weight_adapter不可用，尝试直接加载
            result = self._direct_load(model, config, result)
        except Exception as e:  # noqa: BLE001
            handle_init_error("multimodal_weight_loader", e, logger=logger)
            result.status = 'failed'
            result.message = str(e)

        return result

    def _load_gguf_language_weights(
        self,
        model: nn.Module,
        config: ModalityWeightConfig,
        result: LoadResult,
    ) -> LoadResult:
        """加载GGUF格式的语言模型权重（Ollama量化模型）"""
        try:
            from common.L4_1_models.transformer.gguf_weight_loader import GGUFWeightLoader

            gguf_loader = GGUFWeightLoader(config.model_path)

            # 获取元数据
            metadata = gguf_loader.get_metadata()
            result.details.append(f"GGUF模型: {metadata.get('architecture', 'unknown')}, "
                                  f"{metadata.get('num_layers', 0)}层, "
                                f"{metadata.get('hidden_size', 0)}维, "
                                f"量化: {metadata.get('quantization_type', 'unknown')}")

            # 提取权重
            weights = gguf_loader.extract_all_weights()
            result.total_params = sum(p.numel() for p in model.parameters())

            # 确定目标层数
            target_layers = config.extra_config.get('target_layers', None)
            if target_layers is None:
                # 自动检测模型层数
                if hasattr(model, 'n_layers'):
                    target_layers = model.n_layers
                elif hasattr(model, 'config') and hasattr(model.config, 'n_layers'):
                    target_layers = model.config.n_layers
                else:
                    target_layers = metadata.get('num_layers', 12)

            # 映射键名
            mapped = gguf_loader.map_to_whole_brain_keys(weights, target_num_layers=target_layers)

            # 处理词表大小差异（如果有embedding）
            if 'embedding.weight' in mapped and hasattr(model, 'vocab_size'):
                src_emb = mapped['embedding.weight']
                target_vocab = model.vocab_size
                if src_emb.shape[0] != target_vocab:
                    # 创建目标大小的embedding
                    target_emb = torch.randn(target_vocab, src_emb.shape[1]) * 0.02
                    min_rows = min(src_emb.shape[0], target_vocab)
                    target_emb[:min_rows] = src_emb[:min_rows]
                    mapped['embedding.weight'] = target_emb
                    result.details.append(f"词表适配: {src_emb.shape[0]} → {target_vocab} "
                                          f"(加载{min_rows}/{target_vocab})")

            # 加载到模型
            model_state = model.state_dict()
            loaded_params = 0
            mismatched = 0
            loaded_keys = set()

            for key, value in mapped.items():
                if key in model_state:
                    if model_state[key].shape == value.shape:
                        model_state[key] = value
                        loaded_params += value.numel()
                        loaded_keys.add(key)
                    else:
                        mismatched += 1

            model.load_state_dict(model_state)
            result.loaded_params = loaded_params
            result.mismatched_params = mismatched

            # 冻结加载的权重
            if config.freeze:
                frozen_params = 0
                for name, param in model.named_parameters():
                    if name in loaded_keys:
                        param.requires_grad = False
                        frozen_params += param.numel()
                result.frozen_params = frozen_params
                result.details.append(f"冻结参数: {frozen_params:,} "
                                      f"({frozen_params/result.total_params*100:.1f}%)")

            result.status = 'success'
            result.details.append(f"GGUF加载成功: {len(loaded_keys)}/{len(mapped)} 张量")

        except ImportError as e:
            result.status = 'failed'
            result.message = f"GGUF加载器不可用: {e}"
        except Exception as e:  # noqa: BLE001
            handle_init_error("multimodal_weight_loader", e, logger=logger)
            result.status = 'failed'
            result.message = str(e)
            import traceback
            result.details.append(traceback.format_exc())

        return result
    
    def _load_vision_weights(
        self,
        model: nn.Module,
        config: ModalityWeightConfig,
        result: LoadResult,
    ) -> LoadResult:
        """加载视觉模型权重（使用专用适配器）"""
        try:
            from common.L4_1_models.vision.vision_weight_adapter import VisionWeightAdapter
            
            adapter = VisionWeightAdapter(device=self.device)
            vision_result = adapter.load_vision_weights(
                model=model,
                weight_path=config.model_path,
                model_type=config.model_type or 'auto',
                strict=False,
            )
            
            result.total_params = vision_result.total_params
            result.loaded_params = vision_result.loaded_params
            result.skipped_params = vision_result.skipped_params
            result.mismatched_params = vision_result.mismatched_params
            result.status = vision_result.status
            result.message = vision_result.message
            result.details = vision_result.details
            
            # 冻结视觉骨干网络
            if config.freeze and result.status == 'success':
                result.frozen_params = adapter.freeze_vision_backbone(model)
            
        except ImportError as e:
            logger.debug("_load_vision_weights 执行失败: %s", e)
            # 专用适配器不可用，使用通用加载
            result = self._direct_load(model, config, result)
        except Exception as e:  # noqa: BLE001
            handle_init_error("multimodal_weight_loader", e, logger=logger)
            result.status = 'failed'
            result.message = str(e)
        
        return result
    
    def _load_audio_weights(
        self,
        model: nn.Module,
        config: ModalityWeightConfig,
        result: LoadResult,
    ) -> LoadResult:
        """加载听觉模型权重（使用专用适配器）"""
        try:
            from common.L4_1_models.audio.audio_weight_adapter import AudioWeightAdapter
            
            adapter = AudioWeightAdapter(device=self.device)
            
            # 根据配置选择ASR或TTS
            component = config.extra_config.get('component', 'asr')
            if component == 'tts':
                audio_result = adapter.load_tts_weights(
                    model=model,
                    weight_path=config.model_path,
                    model_type=config.model_type or 'auto',
                    strict=False,
                )
            else:
                audio_result = adapter.load_asr_weights(
                    model=model,
                    weight_path=config.model_path,
                    model_type=config.model_type or 'auto',
                    strict=False,
                )
            
            result.total_params = audio_result.total_params
            result.loaded_params = audio_result.loaded_params
            result.skipped_params = audio_result.skipped_params
            result.mismatched_params = audio_result.mismatched_params
            result.status = audio_result.status
            result.message = audio_result.message
            result.details = audio_result.details
            
            # 冻结策略
            if config.freeze and result.status == 'success':
                if component == 'tts':
                    result.frozen_params = adapter.freeze_tts_vocoder(model)
                else:
                    result.frozen_params = adapter.freeze_asr_encoder(model)
            
        except ImportError as e:
            logger.debug("_load_audio_weights 执行失败: %s", e)
            # 专用适配器不可用，使用通用加载
            result = self._direct_load(model, config, result)
        except Exception as e:  # noqa: BLE001
            handle_init_error("multimodal_weight_loader", e, logger=logger)
            result.status = 'failed'
            result.message = str(e)
        
        return result
    
    def _load_world_model_weights(
        self,
        model: nn.Module,
        config: ModalityWeightConfig,
        result: LoadResult,
    ) -> LoadResult:
        """加载世界模型权重"""
        # 世界模型权重加载（待完善，目前使用通用加载）
        return self._direct_load(model, config, result)
    
    def _direct_load(
        self,
        model: nn.Module,
        config: ModalityWeightConfig,
        result: LoadResult,
    ) -> LoadResult:
        """通用直接加载（键名匹配）"""
        try:
            # 加载权重文件
            if config.model_path.endswith(('.pt', '.pth')):
                state_dict = torch.load(config.model_path, map_location=self.device)
            elif config.model_path.endswith('.bin'):
                state_dict = torch.load(config.model_path, map_location=self.device)
            elif config.model_path.endswith('.safetensors'):
                try:
                    from safetensors.torch import load_file
                    state_dict = load_file(config.model_path)
                except ImportError as e:
                    logger.debug("_direct_load 执行失败: %s", e)
                    result.status = 'failed'
                    result.message = 'safetensors not installed'
                    return result
            else:
                result.status = 'failed'
                result.message = f'Unsupported file format: {config.model_path}'
                return result
            
            # 如果是checkpoint格式，提取state_dict
            if isinstance(state_dict, dict) and 'state_dict' in state_dict:
                state_dict = state_dict['state_dict']
            elif isinstance(state_dict, dict) and 'model' in state_dict:
                state_dict = state_dict['model']
            
            # 获取模型的state_dict
            model_state = model.state_dict()
            result.total_params = len(model_state)
            
            # 键名匹配加载
            loaded = 0
            skipped = 0
            mismatched = 0
            
            for key, value in state_dict.items():
                if key in model_state:
                    if model_state[key].shape == value.shape:
                        model_state[key] = value.to(self.device)
                        loaded += 1
                    else:
                        mismatched += 1
                        result.details.append(f"Shape mismatch: {key}")
                else:
                    # 尝试模糊匹配
                    matched = False
                    for model_key in model_state.keys():
                        if key in model_key or model_key in key:
                            if model_state[model_key].shape == value.shape:
                                model_state[model_key] = value.to(self.device)
                                loaded += 1
                                matched = True
                                break
                    if not matched:
                        skipped += 1
            
            # 加载回模型
            model.load_state_dict(model_state, strict=False)
            
            result.loaded_params = loaded
            result.skipped_params = skipped
            result.mismatched_params = mismatched
            result.status = 'success'
            
        except Exception as e:  # noqa: BLE001
            handle_init_error("multimodal_weight_loader", e, logger=logger)
            result.status = 'failed'
            result.message = str(e)
        
        return result
    
    def _freeze_loaded_weights(
        self,
        model: nn.Module,
        config: ModalityWeightConfig,
    ) -> int:
        """冻结已加载的权重（基础层），保留循环/认知层可训练"""
        frozen_count = 0
        
        # 冻结策略：冻结基础层，保留新增层可训练
        freeze_keywords = ['layers.', 'embed_tokens.', 'output_norm.']
        trainable_keywords = ['loop_', 'cognitive_', 'intent_', 'awareness_']
        
        for name, param in model.named_parameters():
            should_freeze = False
            
            # 检查是否应该冻结
            for keyword in freeze_keywords:
                if keyword in name:
                    should_freeze = True
                    break
            
            # 检查是否应该保留可训练
            for keyword in trainable_keywords:
                if keyword in name:
                    should_freeze = False
                    break
            
            if should_freeze:
                param.requires_grad = False
                frozen_count += 1
        
        return frozen_count
    
    def _print_summary(self):
        """打印加载总结"""
        print("\n" + "=" * 60)
        print("加载总结")
        print("=" * 60)
        
        for modality, result in self.results.items():
            if result.status == 'success':
                print(f"✅ {modality}: {result.load_rate:.1f}% 已加载")
            elif result.status == 'skipped':
                print(f"⏭️  {modality}: 跳过 ({result.message})")
            else:
                print(f"❌ {modality}: 失败 ({result.message})")
        
        print("=" * 60)
    
    def get_result(self, modality: str) -> Optional[LoadResult]:
        """获取指定模态的加载结果"""
        return self.results.get(modality)
    
    def get_all_results(self) -> Dict[str, LoadResult]:
        """获取所有加载结果"""
        return self.results
    
    def get_loaded_modalities(self) -> List[str]:
        """获取成功加载的模态列表"""
        return [m for m, r in self.results.items() if r.status == 'success']
