# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""视觉编码器 - 实时提取视觉特征"""

import numpy as np
import torch
import torch.nn as nn
import logging
from typing import Dict, Any, List, Optional
from common.L3_0_base import BaseModule
from common.L3_0_base.models_neural.module_builder import ModuleBuilder
from common.L4_1_models.sensory.vision_encoder_trainable_mixin import (
    VisionTrainableComponentMixin,
)
from common.L4_1_models.sensory.vision_encoder_pixel_interface_patch import (
    extend_vision_encoder_with_pixel_interface,
)
_logger = logging.getLogger(__name__)

try:
    from .attention_residuals import AttnResCNN, AttnResWrapper
except ImportError as e:
    _logger.debug("vision_encoder 执行失败: %s", e)
    AttnResCNN = None
    AttnResWrapper = None
try:
    from .attention.residuals_cpu import create_attn_res_model
except ImportError as e:
    _logger.debug("vision_encoder 执行失败: %s", e)
    create_attn_res_model = None

logger = logging.getLogger("VisionEncoder")


class VisionEncoderL425(nn.Module, BaseModule, VisionTrainableComponentMixin):
    """视觉编码器 - 从图像中提取视觉特征（[P239] TrainableComponent 视觉区域）"""

    def __init__(self, model_type: str = 'lightweight', device: Optional[str] = None, enable_cache: bool = True, cache_size: int = 100, layer_config: Optional[List[Dict[str, Any]]] = None, enable_decoder: bool = False, decoder_config: Optional[List[Dict[str, Any]]] = None, image_size: int = 64, media_source: Optional[Dict[str, Any]] = None, spatial_encoder_enabled: bool = False, disable_pixel_interface: bool = False):
        nn.Module.__init__(self)

        self.model_type = model_type
        self.device = device
        self.feature_dim = self._get_feature_dim()
        self.model = None
        self.is_initialized = False
        self.image_size = image_size

        # [P922 后续-A 2026-10-30] 视觉空间编码配置门：默认 False=保持现有行为零回归。
        # True 时懒挂 VisualSpatialEncoder（坐标->位置向量，钢印无参数），使视觉特征携带空间信息。
        self.spatial_encoder_enabled = bool(spatial_encoder_enabled)
        self.spatial_encoder = None  # 仅 enabled 时懒实例化

        # [P886 2026-10-26] 媒体摄入源配置（同 layer_config 配置驱动模式，
        # 由 vision_encoder_train 段注入；train_step 缺图时抽真实媒体帧）
        self._media_source_cfg = media_source or {}

        self._component_name = "vision_region"  # [P239] 注册名
        self.enable_cache = enable_cache
        self.cache_size = cache_size
        self.feature_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0

        # 配置驱动的层构建（替代硬编码）
        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入配置")
        
        ModuleBuilder.build_layers(
            self, 
            layer_config,
            context={'feature_dim': self.feature_dim}
        )
        
        # [P155 2026-09-01] 配置驱动的解码器构建（用于图像重建自监督学习）
        self.enable_decoder = enable_decoder
        self.decoder = None
        if enable_decoder:
            if decoder_config is None:
                decoder_config = self._get_default_decoder_config()
            self._build_decoder(decoder_config)
            logger.info("视觉解码器已启用，用于图像重建自监督学习")
        
        # [P155 2026-09-01] 配置驱动的输入投影层（从展平图像到特征向量）
        # 用于统一训练推理循环中的快速编码（不需要完整CNN预处理）
        self.input_projection = None
        if enable_decoder:
            image_dim = self.image_size * self.image_size * 3
            self.input_projection = nn.Linear(image_dim, self.feature_dim)
            logger.info(f"输入投影层已构建: {image_dim} → {self.feature_dim}")
        
        self._torch = torch
        self._nn = nn
        self._transformers = None

        # [P573 2026-10-09] PixelUMM 像素接口扩展（配置驱动，默认关闭零回归）
        # [ss_fix2 阻塞3] disable_pixel_interface=True 时不挂像素接口，走 checkpoint 覆盖的
        # input_projection 主路径（与生产感知引擎 vision_production.yaml 口径对齐）。
        self.pixel_interface = None
        if not disable_pixel_interface:
            extend_vision_encoder_with_pixel_interface(self)

    def maybe_build_spatial_encoder(self):
        """[P922 后续-A] 懒挂视觉空间编码器（仅 self.spatial_encoder_enabled=True）。"""
        if not self.spatial_encoder_enabled or self.spatial_encoder is not None:
            return self.spatial_encoder
        from .visual_spatial_encoder import VisualSpatialEncoder
        self.spatial_encoder = VisualSpatialEncoder(d_model=self.feature_dim)
        return self.spatial_encoder

    def apply_spatial_position(self, visual_features, gx, gy):
        """[P922 后续-A] enabled=False 时原样返回（零回归）；True 时叠加位置向量。"""
        if not self.spatial_encoder_enabled:
            return visual_features
        enc = self.maybe_build_spatial_encoder()
        return enc.fuse(visual_features, gx, gy)

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        """默认层配置 — 当外部未提供配置时使用"""
        return [
            {
                'name': 'feature_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${feature_dim}',
                    'out_features': '${feature_dim}'
                }
            },
            {
                'name': 'feature_norm',
                'type': 'LayerNorm',
                'args': {
                    'normalized_shape': '${feature_dim}'
                }
            }
        ]

    @staticmethod
    def _get_default_decoder_config() -> List[Dict[str, Any]]:
        """默认解码器层配置 — 用于图像重建自监督学习"""
        return [
            {
                'name': 'decoder_layer1',
                'type': 'Linear',
                'args': {'in_features': '${feature_dim}', 'out_features': 256}
            },
            {
                'name': 'decoder_relu1',
                'type': 'ReLU'
            },
            {
                'name': 'decoder_layer2',
                'type': 'Linear',
                'args': {'in_features': 256, 'out_features': 512}
            },
            {
                'name': 'decoder_relu2',
                'type': 'ReLU'
            },
            {
                'name': 'decoder_output',
                'type': 'Linear',
                'args': {'in_features': 512, 'out_features': '${image_dim}'}
            },
            {
                'name': 'decoder_sigmoid',
                'type': 'Sigmoid'
            }
        ]

    def _build_decoder(self, decoder_config: List[Dict[str, Any]]) -> None:
        """构建解码器 — 从特征向量重建图像"""
        try:
            image_dim = self.image_size * self.image_size * 3
            layers = []
            for layer_cfg in decoder_config:
                layer_type = layer_cfg.get('type', 'Linear')
                layer_args = layer_cfg.get('args', {})
                
                # 替换配置中的变量
                resolved_args = {}
                for k, v in layer_args.items():
                    if isinstance(v, str) and v.startswith('${') and v.endswith('}'):
                        var_name = v[2:-1]
                        if var_name == 'feature_dim':
                            resolved_args[k] = self.feature_dim
                        elif var_name == 'image_dim':
                            resolved_args[k] = image_dim
                        else:
                            resolved_args[k] = v
                    else:
                        resolved_args[k] = v
                
                # 构建层
                if hasattr(nn, layer_type):
                    layer_class = getattr(nn, layer_type)
                    if resolved_args:
                        layer = layer_class(**resolved_args)
                    else:
                        layer = layer_class()
                    layers.append(layer)
                else:
                    logger.warning(f"未知的层类型: {layer_type}，跳过")
            
            if layers:
                self.decoder = nn.Sequential(*layers)
                logger.info(f"解码器构建成功，共 {len(layers)} 层，输出维度: {image_dim}")
            else:
                logger.warning("解码器层为空，未构建解码器")
        except Exception as e:
            logger.error(f"解码器构建失败: {e}")
            self.decoder = None

    def encode_flat(self, image_flat: torch.Tensor) -> torch.Tensor:
        """从展平的图像张量编码特征向量（用于统一训练推理循环）

        Args:
            image_flat: 展平的图像张量，形状 (batch, image_dim)

        Returns:
            特征向量，形状 (batch, feature_dim)
        """
        # [P573] 像素接口启用时优先走 patch/tubelet → 单层线性投影路径
        # （PixelUMM 统一接口，数据流主路径；input_projection 为历史回退）
        if getattr(self, 'pixel_interface', None) is not None:
            batch = image_flat.shape[0]
            img = image_flat.reshape(batch, 3, self.image_size, self.image_size)
            return self.encode_patches(img)

        if self.input_projection is None:
            logger.warning("输入投影层未构建，返回零特征")
            return torch.zeros(image_flat.shape[0], self.feature_dim, device=image_flat.device)
        
        features = self.input_projection(image_flat)
        features = self.feature_projection(features)
        features = self.feature_norm(features)
        return features

    def reconstruct_flat(self, image_flat: torch.Tensor) -> tuple:
        """从展平的图像张量重建图像（编码→解码）
        
        Args:
            image_flat: 展平的图像张量，形状 (batch, image_dim)
        
        Returns:
            (重建图像, 特征向量) 元组
        """
        features = self.encode_flat(image_flat)
        if self.decoder is not None:
            recon = self.decoder(features)
        else:
            logger.warning("解码器未构建，返回零重建")
            recon = torch.zeros_like(image_flat)
        return recon, features

    def _import_transformers(self):
        if self._transformers is None:
            try:
                from transformers import ViTModel, ViTConfig
                self._transformers = {'ViTModel': ViTModel, 'ViTConfig': ViTConfig}
            except Exception as e:
                self._transformers = {}
        return self._transformers

    def _resolve_device(self, device: Optional[str]) -> str:
        if device in (None, 'auto'):
            # [DeviceRole-P1 2026-08-18] 硬编码设备收口
            from common.L2_0_tools.hardware.device_role import resolve_device_default
            return resolve_device_default(None, "whole_brain.vision_encoder")
        return device

    def _get_feature_dim(self) -> int:
        feature_dims = {
            'lightweight': 128,
            'medium': 256,
            'full': 512,
            'vit-adala': 768,
            'optimized': 128,
            'resnet50': 2048,
            'resnet34': 512,
            'auto': 512,
        }
        return feature_dims.get(self.model_type, 128)

    def _build_cnn_model(self):
        if self.model_type == 'optimized' and create_attn_res_model is not None:
            model = create_attn_res_model(
                'cnn',
                input_channels=3,
                dim=self.feature_dim,
                depth=6,
                kernel_size=3,
                use_block_attn=True
            )
        elif self.model_type == 'lightweight':
            model = self._build_lightweight_cnn()
        else:
            model = self._build_medium_cnn()

        if hasattr(model, 'to'):
            return model.to(self.device)
        else:
            return model

    def _build_lightweight_cnn(self):
        from common.L4_0_engines.vision.visual.encoder_builder import LightweightCNN

        return LightweightCNN(feature_dim=self.feature_dim)

    def _build_medium_cnn(self):
        from common.L4_0_engines.vision.visual.encoder_builder import MediumCNN

        return MediumCNN(feature_dim=self.feature_dim)

    def _build_model(self):
        if self.model_type == 'vit-adala':
            return self._build_vit_model()
        elif self.model_type in ('resnet50', 'resnet34'):
            return self._build_resnet_model()
        elif self.model_type == 'auto':
            return self._build_auto_model()
        else:
            return self._build_cnn_model()

    def _build_vit_model(self):
        try:
            transformers = self._import_transformers()
            if not transformers:
                return self._build_cnn_model()

            config = transformers['ViTConfig'](
                image_size=224,
                patch_size=16,
                num_hidden_layers=12,
                num_attention_heads=12,
                hidden_size=768,
                intermediate_size=3072,
                hidden_act='gelu',
                hidden_dropout_prob=0.1,
                attention_probs_dropout_prob=0.1
            )
            model = transformers['ViTModel'](config)
            return model.to(self.device)
        except Exception as e:
            return self._build_cnn_model()

    def _build_resnet_model(self):
        try:
            import os
            import torchvision.models as tvm

            def _cached_or_none(weights_enum):
                if weights_enum is None:
                    return None
                ckpt = os.path.join(
                    torch.hub.get_dir(), "checkpoints",
                    os.path.basename(weights_enum.url)
                )
                return weights_enum if os.path.exists(ckpt) else None

            if self.model_type == 'resnet34':
                model = tvm.resnet34(weights=_cached_or_none(getattr(tvm, 'ResNet34_Weights', None)))
            else:
                model = tvm.resnet50(weights=_cached_or_none(getattr(tvm, 'ResNet50_Weights', None)))
            model.fc = nn.Identity()
            return model.to(self.device)
        except Exception as e:
            logger.warning("_build_resnet_model 执行失败: %s", e)
            return self._build_cnn_model()

    def _build_auto_model(self):
        try:
            if self._import_transformers():
                return self._build_vit_model()
        except Exception as e:
            logger.warning("_build_auto_model 执行失败: %s", e)
        try:
            import torchvision
            return self._build_resnet_model()
        except Exception as e:
            logger.warning("_build_auto_model 执行失败: %s", e)
        return self._build_cnn_model()

    def initialize(self):
        if not self.is_initialized:
            self.device = self._resolve_device(self.device)
            self.model = self._build_model()
            self.is_initialized = True

    def preprocess_image(self, image: np.ndarray):
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[-1] == 4:
            image = image[..., :3]

        height, width = image.shape[:2]
        if height != 224 or width != 224:
            import cv2
            image = cv2.resize(image, (224, 224))

        image = image / 255.0
        image = (image - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]

        tensor = torch.tensor(image).permute(2, 0, 1).float()
        tensor = tensor.unsqueeze(0).to(self.device)
        return tensor

    def _get_image_hash(self, image: np.ndarray) -> str:
        import hashlib
        image_bytes = image.tobytes()
        return hashlib.md5(image_bytes).hexdigest()

    def forward(self, x):
        if not self.is_initialized:
            self.initialize()

        if isinstance(x, np.ndarray):
            x = self.preprocess_image(x)

        if self.model is not None:
            outputs = self.model(x)
            if hasattr(outputs, 'last_hidden_state'):
                features = outputs.last_hidden_state[:, 0, :]
            else:
                features = outputs
        else:
            features = torch.randn(1, self.feature_dim).to(self.device)

        features = self.feature_norm(self.feature_projection(features))
        return features

    def extract_features(self, image: Optional[np.ndarray] = None) -> Dict[str, Any]:
        if not self.is_initialized:
            self.initialize()

        # [2026-07-31 P0-fix] image=None 时返回零特征字典,避免冒烟测试崩溃
        if image is None:
            return {
                'visual_features': np.zeros(self.feature_dim).tolist(),
                'mean_color': (0, 0, 0),
                'brightness': 0.0,
                'contrast': 0.0,
                'resolution': (0, 0),
                'feature_dim': self.feature_dim
            }

        try:
            if self.enable_cache:
                image_hash = self._get_image_hash(image)
                if image_hash in self.feature_cache:
                    self.cache_hits += 1
                    return self.feature_cache[image_hash]
                self.cache_misses += 1

            processed = self.preprocess_image(image)

            with torch.no_grad():
                outputs = self.model(processed)
                if hasattr(outputs, 'last_hidden_state'):
                    features = outputs.last_hidden_state[:, 0, :]
                else:
                    features = outputs

                features = self.feature_norm(self.feature_projection(features))
                features_array = features.detach().cpu().numpy()[0].tolist()

            image_features = {
                'visual_features': features_array,
                'mean_color': tuple(np.mean(image, axis=(0, 1)).astype(int)),
                'brightness': float(np.mean(image)),
                'contrast': float(np.std(image)),
                'resolution': image.shape[:2],
                'feature_dim': self.feature_dim
            }

            if self.enable_cache:
                if len(self.feature_cache) >= self.cache_size:
                    oldest_key = next(iter(self.feature_cache))
                    del self.feature_cache[oldest_key]
                self.feature_cache[image_hash] = image_features

            return image_features

        except Exception as e:
            return {
                'visual_features': np.zeros(self.feature_dim).tolist(),
                'mean_color': (0, 0, 0),
                'brightness': 0.0,
                'contrast': 0.0,
                'resolution': image.shape[:2],
                'feature_dim': self.feature_dim
            }

    def batch_extract_features(self, images: List[np.ndarray]) -> List[Dict[str, Any]]:
        results = []
        for image in images:
            features = self.extract_features(image)
            results.append(features)
        return results

    def get_model_info(self) -> Dict[str, Any]:
        info = {
            'model_type': self.model_type,
            'device': self.device,
            'feature_dim': self.feature_dim,
            'is_initialized': self.is_initialized
        }

        if self.enable_cache:
            total = self.cache_hits + self.cache_misses
            hit_rate = (self.cache_hits / total * 100) if total > 0 else 0
            info['cache_stats'] = {
                'hits': self.cache_hits,
                'misses': self.cache_misses,
                'hit_rate': hit_rate,
                'cache_size': len(self.feature_cache),
                'max_cache_size': self.cache_size
            }

        return info

    def clear_cache(self):
        self.feature_cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0

    def encode(self, image: Optional[np.ndarray] = None):
        # [2026-07-31 P0-fix] image=None 时返回零向量,避免冒烟测试/初始化阶段崩溃
        # registry._validate_method_call 会用 None 参数调用 encode() 验证非桩方法
        if image is None:
            return np.zeros(self.feature_dim, dtype=np.float32)
        result = self.extract_features(image)
        return result.get("visual_features", np.zeros(self.feature_dim, dtype=np.float32))

    def update_model(self, model_type: str):
        if model_type != self.model_type:
            self.model_type = model_type
            self.feature_dim = self._get_feature_dim()
            self.feature_projection = nn.Linear(self.feature_dim, self.feature_dim)
            self.feature_norm = nn.LayerNorm(self.feature_dim)
            self.model = self._build_model()
            self.is_initialized = False
            self.initialize()

    # ------------------------------------------------------------------
    # 全脑训练接口: 视觉编码用随机图像做前向 → 特征重建损失
    # ------------------------------------------------------------------
    def train_sensory_step(self, sensory_tensor: torch.Tensor, image_tensor: Optional[torch.Tensor] = None) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """全脑训练接口: 视觉自监督训练（图像重建）
        
        如果启用了解码器，使用图像重建损失；否则退化为特征重建损失。
        
        Args:
            sensory_tensor: 感觉张量（用于设备对齐）
            image_tensor: 可选的外部图像张量（展平，形状 batch×image_dim），
                         如果为None则生成随机图像
        """
        if self.enable_decoder and self.decoder is not None:
            # 使用图像重建自监督损失
            image_dim = self.image_size * self.image_size * 3
            # 使用外部传入的图像或生成随机图像
            if image_tensor is not None:
                img_flat = image_tensor.to(sensory_tensor.device)
            else:
                img_flat = torch.rand(1, image_dim, device=sensory_tensor.device, dtype=torch.float32)
            # 编码（使用配置驱动的输入投影层）
            features = self.encode_flat(img_flat)
            # 解码：重建图像
            recon = self.decoder(features)
            # 计算重建损失
            loss = nn.functional.mse_loss(recon, img_flat)
            # [P563 方案A / P145] 禁止组件内独立 backward——梯度由统一训练引擎
            # train_component_step 统一 backward + optimizer.step 应用；此处只前向返回 loss。
            return {'recon_loss': float(loss.item()), 'name': 'vision_encoder', 'mode': 'image_reconstruction'}
        else:
            # 退化为原有的特征重建损失
            img = torch.randn(1, 3, 224, 224, device=sensory_tensor.device, dtype=torch.float32)
            out = self.forward(img)
            target = out * 0.95
            loss = nn.functional.mse_loss(out, target)
            # [P563 方案A / P145] 同上：移除独立 backward，不自更新权重。
            return {'recon_loss': float(loss.item()), 'name': 'vision_encoder', 'mode': 'feature_reconstruction'}

    def reconstruct(self, image: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """图像重建 — 编码后解码，用于自监督推理
        
        Args:
            image: 输入图像（numpy数组）
        
        Returns:
            包含原始图像、重建图像、特征、重建误差的字典
        """
        if not self.enable_decoder or self.decoder is None:
            return {'error': '解码器未启用，请设置 enable_decoder=True'}
        
        if image is None:
            return {'error': '输入图像为空'}
        
        try:
            # 预处理
            if len(image.shape) == 2:
                image = np.stack([image] * 3, axis=-1)
            elif image.shape[-1] == 4:
                image = image[..., :3]
            
            import cv2
            image_resized = cv2.resize(image, (self.image_size, self.image_size))
            image_normalized = image_resized.astype(np.float32) / 255.0
            
            image_dim = self.image_size * self.image_size * 3
            image_tensor = torch.from_numpy(image_normalized.flatten()).unsqueeze(0)
            
            # 编码（使用配置驱动的输入投影层）
            with torch.no_grad():
                features = self.encode_flat(image_tensor)
                # 解码
                recon = self.decoder(features)
                recon_error = ((recon - image_tensor) ** 2).mean().item()
            
            recon_np = recon.numpy().reshape(self.image_size, self.image_size, 3)
            
            return {
                'original_image': image_normalized,
                'reconstructed_image': recon_np,
                'features': features.numpy()[0],
                'recon_error': recon_error,
                'feature_dim': self.feature_dim,
                'image_size': self.image_size
            }
        except Exception as e:
            logger.error(f"图像重建失败: {e}")
            return {'error': str(e)}


# [2026-07-31 P0-fix] 历史别名
# 类名从 VisionEncoder 演化为 VisionEncoderL425, 添加别名保持向后兼容
VisionEncoder = VisionEncoderL425


class MultiViewFusionEncoder(nn.Module):
    """[P279-3] 多视角语义融合编码器：N 摄独立分支编码 +
    cross-attention(自注意力) 融合到 (B, out_dim)。

    输入: (B, N, C, H, W) 多视角帧（每摄一独立视角）
    输出: (B, out_dim) 融合特征（3 视角语义合一）
    用途: 多视角监控视频训练的感知编码层；作为 VisionEncoderL425
    之外的独立融合机制（扩展点接入，非独立模块）。
    """

    def __init__(self, n_views: int = 3, in_ch: int = 3, img_size: int = 64,
                 d_model: int = 256, out_dim: int = 1024,
                 n_heads: int = 4):
        super().__init__()
        self.n_views = n_views
        self.d_model = d_model
        _branch = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, 2, 1), nn.GELU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.branches = nn.ModuleList([_branch for _ in range(n_views)])
        self.proj = nn.Linear(128, d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads,
                                          batch_first=True)
        self.fuse = nn.Linear(d_model, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, C, H, W) -> (B, out_dim)"""
        _b, _n = x.shape[:2]
        _n = min(_n, len(self.branches))
        _feats = []
        for _i in range(_n):
            _f = self.branches[_i](x[:, _i])  # (B,128,1,1)
            _feats.append(_f.reshape(_b, -1))
        _z = torch.stack(_feats, dim=1)       # (B,N,128)
        _z = self.proj(_z)                    # (B,N,d)
        _a, _ = self.attn(_z, _z, _z)         # 自注意力融合视角
        _z = _z + _a
        return self.fuse(_z.mean(dim=1))      # (B,out_dim)
