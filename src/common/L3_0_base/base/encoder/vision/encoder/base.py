# -*- coding: utf-8 -*-
"""
视觉编码器基类 - 所有视觉编码模块的基类

提供统一的视觉特征提取接口，支持多模型类型、多后端、特征缓存。
所有视觉编码相关模块都应继承或使用此类。

统一真相源：foundation.L3_0_base.vision_encoder.BaseVisionEncoder
原始实现：tiandao.L4_0_engines.visual.encoder.VisionEncoder（最完整版本）
重复实现：tiandao.L4_1_models.cognitive.vision_encoder.VisionEncoder（几乎完全重复）
"""

import numpy as np
import logging
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field

from common.L3_0_base.cognitive.perception.base_perception import L3CognitivePerceptionBase
from common.L3_0_base.base.perception.perception import PerceptionOutput
from .encoder import BaseEncoder


_logger = logging.getLogger(__name__)
@dataclass
class VisionEncoderConfig:
    """视觉编码器配置"""
    model_type: str = "lightweight"
    device: str = "cpu"
    enable_cache: bool = True
    cache_size: int = 100
    input_size: int = 224
    output_dim: int = 128


@dataclass
class VisionFeature:
    """视觉特征输出"""
    features: List[float] = field(default_factory=list)
    feature_dim: int = 0
    mean_color: tuple = (0, 0, 0)
    brightness: float = 0.0
    contrast: float = 0.0
    resolution: tuple = (0, 0)
    model_type: str = ""
    cache_hit: bool = False


class BaseVisionEncoder(L3CognitivePerceptionBase):
    """视觉编码器基类

    提供统一的视觉特征提取接口：
    - 多模型类型支持（lightweight/medium/full/vit-adala/resnet等）
    - 多后端支持（PyTorch/NumPy）
    - 特征缓存机制
    - 图像预处理

    用法:
        class MyVisionEncoder(BaseVisionEncoder):
            def _build_model(self):
                # 构建具体模型
                return model
    """

    def __init__(self, config: Dict[str, Any] = None):
        config = config or {}
        super().__init__(name="VisionEncoder", config=config)
        self._modality = "vision"

        model_type = config.get("model_type", "lightweight")
        device = config.get("device", "cpu")
        enable_cache = config.get("enable_cache", True)
        cache_size = config.get("cache_size", 100)

        self.model_type = model_type
        self.device = device
        self.enable_cache = enable_cache
        self.cache_size = cache_size
        self.feature_cache: Dict[str, VisionFeature] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.is_initialized = False
        self._torch = None
        self._nn = None
        self._transformers = None
        self.model = None

        self.output_dim = self._get_feature_dim()

    def _get_feature_dim(self) -> int:
        """根据模型类型获取特征维度"""
        feature_dims = {
            "lightweight": 128,
            "medium": 256,
            "full": 512,
            "vit-adala": 768,
            "optimized": 128,
            "resnet50": 2048,
            "resnet34": 512,
            "auto": 512,
        }
        return feature_dims.get(self.model_type, 128)

    def _import_torch(self) -> bool:
        """延迟导入PyTorch"""
        try:
            import torch
            import torch.nn as nn
            self._torch = torch
            self._nn = nn
            return True
        except Exception as e:
            self.logger.debug("PyTorch导入失败: %s", e)
            return False

    def _import_transformers(self) -> bool:
        """导入transformers库"""
        try:
            from transformers import ViTModel, ViTConfig
            self._transformers = {"ViTModel": ViTModel, "ViTConfig": ViTConfig}
            return True
        except Exception as e:
            self.logger.debug("Transformers库导入失败: %s", e)
            return False

    def _resolve_device(self, device: str) -> str:
        """解析运行设备"""
        if self._torch is None:
            self._import_torch()
        if self._torch is None:
            return "cpu"
        if device == "auto":
            # [DeviceRole-P1 2026-08-18] 硬编码设备收口（只认 cuda 不认 xpu）
            from common.L2_0_tools.hardware.device_role import resolve_device_default
            return resolve_device_default(None, "whole_brain.vision_encoder")
        return device

    def _initialize(self):
        """初始化 - 构建模型"""
        self.device = self._resolve_device(self.device)
        self.model = self._build_model()
        self.is_initialized = True
        self.logger.info(
            "视觉编码器初始化完成, 模型类型: %s, 设备: %s, 特征维度: %d",
            self.model_type, self.device, self.output_dim)

    def _build_model(self):
        """构建视觉特征提取模型 - 子类重写

        默认实现返回一个简单的 NumPy 特征提取器。
        """
        class SimpleExtractor:
            def __init__(self, feature_dim):
                self.feature_dim = feature_dim

            def __call__(self, x):
                return np.random.randn(self.feature_dim)

        return SimpleExtractor(self.output_dim)

    def _encode(self, image: np.ndarray) -> PerceptionOutput:
        """编码图像为特征向量

        Args:
            image: 输入图像 (H, W, 3) 或 (H, W)

        Returns:
            PerceptionOutput 编码结果
        """
        if not self.is_initialized:
            self.initialize()

        try:
            if self.enable_cache:
                h = self._get_image_hash(image)
                if h in self.feature_cache:
                    self.cache_hits += 1
                    feat = self.feature_cache[h]
                    feat.cache_hit = True
                    return PerceptionOutput(
                        features=feat.features,
                        confidence=0.9,
                        modality="vision",
                        metadata={"cache_hit": True}
                    )
                self.cache_misses += 1

            processed = self.preprocess_image(image)
            features = self._extract_features(processed)
            # [P306] 灰度图兼容：mean_color需要3个值
            if len(image.shape) == 2:
                _mean_val = int(np.mean(image))
                mean_color = (_mean_val, _mean_val, _mean_val)
            elif image.shape[-1] == 1:
                _mean_val = int(np.mean(image))
                mean_color = (_mean_val, _mean_val, _mean_val)
            else:
                mean_color = tuple(np.mean(image, axis=(0, 1)).astype(int))
            feat = VisionFeature(
                features=features,
                feature_dim=self.output_dim,
                mean_color=mean_color,
                brightness=float(np.mean(image)),
                contrast=float(np.std(image)),
                resolution=image.shape[:2],
                model_type=self.model_type,
            )

            if self.enable_cache:
                if len(self.feature_cache) >= self.cache_size:
                    oldest = next(iter(self.feature_cache))
                    del self.feature_cache[oldest]
                self.feature_cache[h] = feat

            return PerceptionOutput(
                features=features,
                confidence=0.9,
                modality="vision",
                metadata={
                    "feature_dim": self.output_dim,
                    "mean_color": feat.mean_color,
                    "brightness": feat.brightness,
                    "contrast": feat.contrast,
                    "resolution": feat.resolution,
                }
            )
        except Exception as e:
            self.logger.error("特征提取失败: %s", e)
            return PerceptionOutput(
                features=np.zeros(self.output_dim),
                confidence=0.0,
                modality="vision",
                metadata={"error": str(e)}
            )

    def _extract_features(self, processed) -> List[float]:
        """提取特征 - 子类重写具体实现"""
        if self._torch is not None and hasattr(self.model, "forward"):
            with self._torch.no_grad():
                outputs = self.model(processed)
                if hasattr(outputs, "last_hidden_state"):
                    f = outputs.last_hidden_state[:, 0, :]
                else:
                    f = outputs
            return f.cpu().numpy()[0].tolist()
        else:
            result = self.model(processed)
            if isinstance(result, np.ndarray):
                return result.tolist()
            return list(result)

    def preprocess_image(self, image: np.ndarray):
        """预处理图像

        Args:
            image: 输入图像

        Returns:
            预处理后的图像/张量
        """
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[-1] == 1:
            # [P297] 3D单通道(H,W,1) → 重复为3通道，避免归一化广播失败
            image = np.repeat(image, 3, axis=-1)
        elif image.shape[-1] == 4:
            image = image[..., :3]

        height, width = image.shape[:2]
        if height != 224 or width != 224:
            try:
                import cv2
                image = cv2.resize(image, (224, 224))
            except ImportError as e:
                _logger.debug("preprocess_image 操作失败: %s", e)

        # [P306] 最终通道检查：确保归一化前一定是3通道(H,W,3)
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[-1] == 1:
            image = np.repeat(image, 3, axis=-1)
        elif image.shape[-1] == 4:
            image = image[..., :3]
        elif image.shape[-1] != 3:
            image = image[..., :3] if image.shape[-1] >= 3 else np.repeat(image[..., :1], 3, axis=-1)

        image = image / 255.0
        image = (image - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])

        if self._torch is not None:
            tensor = self._torch.tensor(image).permute(2, 0, 1).float()
            tensor = tensor.unsqueeze(0).to(self.device)
            return tensor
        return image

    def _get_image_hash(self, image: np.ndarray) -> str:
        """计算图像哈希值用于缓存"""
        import hashlib
        if hasattr(image, "detach"):  # torch.Tensor → numpy（向后兼容 P687）
            image = image.detach().cpu().numpy()
        return hashlib.md5(image.tobytes()).hexdigest()

    def batch_extract(self, images: List[np.ndarray]) -> List[VisionFeature]:
        """批量提取特征"""
        return [self.encode(img) for img in images]

    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        info = {
            "model_type": self.model_type,
            "device": self.device,
            "feature_dim": self.output_dim,
            "is_initialized": self.is_initialized,
        }
        if self.enable_cache:
            total = self.cache_hits + self.cache_misses
            rate = (self.cache_hits / total * 100) if total > 0 else 0
            info["cache_stats"] = {
                "hits": self.cache_hits,
                "misses": self.cache_misses,
                "hit_rate": rate,
                "cache_size": len(self.feature_cache),
                "max_cache_size": self.cache_size,
            }
        return info

    def clear_cache(self):
        """清除缓存"""
        self.feature_cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0

    def update_model(self, model_type: str):
        """切换模型类型"""
        if model_type != self.model_type:
            self.model_type = model_type
            self.output_dim = self._get_feature_dim()
            self.model = self._build_model()
            self.is_initialized = False
            self.clear_cache()
            self.initialize()

    # ── BaseEncoder 兼容接口 ──

    def get_encoding_dim(self) -> int:
        """BaseEncoder 兼容: 返回编码输出维度"""
        return self.output_dim

    def get_input_modality(self) -> str:
        """BaseEncoder 兼容: 返回输入模态标识"""
        return "vision"

    def encode_to_tensor(self, image: np.ndarray) -> Any:
        """BaseEncoder 兼容: 编码为张量 (返回 numpy 数组)"""
        result = self.encode(image)
        features = result.features if isinstance(result, PerceptionOutput) else result
        if isinstance(features, list):
            return np.array(features)
        return features
