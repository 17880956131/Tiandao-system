# -*- coding: utf-8 -*-
from common.L3_0_base import BaseModule
"""视觉编码器 - 子模块2


支持 lightweight / medium / full / vit-adala / optimized 模型。
支持 PyTorch / NumPy 双后端，支持特征缓存。
"""

import numpy as np

from common.L4_0_engines.vision.visual.encoder_builder import build_model


class VisionEncoderVisual(BaseModule):
    """视觉编码器 - 实时提取视觉特征"""

    def __init__(self, model_type='lightweight', device=None,
                 enable_cache=True, cache_size=100):
        # [DeviceRole-B3] 存量硬编码收口：设备默认参数 → 角色注册表（percept_encoders）
        # 显式 device 仍尊重调用方；缺省按注册表解析（当前为 cpu，零回归）。
        from common.L2_0_tools.hardware.device_role import resolve_device_default
        self.model_type = model_type
        self.device = resolve_device_default(device, "training.percept_encoders")
        self.feature_dim = self._get_feature_dim()
        self.model = None
        self.is_initialized = False
        self._torch = None
        self._nn = None
        self.enable_cache = enable_cache
        self.cache_size = cache_size
        self.feature_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0

    def _import_torch(self):
        try:
            import torch
            self._torch = torch
            import torch.nn as nn
            self._nn = nn
            return True
        except Exception as e:
            print(f"PyTorch导入失败: {e}")
            return False

    def _resolve_device(self, device):
        if self._torch is None:
            self._import_torch()
        if self._torch is None:
            return 'cpu'
        if device == 'auto':
            # [DeviceRole-P1 2026-08-18] 硬编码设备收口（只认 cuda 不认 xpu）
            from common.L2_0_tools.hardware.device_role import resolve_device_default
            return resolve_device_default(None, 'whole_brain.vision_encoder')
        return device

    def _get_feature_dim(self):
        return {'lightweight': 128, 'medium': 256, 'full': 512,
                'vit-adala': 768, 'optimized': 128}.get(self.model_type, 128)

    def initialize(self):
        if not self.is_initialized:
            self.device = self._resolve_device(self.device)
            self.model = self._build_model()
            self.is_initialized = True

    def _build_model(self):
        return build_model(self)

    def preprocess_image(self, image):
        # [P306] 健壮的通道检查：确保最终是3通道(H,W,3)
        if image is None:
            raise ValueError("image is None")
        if len(image.shape) == 1:
            # [P306] 1D数组(特征向量) → 视为已提取特征，构造伪图像
            # 将特征向量reshape为近似正方形的2D数组，再重复为3通道
            feat_len = image.shape[0]
            side = int(np.ceil(np.sqrt(feat_len)))
            padded = np.zeros(side * side, dtype=image.dtype)
            padded[:feat_len] = image
            image = padded.reshape(side, side)
            image = np.stack([image] * 3, axis=-1)
        elif len(image.shape) == 2:
            # 2D灰度图(H,W) → 重复为3通道
            image = np.stack([image] * 3, axis=-1)
        elif len(image.shape) == 3:
            if image.shape[-1] == 1:
                # 单通道(H,W,1) → 重复为3通道
                image = np.repeat(image, 3, axis=-1)
            elif image.shape[-1] == 4:
                # 4通道RGBA → 取前3通道RGB
                image = image[..., :3]
            elif image.shape[-1] != 3:
                # 其他通道数 → 取前3通道或重复
                if image.shape[-1] > 3:
                    image = image[..., :3]
                else:
                    image = np.repeat(image[..., :1], 3, axis=-1)
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")
        # 最终确认是3通道
        if len(image.shape) != 3 or image.shape[-1] != 3:
            raise ValueError(f"After channel conversion, expected (H,W,3), got {image.shape}")
        # [P687对称] preprocess_image 入口统一 torch.Tensor→numpy HWC，与 _get_image_hash 对齐
        if hasattr(image, "detach"):
            image = image.detach().cpu().numpy()
        if image.ndim == 3 and image.shape[0] == 3 and image.shape[-1] != 3:
            # CHW (3,H,W) → HWC (H,W,3)
            image = image.transpose(1, 2, 0)
        if image.shape[0] != 224 or image.shape[1] != 224:
            import cv2
            image = cv2.resize(image, (224, 224))
        image = image / 255.0
        image = (image - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        if self._torch is not None:
            t = self._torch.tensor(image).permute(2, 0, 1).float()
            return t.unsqueeze(0).to(self.device)
        return image

    def extract_features(self, image):
        if not self.is_initialized:
            self.initialize()
        try:
            if self.enable_cache:
                h = self._get_image_hash(image)
                if h in self.feature_cache:
                    self.cache_hits += 1
                    return self.feature_cache[h]
                self.cache_misses += 1
            processed = self.preprocess_image(image)
            if self._torch is not None:
                with self._torch.no_grad():
                    outputs = self.model(processed)
                    if hasattr(outputs, 'last_hidden_state'):
                        f = outputs.last_hidden_state[:, 0, :]
                    else:
                        f = outputs
                f_arr = f.cpu().numpy()[0].tolist()
            else:
                f_arr = self.model(processed).tolist()
            # [P306] 使用preprocess后的image计算统计量，避免1D数组axis错误
            _stat_img = processed if isinstance(processed, np.ndarray) else image
            # [ND1] np.mean 作用在 torch.Tensor 上时会把 axis= 原样转给 Tensor.mean，
            # 而 Tensor.mean 只认 dim= → TypeError: mean() got an unexpected keyword
            # argument 'axis' → 整段统计量计算失败 → 兜底返回全零 visual_features。
            if hasattr(_stat_img, "detach"):
                _stat_img = _stat_img.detach().cpu().numpy()
            # [ND1b] 统一成 HWC 语义再算统计量：否则 4 维 (1,3,H,W) 上 axis=(0,1)
            # 会得到 (H,W) 而不是通道均值 (C,)，mean_color 变成 224 个数组。
            if getattr(_stat_img, "ndim", 0) == 4:
                _stat_img = _stat_img[0]
            if (getattr(_stat_img, "ndim", 0) == 3 and _stat_img.shape[0] in (3, 4)
                    and _stat_img.shape[-1] != _stat_img.shape[0]):
                _stat_img = np.transpose(_stat_img, (1, 2, 0))
            if len(_stat_img.shape) == 1:
                _mean_val = int(np.mean(_stat_img))
                _mean_color = (_mean_val, _mean_val, _mean_val)
            elif len(_stat_img.shape) == 2:
                _mean_val = int(np.mean(_stat_img))
                _mean_color = (_mean_val, _mean_val, _mean_val)
            else:
                _mean_color = tuple(np.mean(_stat_img, axis=(0, 1)).astype(int))
            result = {
                'visual_features': f_arr,
                'mean_color': _mean_color,
                'brightness': float(np.mean(_stat_img)),
                'contrast': float(np.std(_stat_img)),
                'resolution': _stat_img.shape[:2] if len(_stat_img.shape) >= 2 else (1, _stat_img.shape[0]),
                'feature_dim': self.feature_dim
            }
            if self.enable_cache:
                if len(self.feature_cache) >= self.cache_size:
                    oldest = next(iter(self.feature_cache))
                    del self.feature_cache[oldest]
                self.feature_cache[h] = result
            return result
        except Exception as e:
            print(f"特征提取失败: {e}")
            return {'visual_features': np.zeros(self.feature_dim).tolist(),
                    'mean_color': (0, 0, 0), 'brightness': 0.0,
                    'contrast': 0.0, 'resolution': image.shape[:2],
                    'feature_dim': self.feature_dim}

    def _get_image_hash(self, image):
        import hashlib
        if hasattr(image, "detach"):  # torch.Tensor → numpy 再 tobytes（向后兼容 P687）
            image = image.detach().cpu().numpy()
        return hashlib.md5(image.tobytes()).hexdigest()

    def batch_extract(self, images):
        return [self.extract_features(img) for img in images]

    def get_model_info(self):
        info = {'model_type': self.model_type, 'device': self.device,
                'feature_dim': self.feature_dim,
                'is_initialized': self.is_initialized}
        if self.enable_cache:
            total = self.cache_hits + self.cache_misses
            rate = (self.cache_hits / total * 100) if total > 0 else 0
            info['cache_stats'] = {
                'hits': self.cache_hits, 'misses': self.cache_misses,
                'hit_rate': rate, 'cache_size': len(self.feature_cache),
                'max_cache_size': self.cache_size
            }
        return info

    def clear_cache(self):
        self.feature_cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0

    def update_model(self, model_type):
        if model_type != self.model_type:
            self.model_type = model_type
            self.feature_dim = self._get_feature_dim()
            self.model = self._build_model()
            self.is_initialized = False
            self.initialize()


# [2026-07-31 P0-fix] 历史别名
# 类名从 VisionEncoder 演化为 VisionEncoderVisual, 添加别名保持向后兼容
# - visual/__init__.py 通过 getattr(_mod, 'VisionEncoder') 加载
# - configs/common/registries/concept_variants.yaml engine 项 class_name: VisionEncoderL425
VisionEncoder = VisionEncoderVisual
VisionEncoderL425 = VisionEncoderVisual


__all__ = ['VisionEncoder', 'VisionEncoderL425', 'VisionEncoderVisual']
