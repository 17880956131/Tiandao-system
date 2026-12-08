# -*- coding: utf-8 -*-
from common.L3_0_base import BaseModule
"""视觉编码器模型构建器 - 辅助模块


本模块被 encoder.py 延迟导入，避免循环依赖。
包含 CNN / ViT / NumPy 三种后端模型构建逻辑。
"""

import numpy as np
import logging

from common.L1_0_definitions.strict_init import handle_init_error

logger = logging.getLogger(__name__)


# [2026-07-31 P0-fix] 顶层延迟构造 LightweightCNN / MediumCNN
# 原问题: 这两个类是 _build_cnn_model 函数内部的局部类,
#         但 vision_encoder.py:127/132 通过 `from encoder_builder import LightweightCNN`
#         试图从模块顶层导入 → 必然失败,导致 VisionEncoder fallback 到 torch.randn
# 修复: 在顶层暴露这两个类,函数内部复用顶层定义
try:
    import torch.nn as _nn

    class LightweightCNN(_nn.Module):
        """轻量级 CNN 视觉特征提取器"""

        def __init__(self, fd=128, feature_dim=None):
            super().__init__()
            actual_fd = feature_dim if feature_dim is not None else fd
            self.conv = _nn.Sequential(
                _nn.Conv2d(3, 16, 3, 2, 1), _nn.ReLU(),
                _nn.MaxPool2d(2), _nn.Conv2d(16, 32, 3, 2, 1),
                _nn.ReLU(), _nn.MaxPool2d(2),
                _nn.Conv2d(32, 64, 3, 2, 1), _nn.ReLU(),
                _nn.AdaptiveAvgPool2d(1)
            )
            self.fc = _nn.Linear(64, actual_fd)

        def forward(self, x):
            x = self.conv(x)
            return self.fc(x.view(x.size(0), -1))

    class MediumCNN(_nn.Module):
        """中等规模 CNN 视觉特征提取器"""

        def __init__(self, fd=256, feature_dim=None):
            super().__init__()
            actual_fd = feature_dim if feature_dim is not None else fd
            self.conv = _nn.Sequential(
                _nn.Conv2d(3, 32, 3, 2, 1), _nn.ReLU(),
                _nn.MaxPool2d(2), _nn.Conv2d(32, 64, 3, 2, 1),
                _nn.ReLU(), _nn.MaxPool2d(2),
                _nn.Conv2d(64, 128, 3, 2, 1), _nn.ReLU(),
                _nn.MaxPool2d(2), _nn.Conv2d(128, 256, 3, 2, 1),
                _nn.ReLU(), _nn.AdaptiveAvgPool2d(1)
            )
            self.fc = _nn.Linear(256, actual_fd)

        def forward(self, x):
            x = self.conv(x)
            return self.fc(x.view(x.size(0), -1))

except ImportError as e:
    logger.debug("encoder_builder 执行失败: %s", e)
    # torch 不可用时置 None, _build_cnn_model 会回退到 _build_numpy_model
    LightweightCNN = None
    MediumCNN = None


def build_model(encoder_instance):
    """根据 encoder_instance 的配置构建模型

    Args:
        encoder_instance: VisionEncoder 实例

    Returns:
        构建好的模型对象
    """
    if encoder_instance.model_type == 'vit-adala':
        return _build_vit_model(encoder_instance)
    return _build_cnn_model(encoder_instance)


def _build_cnn_model(encoder_instance):
    """构建 CNN 模型"""
    if not encoder_instance._import_torch():
        return _build_numpy_model(encoder_instance.feature_dim)

    if encoder_instance.model_type == 'optimized':
        try:
            from common.L4_1_models.attention.utils.residuals_cpu import (
                create_attn_res_model
            )
            if create_attn_res_model is not None:
                m = create_attn_res_model(
                    'cnn', input_channels=3,
                    dim=encoder_instance.feature_dim, depth=6,
                    kernel_size=3, use_block_attn=True
                )
                return m.to(encoder_instance.device).eval() if hasattr(m, 'to') else m
        except Exception as e:  # noqa: BLE001
            handle_init_error("vision_cnn_build", e, logger=logger)
            logger.debug("_build_cnn_model 执行失败: %s", e)
            import traceback; import logging
            logging.getLogger('common.L4_0_engines.vision.visual').debug('skip: %s', traceback.format_exc()[-120:])
    # [2026-07-31 P0-fix] 复用顶层 LightweightCNN / MediumCNN, 避免局部类重复定义
    fd = encoder_instance.feature_dim
    cls = LightweightCNN if encoder_instance.model_type == 'lightweight' else MediumCNN
    if cls is None:
        return _build_numpy_model(fd)
    m = cls(feature_dim=fd)
    return m.to(encoder_instance.device).eval() if hasattr(m, 'to') else m


def _build_vit_model(encoder_instance):
    """构建 ViT-AdaLA 模型"""
    try:
        if not encoder_instance._import_torch() or not encoder_instance._import_transformers():
            return _build_cnn_model(encoder_instance)
        cfg_cls = encoder_instance._transformers['ViTConfig']
        model_cls = encoder_instance._transformers['ViTModel']
        config = cfg_cls(
            image_size=224, patch_size=16,
            num_hidden_layers=12, num_attention_heads=12,
            hidden_size=768, intermediate_size=3072,
            hidden_act='gelu',
            hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1
        )
        m = model_cls(config)
        return m.to(encoder_instance.device).eval()
    except Exception as e:  # noqa: BLE001
        handle_init_error("vision_vit_build", e, logger=logger)
        logger.error("ViT构建失败: %s", str(e))
        return _build_cnn_model(encoder_instance)


def _build_numpy_model(feature_dim):
    """构建纯 NumPy 特征提取器（降级方案）"""
    class NumpyFE(BaseModule):
        def __init__(self, fd):
            self.feature_dim = fd
        def __call__(self, x):
            return np.random.randn(self.feature_dim)
    return NumpyFE(feature_dim)


__all__ = ['build_model', 'LightweightCNN', 'MediumCNN']
