# -*- coding: utf-8 -*-
"""
视觉编码器组件
"""

import numpy as np
from typing import Optional, Dict, Any

from ..base_model import BasePerceptionComponent


class VisionEncoderVision(BasePerceptionComponent):
    """视觉编码器组件"""
    
    def __init__(self, output_dim: int = 256, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.output_dim = output_dim
        self._input_size = 224
        self._encoder_weights = None
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化编码器权重"""
        conv1_out_size = (self._input_size - 8) // 4 + 1
        conv2_out_size = (conv1_out_size - 4) // 2 + 1
        self._encoder_weights = {
            'conv1': np.random.randn(32, 3, 8, 8) * 0.01,
            'conv2': np.random.randn(64, 32, 4, 4) * 0.01,
            'fc': np.random.randn(self.output_dim, 64 * conv2_out_size * conv2_out_size) * 0.01
        }
    
    def process(self, observation: np.ndarray) -> np.ndarray:
        """编码视觉观测
        
        Args:
            observation: 输入图像 (H, W, 3)
            
        Returns:
            特征向量 (output_dim,)
        """
        if observation.ndim == 3:
            observation = observation.transpose(2, 0, 1)
        
        features = self._encode(observation)
        return features
    
    def encode(self, image: np.ndarray) -> np.ndarray:
        """编码图像为特征向量"""
        return self.process(image)
    
    def _encode(self, image: np.ndarray) -> np.ndarray:
        """简化的卷积编码"""
        if image.ndim == 3:
            image = image[np.newaxis, ...]
        
        batch_size = image.shape[0]
        
        conv1_out = self._conv2d(image, self._encoder_weights['conv1'], stride=4)
        conv1_out = self._relu(conv1_out)
        
        conv2_out = self._conv2d(conv1_out, self._encoder_weights['conv2'], stride=2)
        conv2_out = self._relu(conv2_out)
        
        flattened = conv2_out.reshape(batch_size, -1)
        
        fc_out = flattened @ self._encoder_weights['fc'].T
        
        return fc_out[0] if batch_size == 1 else fc_out
    
    def _conv2d(self, x: np.ndarray, weights: np.ndarray, stride: int = 1) -> np.ndarray:
        """简化卷积实现"""
        batch_size, in_channels, in_height, in_width = x.shape
        out_channels, in_channels, kernel_height, kernel_width = weights.shape
        
        out_height = (in_height - kernel_height) // stride + 1
        out_width = (in_width - kernel_width) // stride + 1
        
        output = np.zeros((batch_size, out_channels, out_height, out_width))
        
        for b in range(batch_size):
            for oc in range(out_channels):
                for i in range(out_height):
                    for j in range(out_width):
                        h_start = i * stride
                        w_start = j * stride
                        region = x[b, :, h_start:h_start + kernel_height, w_start:w_start + kernel_width]
                        output[b, oc, i, j] = np.sum(region * weights[oc])
        
        return output
    
    def _relu(self, x: np.ndarray) -> np.ndarray:
        """ReLU激活函数"""
        return np.maximum(0, x)