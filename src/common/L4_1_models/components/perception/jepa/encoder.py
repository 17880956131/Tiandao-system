# -*- coding: utf-8 -*-
"""
JEPA（联合嵌入预测架构）编码器 - 杨立昆世界模型核心组件（弃用过渡）

将原始观测（图像、视频）映射到抽象表示空间，学习环境的语义特征。
这比直接在像素空间预测更加高效和泛化。

注意：本模块为旧 NumPy 手写卷积实现（非 nn.Module，未接训练图），仅作兼容保留。
权威 JEPA 组件请使用 common.L4_1_models.cognitive.jepa（JEPAEncoder / JEPAPredictor）。
PerceptionJEPA* 类保留 2 个版本后移除。
"""

import warnings
warnings.warn(
    "component_set.perception.jepa is deprecated; use the authoritative "
    "common.L4_1_models.cognitive.jepa JEPA components instead.",
    DeprecationWarning,
    stacklevel=2,
)

import numpy as np
from typing import Optional, Dict, Any, Tuple

from ..base_model import BasePerceptionComponent


class PerceptionJEPAEncoder(BasePerceptionComponent):
    """JEPA编码器 - 将输入映射到抽象表示空间

    核心思想（来自杨立昆）：
    - 不直接在像素空间预测，而是在表示空间中预测
    - 学习高效的抽象表示，捕捉环境的关键动态
    - 支持自监督预训练（无需标签）
    """

    def __init__(
        self,
        input_channels: int = 3,
        output_dim: int = 256,
        hidden_dims: Optional[list] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(config)
        self.input_channels = input_channels
        self.output_dim = output_dim
        self.hidden_dims = hidden_dims or [64, 128, 256]

        self._encoder_weights = None
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化JEPA编码器权重"""
        self._encoder_weights = {}

        ch1, ch2, ch3 = self.hidden_dims
        self._encoder_weights['conv1'] = np.random.randn(ch1, self.input_channels, 7, 7) * 0.02
        self._encoder_weights['bn1'] = np.ones(ch1)
        self._encoder_weights['conv2'] = np.random.randn(ch2, ch1, 5, 5) * 0.02
        self._encoder_weights['bn2'] = np.ones(ch2)
        self._encoder_weights['conv3'] = np.random.randn(ch3, ch2, 3, 3) * 0.02
        self._encoder_weights['bn3'] = np.ones(ch3)

        self._encoder_weights['fc_mean'] = np.random.randn(ch3 * 4 * 4, self.output_dim) * 0.02
        self._encoder_weights['fc_var'] = np.random.randn(ch3 * 4 * 4, self.output_dim) * 0.02

    def process(self, observation: np.ndarray) -> np.ndarray:
        """将观测编码为表示向量

        Args:
            observation: 输入图像 (H, W, C) 或 (B, H, W, C)

        Returns:
            表示向量 (output_dim,) 或 (B, output_dim)
        """
        if observation.ndim == 3:
            observation = observation.transpose(2, 0, 1)
            observation = observation[np.newaxis, ...]

        z_mean, z_log_var = self._encode_to_distribution(observation)
        z = self._sample(z_mean, z_log_var)

        return z[0] if z.shape[0] == 1 else z

    def encode(self, image: np.ndarray) -> np.ndarray:
        """编码图像为表示向量"""
        return self.process(image)

    def _encode_to_distribution(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """编码到分布参数（支持变分）"""
        if x.ndim == 3:
            x = x[np.newaxis, ...]

        h = self._conv_block(x, self._encoder_weights['conv1'],
                             self._encoder_weights.get('bn1'), stride=2, padding=1)
        h = self._relu(h)

        h = self._conv_block(h, self._encoder_weights['conv2'],
                             self._encoder_weights.get('bn2'), stride=2, padding=1)
        h = self._relu(h)

        h = self._conv_block(h, self._encoder_weights['conv3'],
                             self._encoder_weights.get('bn3'), stride=2, padding=1)
        h = self._relu(h)

        flattened = h.reshape(h.shape[0], -1)

        z_mean = flattened @ self._encoder_weights['fc_mean']
        z_log_var = flattened @ self._encoder_weights['fc_var']

        return z_mean, z_log_var

    def _sample(self, z_mean: np.ndarray, z_log_var: np.ndarray) -> np.ndarray:
        """重参数化采样"""
        epsilon = np.random.randn(*z_mean.shape)
        z = z_mean + epsilon * np.exp(0.5 * z_log_var)
        return z

    def _conv_block(self, x: np.ndarray, weights: np.ndarray,
                    bn: Optional[np.ndarray] = None,
                    stride: int = 1, padding: int = 0) -> np.ndarray:
        """卷积块"""
        batch_size, in_channels, in_h, in_w = x.shape
        out_channels, _, kh, kw = weights.shape

        out_h = (in_h + 2 * padding - kh) // stride + 1
        out_w = (in_w + 2 * padding - kw) // stride + 1

        output = np.zeros((batch_size, out_channels, out_h, out_w))

        padded = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))

        for b in range(batch_size):
            for oc in range(out_channels):
                for i in range(out_h):
                    for j in range(out_w):
                        h_start = i * stride
                        w_start = j * stride
                        region = padded[b, :, h_start:h_start + kh, w_start:w_start + kw]
                        output[b, oc, i, j] = np.sum(region * weights[oc])

        if bn is not None:
            output = self._batch_norm(output, bn)

        return output

    def _batch_norm(self, x: np.ndarray, gamma: np.ndarray) -> np.ndarray:
        """简化的批量归一化"""
        return x * gamma[np.newaxis, :, np.newaxis, np.newaxis]

    def _relu(self, x: np.ndarray) -> np.ndarray:
        """ReLU激活"""
        return np.maximum(0, x)

    def reset(self) -> None:
        """重置编码器状态"""
        self._initialized = False


class PerceptionJEPAPredictor(BasePerceptionComponent):
    """JEPA预测器 - 在表示空间中预测未来

    核心思想（来自杨立昆）：
    - 输入当前表示z_t和动作a_t
    - 预测下一时刻的表示z_{t+1}
    - 不直接预测像素，而是预测抽象表示
    """

    def __init__(
        self,
        state_dim: int = 256,
        action_dim: int = 10,
        hidden_dim: int = 512,
        num_layers: int = 3,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(config)
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self._predictor_weights = None
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化预测器权重"""
        self._predictor_weights = {}

        input_dim = self.state_dim + self.action_dim

        self._predictor_weights['fc1'] = np.random.randn(input_dim, self.hidden_dim) * 0.02
        self._predictor_weights['bn1'] = np.ones(self.hidden_dim)

        for i in range(2, self.num_layers + 1):
            self._predictor_weights[f'fc{i}'] = np.random.randn(self.hidden_dim, self.hidden_dim) * 0.02
            self._predictor_weights[f'bn{i}'] = np.ones(self.hidden_dim)

        self._predictor_weights[f'fc{self.num_layers + 1}'] = np.random.randn(self.hidden_dim, self.state_dim) * 0.02

    def predict(self, z: np.ndarray, action: np.ndarray, condition: Optional[np.ndarray] = None) -> np.ndarray:
        """预测下一时刻的表示

        Args:
            z: 当前表示 (state_dim,) 或 (batch, state_dim)
            action: 动作向量 (action_dim,) 或 (batch, action_dim)
            condition: 可选的条件向量（来自高层规划）

        Returns:
            预测的下一表示 (state_dim,) 或 (batch, state_dim)
        """
        z = np.asarray(z)
        action = np.asarray(action)

        if z.ndim == 1:
            z = z[np.newaxis, ...]
        if action.ndim == 1:
            action = action[np.newaxis, ...]

        if condition is not None:
            condition = np.asarray(condition)
            if condition.ndim == 1:
                condition = condition[np.newaxis, ...]
            x = np.concatenate([z, action, condition], axis=-1)
        else:
            x = np.concatenate([z, action], axis=-1)

        h = self._forward_layer(x, self._predictor_weights['fc1'],
                               self._predictor_weights.get('bn1'))

        for i in range(2, self.num_layers + 1):
            h = self._relu(h)
            h = self._forward_layer(h, self._predictor_weights[f'fc{i}'],
                                   self._predictor_weights.get(f'bn{i}'))

        z_pred = h @ self._predictor_weights[f'fc{self.num_layers + 1}']

        return z_pred[0] if z_pred.shape[0] == 1 else z_pred

    def _forward_layer(self, x: np.ndarray, weights: np.ndarray,
                       bn: Optional[np.ndarray] = None) -> np.ndarray:
        """前向传播层"""
        out = x @ weights
        if bn is not None:
            out = out * bn[np.newaxis, :]
        return out

    def _relu(self, x: np.ndarray) -> np.ndarray:
        """ReLU激活"""
        return np.maximum(0, x)

    def process(self, observation: np.ndarray) -> np.ndarray:
        """处理观测数据（实现 IPerceptionComponent 接口）"""
        action = np.zeros(self.action_dim)
        return self.predict(observation, action)

    def reset(self) -> None:
        """重置预测器状态"""
        self._initialized = False


class PerceptionJEPAEncoderPredictor(BasePerceptionComponent):
    """JEPA编码器-预测器组合

    将PerceptionJEPAEncoder和PerceptionJEPAPredictor组合为一个整体，
    实现：观测 -> 表示 -> 预测 表示的完整流程。
    """

    def __init__(
        self,
        input_channels: int = 3,
        state_dim: int = 256,
        action_dim: int = 10,
        encoder_hidden_dims: Optional[list] = None,
        predictor_hidden_dim: int = 512,
        predictor_num_layers: int = 3,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(config)

        self.encoder = PerceptionJEPAEncoder(
            input_channels=input_channels,
            output_dim=state_dim,
            hidden_dims=encoder_hidden_dims
        )

        self.predictor = PerceptionJEPAPredictor(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=predictor_hidden_dim,
            num_layers=predictor_num_layers
        )

    def process(self, observation: np.ndarray, action: np.ndarray,
                condition: Optional[np.ndarray] = None) -> np.ndarray:
        """完整流程：编码 + 预测

        Args:
            observation: 输入观测
            action: 动作向量
            condition: 可选的条件（高层规划）

        Returns:
            预测的下一表示
        """
        z = self.encoder.encode(observation)
        z_pred = self.predictor.predict(z, action, condition)
        return z_pred

    def encode(self, observation: np.ndarray) -> np.ndarray:
        """仅编码"""
        return self.encoder.encode(observation)

    def predict(self, z: np.ndarray, action: np.ndarray,
                condition: Optional[np.ndarray] = None) -> np.ndarray:
        """仅预测"""
        return self.predictor.predict(z, action, condition)
