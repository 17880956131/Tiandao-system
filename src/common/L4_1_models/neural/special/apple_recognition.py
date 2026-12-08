#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
苹果识别模型架构
定义苹果识别的模型结构和权重应用方法
"""

import numpy as np
from typing import Dict, Any, Optional


from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)
class AppleRecognitionModel(BaseModule):
    """苹果识别模型架构"""

    @staticmethod
    def create_model() -> 'AppleRecognitionModel':
        """
        创建模型架构

        Returns:
            模型实例
        """
        return AppleRecognitionModel()

    def __init__(self):
        """
        初始化模型
        """
        # 模型参数
        self.input_dim = 5  # 输入特征维度
        self.hidden_dim1 = 64  # 第一隐藏层维度
        self.hidden_dim2 = 32  # 第二隐藏层维度
        self.output_dim = 2  # 输出维度(苹果 vs 非苹果)

        # 初始化权重
        self.weights = self.init_weights()

    def init_weights(self) -> Dict[str, np.ndarray]:
        """
        初始化权重

        Returns:
            初始化的权重
        """
        weights = {
            # 第一层权重
            'fc1.weight': self._initialize_weight((self.hidden_dim1, self.input_dim)),
            'fc1.bias': np.zeros(self.hidden_dim1),

            # 第二层权重
            'fc2.weight': self._initialize_weight((self.hidden_dim2, self.hidden_dim1)),
            'fc2.bias': np.zeros(self.hidden_dim2),

            # 输出层权重
            'output.weight': self._initialize_weight((self.output_dim, self.hidden_dim2)),
            'output.bias': np.zeros(self.output_dim)
        }

        return weights

    def _initialize_weight(self, shape: tuple) -> np.ndarray:
        """
        初始化单个权重

        Args:
            shape: 权重形状

        Returns:
            初始化的权重
        """
        # Xavier初始化
        fan_in, fan_out = shape[1], shape[0]
        limit = np.sqrt(6 / (fan_in + fan_out))
        return np.random.uniform(-limit, limit, shape)

    def load_state_dict(self, weights: Dict[str, np.ndarray]):
        """
        加载权重

        Args:
            weights: 权重
        """
        self.weights = weights

    def forward(self, input_data: Any, weights: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, Any]:
        """
        前向传播

        Args:
            input_data: 输入数据
            weights: 权重(可选)

        Returns:
            预测结果
        """
        # 使用指定的权重或默认权重
        if weights is None:
            weights = self.weights

        # 处理输入数据
        x = self._process_input(input_data)

        # 确保输入是二维的
        if x.ndim == 1:
            x = x.reshape(1, -1)

        # 前向传播
        try:
            # 第一层
            fc1 = np.dot(x, weights['fc1.weight'].T) + weights['fc1.bias']
            fc1 = self._relu(fc1)

            # 第二层
            fc2 = np.dot(fc1, weights['fc2.weight'].T) + weights['fc2.bias']
            fc2 = self._relu(fc2)

            # 输出层
            output = np.dot(
                fc2, weights['output.weight'].T) + weights['output.bias']
            output = self._softmax(output)

            # 生成结果
            result = {
                'output': output.tolist(),
                'confidence': float(np.max(output)),
                'prediction': int(np.argmax(output)),
                'is_apple': bool(np.argmax(output) == 1),
                'class_names': ['非苹果', '苹果']
            }

            return result
        except Exception as e:
            return {
                'error': str(e),
                'input_data': input_data
            }

    def __call__(self, input_data: Any) -> Dict[str, Any]:
        """
        调用模型

        Args:
            input_data: 输入数据

        Returns:
            预测结果
        """
        return self.forward(input_data)

    def _process_input(self, input_data: Any) -> np.ndarray:
        """
        处理输入数据

        Args:
            input_data: 输入数据

        Returns:
            处理后的输入数组
        """
        if isinstance(input_data, dict):
            # 从字典中提取特征
            features = []

            # 提取颜色特征
            if 'color' in input_data:
                features.extend([
                    input_data['color'].get('r', 0.0),
                    input_data['color'].get('g', 0.0),
                    input_data['color'].get('b', 0.0)
                ])
            else:
                features.extend([0.0, 0.0, 0.0])

            # 提取大小特征
            if 'size' in input_data:
                features.append(input_data['size'])
            else:
                features.append(0.0)

            # 提取成熟度特征
            if 'ripeness_score' in input_data:
                features.append(input_data['ripeness_score'])
            elif 'ripeness' in input_data:
                features.append(
                    1.0 if input_data['ripeness'] == 'ripe' else 0.0)
            else:
                features.append(0.0)

            return np.array(features)
        elif isinstance(input_data, np.ndarray):
            # 确保输入维度正确
            if input_data.ndim == 1:
                # 如果是一维数组,确保长度为5
                if len(input_data) < 5:
                    # 填充到5维
                    input_data = np.pad(
                        input_data, (0, 5 - len(input_data)), 'constant')
                elif len(input_data) > 5:
                    # 截断到5维
                    input_data = input_data[:5]
            elif input_data.ndim == 2:
                # 如果是二维数组,确保第二维度为5
                if input_data.shape[1] < 5:
                    # 填充到5维
                    input_data = np.pad(
                        input_data, ((0, 0), (0, 5 - input_data.shape[1])), 'constant')
                elif input_data.shape[1] > 5:
                    # 截断到5维
                    input_data = input_data[:, :5]

            return input_data
        else:
            # 尝试转换为数组
            try:
                input_array = np.array(input_data)
                return self._process_input(input_array)
            except Exception as e:
                _logger.warning("_process_input 执行失败: %s", e)
                # 如果转换失败,返回默认值
                return np.zeros(self.input_dim)

    def _relu(self, x: np.ndarray) -> np.ndarray:
        """
        ReLU激活函数

        Args:
            x: 输入

        Returns:
            激活后的输出
        """
        return np.maximum(0, x)

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """
        Softmax激活函数

        Args:
            x: 输入

        Returns:
            激活后的输出
        """
        # 防止溢出
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def get_input_dim(self) -> int:
        """
        获取输入维度

        Returns:
            输入维度
        """
        return self.input_dim

    def get_output_dim(self) -> int:
        """
        获取输出维度

        Returns:
            输出维度
        """
        return self.output_dim

    def get_hidden_dims(self) -> tuple:
        """
        获取隐藏层维度

        Returns:
            隐藏层维度
        """
        return (self.hidden_dim1, self.hidden_dim2)

    def get_weights_shape(self) -> Dict[str, tuple]:
        """
        获取权重形状

        Returns:
            权重形状
        """
        shapes = {}
        for name, weight in self.weights.items():
            shapes[name] = weight.shape
        return shapes


def create_apple_recognition_model() -> AppleRecognitionModel:
    """
    创建苹果识别模型

    Returns:
        苹果识别模型实例
    """
    return AppleRecognitionModel()


if __name__ == "__main__":
    # 测试苹果识别模型
    model = create_apple_recognition_model()

    # 打印模型信息
    print("模型信息:")
    print(f"输入维度: {model.get_input_dim()}")
    print(f"输出维度: {model.get_output_dim()}")
    print(f"隐藏层维度: {model.get_hidden_dims()}")
    print(f"权重形状: {model.get_weights_shape()}")

    # 测试输入数据
    test_inputs = [
        # 苹果
        {
            'color': {'r': 0.8, 'g': 0.5, 'b': 0.2},
            'size': 0.5,
            'ripeness_score': 1.0
        },
        # 非苹果
        {
            'color': {'r': 0.2, 'g': 0.8, 'b': 0.3},
            'size': 0.3,
            'ripeness_score': 0.0
        },
        # 数组输入
        [0.7, 0.4, 0.1, 0.6, 0.9],
        # 二维数组输入
        [[0.1, 0.2, 0.8, 0.2, 0.1]]
    ]

    # 测试模型
    for i, input_data in enumerate(test_inputs):
        result = model(input_data)
        print(f"\n测试输入 {i+1}:")
        print(f"输入: {input_data}")
        print(f"输出: {result}")
        if 'is_apple' in result:
            print(f"识别结果: {'苹果' if result['is_apple'] else '非苹果'}")
        if 'confidence' in result:
            print(f"置信度: {result['confidence']:.4f}")

    # 测试权重加载
    print("\n测试权重加载:")
    test_weights = {
        'fc1.weight': np.random.rand(64, 5),
        'fc1.bias': np.random.rand(64),
        'fc2.weight': np.random.rand(32, 64),
        'fc2.bias': np.random.rand(32),
        'output.weight': np.random.rand(2, 32),
        'output.bias': np.random.rand(2)
    }

    model.load_state_dict(test_weights)
    result = model(test_inputs[0])
    print(f"加载权重后识别结果: {'苹果' if result['is_apple'] else '非苹果'}")
    print(f"置信度: {result['confidence']:.4f}")

    # 测试forward方法
    print("\n测试forward方法:")
    result = model.forward(test_inputs[0], test_weights)
    print(f"forward方法识别结果: {'苹果' if result['is_apple'] else '非苹果'}")
    print(f"置信度: {result['confidence']:.4f}")
