# -*- coding: utf-8 -*-
"""
回路神经网络 - Circuit Neural Network
实现结构化循环推理模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple


class RecursiveConnectionKernel(nn.Module):
    """多层递归连接"""

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 3):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 创建递归连接层
        self.recursive_layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            self.recursive_layers.append(nn.Linear(in_dim, hidden_dim))

        # 循环连接矩阵
        self.recurrent_weights = nn.Parameter(
            torch.randn(hidden_dim, hidden_dim) * 0.1)
        self.recurrent_bias = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, x: torch.Tensor, previous_state: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, input_dim)
            previous_state: 前一状态 (batch_size, hidden_dim)

        Returns:
            output: 当前输出 (batch_size, hidden_dim)
            new_state: 新状态 (batch_size, hidden_dim)
        """
        batch_size = x.shape[0]

        # 初始化状态
        if previous_state is None:
            previous_state = torch.zeros(
                batch_size, self.hidden_dim, device=x.device)

        # 通过递归层
        current_state = x
        for layer in self.recursive_layers:
            current_state = F.relu(layer(current_state))

        # 添加循环连接
        recurrent_input = torch.matmul(
            previous_state, self.recurrent_weights) + self.recurrent_bias
        new_state = current_state + 0.3 * F.tanh(recurrent_input)

        return new_state, new_state


class AttentionGating(nn.Module):
    """递归信息流注意力门控"""

    def __init__(self, hidden_dim: int, context_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.context_dim = context_dim

        # 注意力机制
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(context_dim, hidden_dim)
        self.value_proj = nn.Linear(context_dim, hidden_dim)

        # 门控机制
        self.gate_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.gate_sigmoid = nn.Sigmoid()

    def forward(self, hidden_state: torch.Tensor, context: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            hidden_state: 隐藏状态 (batch_size, hidden_dim)
            context: 上下文信息 (batch_size, context_dim)

        Returns:
            gated_state: 门控后的状态 (batch_size, hidden_dim)
            attention_weights: 注意力权重 (batch_size, 1)
        """
        # 计算注意力
        query = self.query_proj(hidden_state).unsqueeze(
            1)  # (batch_size, 1, hidden_dim)
        key = self.key_proj(context).unsqueeze(
            1)          # (batch_size, 1, hidden_dim)
        value = self.value_proj(context).unsqueeze(
            1)      # (batch_size, 1, context_dim)

        # 注意力得分
        attention_scores = torch.bmm(
            query, key.transpose(1, 2)) / (self.hidden_dim ** 0.5)
        attention_weights = F.softmax(attention_scores, dim=2)

        # 加权上下文
        attended_context = torch.bmm(attention_weights, value).squeeze(1)

        # 门控机制
        gate_input = torch.cat([hidden_state, attended_context], dim=1)
        gate = self.gate_sigmoid(self.gate_proj(gate_input))

        # 应用门控
        gated_state = gate * hidden_state + (1 - gate) * attended_context

        return gated_state, attention_weights.squeeze(1)


class SelfExtractionMechanism(nn.Module):
    """无监督知识自提取机制"""

    def __init__(self, hidden_dim: int, codebook_size: int = 128, code_dim: int = 64):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.codebook_size = codebook_size
        self.code_dim = code_dim

        # 编码器
        self.encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, code_dim)
        )

        # 码本
        self.codebook = nn.Parameter(
            torch.randn(codebook_size, code_dim) * 0.1)

        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(code_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 承诺损失权重
        self.commitment_cost = 0.25

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, hidden_dim)

        Returns:
            reconstructed: 重构的输出 (batch_size, hidden_dim)
            info: 自提取信息字典
        """
        # 编码
        z_e = self.encoder(x)

        # 查找最近的码本向量
        distances = torch.sum(
            (z_e.unsqueeze(1) - self.codebook.unsqueeze(0)) ** 2, dim=2)
        code_indices = torch.argmin(distances, dim=1)
        z_q = self.codebook[code_indices]

        # 直通估计器
        z_q = z_e + (z_q - z_e).detach()

        # 解码
        reconstructed = self.decoder(z_q)

        # 计算损失
        recon_loss = F.mse_loss(reconstructed, x)
        commitment_loss = F.mse_loss(z_q.detach(), z_e)

        info = {
            'reconstruction_loss': recon_loss,
            'commitment_loss': commitment_loss,
            'code_indices': code_indices,
            'latent_code': z_q
        }

        return reconstructed, info

    def extract_knowledge(self, x: torch.Tensor) -> Dict[str, Any]:
        """提取知识表示"""
        z_e = self.encoder(x)
        distances = torch.sum(
            (z_e.unsqueeze(1) - self.codebook.unsqueeze(0)) ** 2, dim=2)
        code_indices = torch.argmin(distances, dim=1)

        return {
            'code_indices': code_indices,
            'latent_codes': self.codebook[code_indices]
        }


class DistillationSender(nn.Module):
    """知识蒸馏发送端"""

    def __init__(self, hidden_dim: int, distilled_dim: int = 128):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.distilled_dim = distilled_dim

        # 蒸馏投影层
        self.distillation_proj = nn.Linear(hidden_dim, distilled_dim)
        self.activation = nn.Tanh()

        # 温度参数
        self.temperature = nn.Parameter(torch.tensor(1.0))

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        前向传播

        Args:
            features: 特征张量 (batch_size, hidden_dim)

        Returns:
            distilled_features: 蒸馏后的特征 (batch_size, distilled_dim)
            distillation_info: 蒸馏信息
        """
        # 投影到蒸馏空间
        distilled_features = self.distillation_proj(features)
        distilled_features = self.activation(distilled_features)

        # 应用温度缩放
        scaled_features = distilled_features / self.temperature

        distillation_info = {
            'temperature': self.temperature.item(),
            'feature_norm': torch.norm(distilled_features, dim=1).mean().item()
        }

        return scaled_features, distillation_info


class CircuitNN(nn.Module):
    """回路神经网络 - 结构化循环推理模型"""

    def __init__(self,
                 input_dim: int,
                 hidden_dim: int = 256,
                 output_dim: int = 128,
                 num_layers: int = 3,
                 codebook_size: int = 128,
                 distilled_dim: int = 128):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # 递归连接核
        self.recursive_kernel = RecursiveConnectionKernel(
            input_dim, hidden_dim, num_layers)

        # 注意力门控
        self.attention_gating = AttentionGating(hidden_dim, hidden_dim)

        # 无监督知识自提取机制
        self.self_extraction = SelfExtractionMechanism(
            hidden_dim, codebook_size)

        # 结构化推理输出层
        self.reasoning_output = nn.Linear(hidden_dim, output_dim)

        # 知识蒸馏发送端
        self.distillation_sender = DistillationSender(
            hidden_dim, distilled_dim)

        # 状态缓存
        self.hidden_state = None

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, input_dim)
            context: 上下文信息 (batch_size, hidden_dim)

        Returns:
            results: 包含各种输出的字典
        """
        # 通过递归连接核
        recursive_output, new_state = self.recursive_kernel(
            x, self.hidden_state)
        self.hidden_state = new_state.detach()

        # 如果提供了上下文,应用注意力门控
        if context is not None:
            gated_state, attention_weights = self.attention_gating(
                recursive_output, context)
        else:
            gated_state = recursive_output
            attention_weights = None

        # 自提取知识
        reconstructed, extraction_info = self.self_extraction(gated_state)

        # 结构化推理输出
        reasoning_features = self.reasoning_output(gated_state)

        # 知识蒸馏
        distilled_features, distillation_info = self.distillation_sender(
            gated_state)

        # 返回结果
        results = {
            'structured_features': reasoning_features,
            'distilled_features': distilled_features,
            'reconstructed': reconstructed,
            'hidden_state': gated_state,
            'attention_weights': attention_weights,
            'extraction_info': extraction_info,
            'distillation_info': distillation_info
        }

        return results

    def extract_knowledge(self, x: torch.Tensor) -> Dict[str, Any]:
        """提取结构化知识"""
        # 通过递归连接核
        recursive_output, _ = self.recursive_kernel(x, self.hidden_state)

        # 提取知识
        knowledge = self.self_extraction.extract_knowledge(recursive_output)

        return {
            'knowledge_codes': knowledge['code_indices'],
            'latent_representation': knowledge['latent_codes']
        }

    def reset_state(self):
        """重置隐藏状态"""
        self.hidden_state = None

    def get_distillation_info(self) -> Dict[str, Any]:
        """获取蒸馏信息"""
        return {
            'distilled_dim': self.distillation_sender.distilled_dim,
            'temperature': self.distillation_sender.temperature.item()
        }


class StructuredReasoningOutput(nn.Module):
    """结构化推理特征输出"""

    def __init__(self, hidden_dim: int, output_dim: int):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # 推理输出层
        self.reasoning_layers = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

        # 置信度估计
        self.confidence_layer = nn.Linear(hidden_dim, 1)
        self.confidence_sigmoid = nn.Sigmoid()

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            features: 特征张量 (batch_size, hidden_dim)

        Returns:
            reasoning_output: 推理输出 (batch_size, output_dim)
            confidence: 置信度 (batch_size, 1)
        """
        reasoning_output = self.reasoning_layers(features)
        confidence = self.confidence_sigmoid(self.confidence_layer(features))
        return reasoning_output, confidence


def create_circuit_nn(input_dim: int, config: Optional[Dict[str, Any]] = None) -> CircuitNN:
    """创建回路神经网络实例"""
    if config is None:
        config = {}

    return CircuitNN(
        input_dim=input_dim,
        hidden_dim=config.get('hidden_dim', 256),
        output_dim=config.get('output_dim', 128),
        num_layers=config.get('num_layers', 3),
        codebook_size=config.get('codebook_size', 128),
        distilled_dim=config.get('distilled_dim', 128)
    )


if __name__ == "__main__":
    # 测试回路神经网络
    input_dim = 128
    circuit_nn = CircuitNN(input_dim=input_dim)

    # 创建测试数据
    batch_size = 32
    x = torch.randn(batch_size, input_dim)
    context = torch.randn(batch_size, circuit_nn.hidden_dim)

    # 前向传播
    results = circuit_nn(x, context)

    print(f"输入形状: {x.shape}")
    print(f"结构化特征形状: {results['structured_features'].shape}")
    print(f"蒸馏特征形状: {results['distilled_features'].shape}")
    print(
        f"重构损失: {results['extraction_info']['reconstruction_loss'].item():.4f}")
    print(f"承诺损失: {results['extraction_info']['commitment_loss'].item():.4f}")

    print("\n回路神经网络初始化成功!")
