# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
知识蒸馏与符号神经网络双向适配模块
实现教师-学生网络知识传递与符号适配
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple


class DistillationReceiver(nn.Module):
    """知识蒸馏接收端 - 学生网络"""

    def __init__(self, input_dim: int, hidden_dim: int = 128, output_dim: int = 64):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # 接收层
        self.receiver_layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

        # 适配层
        self.adapter = nn.Linear(output_dim, output_dim)

    def forward(self, distilled_features: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            distilled_features: 蒸馏特征 (batch_size, input_dim)

        Returns:
            student_features: 学生网络特征 (batch_size, output_dim)
        """
        base_features = self.receiver_layers(distilled_features)
        adapted_features = self.adapter(base_features)
        return adapted_features


class NeuralKnowledgeDistiller(nn.Module):
    """知识蒸馏核心（PyTorch版神经网络蒸馏）"""

    def __init__(self,
                 teacher_hidden_dim: int,
                 student_hidden_dim: int,
                 temperature: float = 2.0,
                 alpha: float = 0.7):
        super().__init__()

        self.teacher_hidden_dim = teacher_hidden_dim
        self.student_hidden_dim = student_hidden_dim
        self.temperature = temperature
        self.alpha = alpha

        # 投影层
        self.teacher_proj = nn.Linear(teacher_hidden_dim, student_hidden_dim)
        self.student_proj = nn.Linear(student_hidden_dim, student_hidden_dim)

    def compute_distillation_loss(self,
                                  teacher_features: torch.Tensor,
                                  student_features: torch.Tensor,
                                  teacher_logits: Optional[torch.Tensor] = None,
                                  student_logits: Optional[torch.Tensor] = None,
                                  labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        计算蒸馏损失

        Args:
            teacher_features: 教师网络特征
            student_features: 学生网络特征
            teacher_logits: 教师网络输出 (可选)
            student_logits: 学生网络输出 (可选)
            labels: 真实标签 (可选)

        Returns:
            loss_dict: 损失字典
        """
        losses = {}

        # 特征匹配损失
        teacher_proj = self.teacher_proj(teacher_features)
        student_proj = self.student_proj(student_features)
        feature_loss = F.mse_loss(teacher_proj, student_proj)
        losses['feature_loss'] = feature_loss

        # 软目标损失 (如果提供logits)
        if teacher_logits is not None and student_logits is not None:
            soft_teacher = F.softmax(teacher_logits / self.temperature, dim=1)
            soft_student = F.log_softmax(
                student_logits / self.temperature, dim=1)
            soft_loss = F.kl_div(soft_student, soft_teacher,
                                 reduction='batchmean') * (self.temperature ** 2)
            losses['soft_loss'] = soft_loss

        # 硬目标损失 (如果提供标签)
        if labels is not None and student_logits is not None:
            hard_loss = F.cross_entropy(student_logits, labels)
            losses['hard_loss'] = hard_loss

        # 总损失
        total_loss = feature_loss
        if 'soft_loss' in losses:
            total_loss = self.alpha * \
                losses['soft_loss'] + (1 - self.alpha) * total_loss
        if 'hard_loss' in losses:
            total_loss = total_loss + 0.1 * losses['hard_loss']

        losses['total_loss'] = total_loss

        return losses

    def forward(self, teacher_features: torch.Tensor, student_features: torch.Tensor) -> torch.Tensor:
        """前向传播：返回特征匹配损失。"""
        teacher_proj = self.teacher_proj(teacher_features)
        student_proj = self.student_proj(student_features)
        return F.mse_loss(teacher_proj, student_proj)

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """自监督训练步骤：训练教师-学生投影匹配。"""
        self.train()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        B = sensory.shape[0]
        teacher_features = torch.randn(B, self.teacher_hidden_dim, device=device) * 0.5
        student_features = torch.randn(B, self.student_hidden_dim, device=device) * 0.5

        if sensory.shape[-1] >= self.teacher_hidden_dim:
            teacher_features = teacher_features + sensory[:, :self.teacher_hidden_dim] * 0.3
        if sensory.shape[-1] >= self.student_hidden_dim:
            student_features = student_features + sensory[:, :self.student_hidden_dim] * 0.3

        loss = self.forward(teacher_features, student_features)
        loss.backward()

        return {
            "distill_loss": float(loss.item()),
            "pipeline": "neural_knowledge_distiller",
        }


class SymbolicNeuralAdapter(nn.Module):
    """符号-神经适配桥梁"""

    def __init__(self, neural_dim: int, symbolic_dim: int):
        super().__init__()

        self.neural_dim = neural_dim
        self.symbolic_dim = symbolic_dim

        # 神经到符号投影
        self.neural_to_symbolic = nn.Sequential(
            nn.Linear(neural_dim, neural_dim),
            nn.ReLU(),
            nn.Linear(neural_dim, symbolic_dim),
            nn.Tanh()
        )

        # 符号到神经投影
        self.symbolic_to_neural = nn.Sequential(
            nn.Linear(symbolic_dim, neural_dim),
            nn.ReLU(),
            nn.Linear(neural_dim, neural_dim)
        )

    def encode_to_symbolic(self, neural_features: torch.Tensor) -> torch.Tensor:
        """神经特征编码为符号表示"""
        return self.neural_to_symbolic(neural_features)

    def decode_from_symbolic(self, symbolic_features: torch.Tensor) -> torch.Tensor:
        """符号表示解码为神经特征"""
        return self.symbolic_to_neural(symbolic_features)

    def forward(self, neural_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            neural_features: 神经特征 (batch_size, neural_dim)

        Returns:
            symbolic_features: 符号特征 (batch_size, symbolic_dim)
            reconstructed_neural: 重构的神经特征 (batch_size, neural_dim)
        """
        symbolic_features = self.encode_to_symbolic(neural_features)
        reconstructed_neural = self.decode_from_symbolic(symbolic_features)
        return symbolic_features, reconstructed_neural


class BidirectionalDistillationPipeline(nn.Module):
    """双向蒸馏管道"""

    def __init__(self,
                 teacher_model: Optional[nn.Module] = None,
                 student_model: Optional[nn.Module] = None,
                 symbolic_adapter: Optional[SymbolicNeuralAdapter] = None,
                 distiller: Optional[NeuralKnowledgeDistiller] = None,
                 teacher_dim: int = 256,
                 student_dim: int = 128,
                 symbolic_dim: int = 64):
        super().__init__()

        if teacher_model is None:
            teacher_model = nn.Sequential(
                nn.Linear(teacher_dim, 256),
                nn.ReLU(),
                nn.Linear(256, 256),
                nn.ReLU(),
                nn.Linear(256, teacher_dim)
            )
        if student_model is None:
            student_model = nn.Sequential(
                nn.Linear(student_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, student_dim)
            )
        if symbolic_adapter is None:
            symbolic_adapter = SymbolicNeuralAdapter(student_dim, symbolic_dim)
        if distiller is None:
            distiller = NeuralKnowledgeDistiller(teacher_dim, student_dim)

        self.teacher_model = teacher_model
        self.student_model = student_model
        self.symbolic_adapter = symbolic_adapter
        self.distiller = distiller

    def forward(self, x: torch.Tensor, labels: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        """
        前向传播

        Args:
            x: 输入张量
            labels: 标签 (可选)

        Returns:
            results: 结果字典
        """
        # 教师网络前向传播
        teacher_outputs = self.teacher_model(x)

        # 学生网络前向传播
        student_outputs = self.student_model(x)

        # 符号适配
        symbolic_features, reconstructed_neural = self.symbolic_adapter(
            student_outputs.get('features', student_outputs)
        )

        # 计算蒸馏损失
        loss_dict = self.distiller.compute_distillation_loss(
            teacher_features=teacher_outputs.get('features', teacher_outputs),
            student_features=student_outputs.get('features', student_outputs),
            teacher_logits=teacher_outputs.get('logits'),
            student_logits=student_outputs.get('logits'),
            labels=labels
        )

        # 添加适配损失
        adapt_loss = F.mse_loss(
            reconstructed_neural,
            student_outputs.get('features', student_outputs)
        )
        loss_dict['adaptation_loss'] = adapt_loss
        loss_dict['total_loss'] = loss_dict['total_loss'] + 0.1 * adapt_loss

        results = {
            'teacher_outputs': teacher_outputs,
            'student_outputs': student_outputs,
            'symbolic_features': symbolic_features,
            'losses': loss_dict
        }

        return results

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:
        """自监督训练步骤：训练教师-学生蒸馏和符号神经双向适配。"""
        self.train()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        B = sensory.shape[0]
        teacher_dim = self.distiller.teacher_hidden_dim
        student_dim = self.distiller.student_hidden_dim

        teacher_input = torch.randn(B, teacher_dim, device=device) * 0.5
        student_input = torch.randn(B, student_dim, device=device) * 0.5

        if sensory.shape[-1] >= teacher_dim:
            teacher_input = teacher_input + sensory[:, :teacher_dim] * 0.3
            student_input = student_input + sensory[:, :student_dim] * 0.3
        elif sensory.shape[-1] >= student_dim:
            student_input = student_input + sensory[:, :student_dim] * 0.3
            teacher_input[:, :sensory.shape[-1]] = teacher_input[:, :sensory.shape[-1]] + sensory * 0.2

        teacher_features = self.teacher_model(teacher_input)
        student_features = self.student_model(student_input)

        t_feat = teacher_features if isinstance(teacher_features, torch.Tensor) else teacher_features.get('features', teacher_features)
        s_feat = student_features if isinstance(student_features, torch.Tensor) else student_features.get('features', student_features)

        symbolic_features, reconstructed_neural = self.symbolic_adapter(s_feat)

        loss_dict = self.distiller.compute_distillation_loss(
            teacher_features=t_feat,
            student_features=s_feat,
        )

        adapt_loss = F.mse_loss(reconstructed_neural, s_feat)
        total_loss = loss_dict['total_loss'] + 0.1 * adapt_loss
        total_loss.backward()

        metrics = {
            "feature_loss": float(loss_dict['feature_loss'].item()),
            "adapt_loss": float(adapt_loss.item()),
            "total_loss": float(total_loss.item()),
            "pipeline": "bidirectional_distillation",
        }
        return metrics


class NeuralSymbolicDualModel(nn.Module):
    """神经-符号双模型（[P360] 训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口）"""

    def __init__(self,
                 neural_network: nn.Module,
                 symbolic_network: nn.Module,
                 adapter: SymbolicNeuralAdapter):
        super().__init__()

        self.neural_network = neural_network
        self.symbolic_network = symbolic_network
        self.adapter = adapter

    def forward_neural(self, x: torch.Tensor) -> torch.Tensor:
        """神经网络前向传播"""
        return self.neural_network(x)

    def forward_symbolic(self, x: torch.Tensor) -> torch.Tensor:
        """符号网络前向传播"""
        return self.symbolic_network(x)

    def forward_bidirectional(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """双向前向传播"""
        neural_out = self.forward_neural(x)
        symbolic_rep, recon_neural = self.adapter(neural_out)
        symbolic_out = self.forward_symbolic(symbolic_rep)

        return {
            'neural_output': neural_out,
            'symbolic_representation': symbolic_rep,
            'symbolic_output': symbolic_out,
            'reconstructed_neural': recon_neural
        }


def create_distillation_system(teacher_dim: int, student_dim: int, symbolic_dim: int) -> Dict[str, Any]:
    """创建完整的蒸馏系统"""
    # 创建教师模型
    teacher = nn.Sequential(
        nn.Linear(teacher_dim, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, teacher_dim)
    )

    # 创建学生模型
    student = nn.Sequential(
        nn.Linear(student_dim, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, student_dim)
    )

    # 创建符号适配器
    adapter = SymbolicNeuralAdapter(student_dim, symbolic_dim)

    # 创建蒸馏器
    distiller = NeuralKnowledgeDistiller(teacher_dim, student_dim)

    # 创建双向管道
    pipeline = BidirectionalDistillationPipeline(
        teacher_model=teacher,
        student_model=student,
        symbolic_adapter=adapter,
        distiller=distiller
    )

    return {
        'teacher': teacher,
        'student': student,
        'adapter': adapter,
        'distiller': distiller,
        'pipeline': pipeline
    }


if __name__ == "__main__":
    # 测试知识蒸馏系统
    teacher_dim = 256
    student_dim = 128
    symbolic_dim = 64

    system = create_distillation_system(teacher_dim, student_dim, symbolic_dim)

    # 创建测试数据
    batch_size = 32
    x_teacher = torch.randn(batch_size, teacher_dim)
    x_student = torch.randn(batch_size, student_dim)

    print("知识蒸馏系统创建成功!")
    print(f"教师模型维度: {teacher_dim}")
    print(f"学生模型维度: {student_dim}")
    print(f"符号表示维度: {symbolic_dim}")

    # 测试管道
    pipeline = system['pipeline']
    results = pipeline(x_teacher)

    print(f"\n蒸馏损失: {results['losses']['total_loss'].item():.4f}")
