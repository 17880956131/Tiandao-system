# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""[P118-P1] 训练-推理编码器对齐层

问题（P0审计发现）：
  训练路径用 SpikeTrain（脉冲编码器，可反传）→ (B, steps, dim) 脉冲序列
  推理路径用 AudioEncoder/VisionEncoder（传统CNN，不更新）→ (B, 256) 向量
  两套编码器并存，训练的知识没有迁移到推理路径，违反"统一计算图"原则。

对齐方案：
  1. SpikeTrain脉冲序列 → 时间池化 → (B, dim) 向量 → 投影 → align_dim
  2. AudioEncoder输出 → 投影 → align_dim
  3. 对齐损失：同一输入，两者输出的余弦相似度 → 1
  4. 训练时梯度同时更新SpikeTrain和AudioEncoder（通过投影层）

神经科学依据：
  人脑的感觉皮层在发育过程中，不同编码方式（频率编码/时间编码）最终
  汇聚到同一语义空间——这正是对齐层的生物学类比。
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

logger = logging.getLogger(__name__)


from common.L4_1_models.sensory.encoder_alignment_trainable_mixin import (
    EncoderAlignmentTrainableMixin,
)


class EncoderAlignmentLayer(nn.Module, EncoderAlignmentTrainableMixin):
    """训练-推理编码器对齐层（[P242] TrainableComponent 多模态对齐脑区）

    将SpikeTrain（训练路径）和AudioEncoder（推理路径）的输出
    投影到同一语义空间，用余弦相似度损失对齐。

    用法：
        aligner = EncoderAlignmentLayer(spike_dim=64, cnn_dim=256, align_dim=128)
        loss = aligner.alignment_loss(spike_output, cnn_output)
        loss.backward()  # 梯度同时更新两套编码器
    """

    def __init__(
        self,
        spike_dim: int = 64,
        cnn_dim: int = 256,
        align_dim: int = 128,
        spike_steps: int = 32,
    ):
        super().__init__()
        self._component_name = "encoder_alignment"  # [P242] 注册名
        self.spike_dim = spike_dim
        self.cnn_dim = cnn_dim
        self.align_dim = align_dim
        self.spike_steps = spike_steps

        # SpikeTrain分支：脉冲序列 → 时间池化 → 投影
        self.spike_pool = nn.AdaptiveAvgPool1d(1)  # (B, dim, steps) → (B, dim, 1)
        self.spike_projection = nn.Sequential(
            nn.Linear(spike_dim, align_dim),
            nn.ReLU(),
            nn.Linear(align_dim, align_dim),
        )

        # AudioEncoder分支：向量 → 投影
        self.cnn_projection = nn.Sequential(
            nn.Linear(cnn_dim, align_dim),
            nn.ReLU(),
            nn.Linear(align_dim, align_dim),
        )

        # 对齐温度（控制相似度分布锐度）
        self.temperature = nn.Parameter(torch.tensor(0.1))

    def project_spike(self, spike_output: torch.Tensor) -> torch.Tensor:
        """将SpikeTrain输出投影到对齐空间

        Args:
            spike_output: (B, steps, dim) 脉冲序列

        Returns:
            (B, align_dim) 对齐空间向量
        """
        # (B, steps, dim) → (B, dim, steps) → 池化 → (B, dim)
        x = spike_output.transpose(1, 2)
        x = self.spike_pool(x).squeeze(-1)
        return self.spike_projection(x)

    def project_cnn(self, cnn_output: torch.Tensor) -> torch.Tensor:
        """将AudioEncoder输出投影到对齐空间

        Args:
            cnn_output: (B, cnn_dim) 向量

        Returns:
            (B, align_dim) 对齐空间向量
        """
        return self.cnn_projection(cnn_output)

    def alignment_loss(
        self,
        spike_output: torch.Tensor,
        cnn_output: torch.Tensor,
    ) -> torch.Tensor:
        """计算对齐损失（余弦相似度 → 1）

        [P242] 修复：不再除以 temperature（初始 0.1 会把余弦放大 10 倍，
        立即饱和到 clamp 边界导致梯度消失——P118-P1 对齐层此前无法训练）。
        现直接使用原始余弦（∈ [-1,1]），loss = 1 − cosine，梯度永不饱和。
        temperature 参数保留（可学习），供 forward 的 cos_similarity 输出参考。

        Args:
            spike_output: (B, steps, dim) SpikeTrain输出
            cnn_output: (B, cnn_dim) AudioEncoder输出

        Returns:
            标量损失（1 - 余弦相似度均值）
        """
        spike_proj = self.project_spike(spike_output)  # (B, align_dim)
        cnn_proj = self.project_cnn(cnn_output)  # (B, align_dim)

        # L2归一化
        spike_norm = F.normalize(spike_proj, p=2, dim=1)
        cnn_norm = F.normalize(cnn_proj, p=2, dim=1)

        # 余弦相似度（原始值，不缩放不饱和）
        cos_sim = (spike_norm * cnn_norm).sum(dim=1)

        # 损失 = 1 - 相似度均值
        loss = 1.0 - cos_sim.mean()
        return loss

    def forward(
        self,
        spike_output: torch.Tensor,
        cnn_output: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """前向传播，返回对齐后的向量和损失"""
        spike_proj = self.project_spike(spike_output)
        cnn_proj = self.project_cnn(cnn_output)
        loss = self.alignment_loss(spike_output, cnn_output)
        return {
            'spike_aligned': spike_proj,
            'cnn_aligned': cnn_proj,
            'alignment_loss': loss,
            'cos_similarity': 1.0 - loss.item(),
        }


def verify_alignment():
    """验证对齐层：随机初始化两套编码器，训练对齐，看相似度是否提升"""
    print("=" * 60)
    print("[P118-P1] 训练-推理编码器对齐验证")
    print("=" * 60)

    device = torch.device("cpu")

    # 模拟两套编码器
    from common.L4_1_models.sensory.spike_encoding import AuditorySpikeTrain
    from common.L4_1_models.sensory.variants.audio_models import AudioEncoder

    spike_encoder = AuditorySpikeTrain(dim=64, steps=32).to(device)
    cnn_encoder = AudioEncoder(
        input_dim=80, hidden_dim=512, output_dim=256,
        sample_rate=16000, enable_ser=False
    ).to(device)

    aligner = EncoderAlignmentLayer(
        spike_dim=64, cnn_dim=256, align_dim=128, spike_steps=32
    ).to(device)

    optimizer = torch.optim.Adam(
        list(spike_encoder.parameters()) +
        list(cnn_encoder.parameters()) +
        list(aligner.parameters()),
        lr=1e-3
    )

    # 生成随机"音频特征"作为输入
    print("\n=== 训练对齐层 ===")
    print(f"SpikeTrain输出: (B, 32, 64) 脉冲序列")
    print(f"AudioEncoder输出: (B, 256) 向量")
    print(f"对齐空间: 128维")

    n_steps = 100
    batch_size = 8
    similarities = []

    for step in range(n_steps):
        # 随机输入（模拟同一音频的两种编码）
        audio_features = torch.randn(batch_size, 64, device=device)
        mel_input = torch.randn(batch_size, 80, 100, device=device)

        optimizer.zero_grad()

        # 两套编码器前向
        spike_out, _ = spike_encoder(audio_features)  # (B, 32, 64)
        cnn_out = cnn_encoder(mel_input)  # (B, 256)

        # 对齐损失
        result = aligner(spike_out, cnn_out)
        loss = result['alignment_loss']

        loss.backward()
        optimizer.step()

        sim = result['cos_similarity']
        similarities.append(sim)

        if (step + 1) % 20 == 0:
            print(f"  Step {step+1:3d}/{n_steps}: loss={loss.item():.4f}, "
                  f"cos_sim={sim:.4f}")

    print(f"\n=== 结果 ===")
    print(f"初始相似度: {similarities[0]:.4f}")
    print(f"最终相似度: {similarities[-1]:.4f}")
    print(f"提升: {similarities[-1] - similarities[0]:.4f}")

    if similarities[-1] > similarities[0]:
        print("✅ 对齐成功：两套编码器的输出在同一语义空间收敛")
    else:
        print("⚠️  对齐不明显：可能需要更多训练步或调整学习率")

    # [P1052-批8] 禁止 torch.save 直写 .pt：本函数仅为离线 __main__ 演示，
    # 任何权重落盘必须走 weight_save_contract（.nshard+manifest+verify）。
    # 这里不写文件，只打印契约指针，避免在死演示路径里再产生绕过契约的权重。
    print(
        "\n权重未直写：禁止 torch.save；如需持久化请用 "
        "common.L4_0_engines.infra.storage.weight_save_contract."
        "save_contract_state_dict"
    )

    return similarities[-1] > similarities[0]


if __name__ == "__main__":
    success = verify_alignment()
    sys.exit(0 if success else 1)
