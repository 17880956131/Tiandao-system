# -*- coding: utf-8 -*-
"""
损失组件包 — P345 train_step 损失组件化改造

每个辅助损失独立成组件，通过 LossComponentRegistry 注册和创建。
"""
from .base import LossComponent, LossContext, LossComponentRegistry

# 导入所有具体组件（触发注册）
from .vision_recon import VisionReconLoss
from .audio_recon import AudioReconLoss
from .sensory_recon import SensoryReconLoss
from .snn_gradient_bridge import SNNGradientBridgeLoss
from .touch_recon import TouchReconLoss
from .memory_plasticity import MemoryPlasticityLoss
from .memory_sequence_distill import MemorySequenceDistillLoss
from .consciousness_gating import ConsciousnessGatingLoss
from .neurotransmitter_reg import NeurotransmitterRegLoss
from .attention_distill import AttentionDistillLoss
from .knowledge_graph_evolution import KnowledgeGraphEvolutionLoss
from .multimodal_joint_loss import MultimodalJointLossComponent

__all__ = [
    "LossComponent",
    "LossContext",
    "LossComponentRegistry",
    "VisionReconLoss",
    "AudioReconLoss",
    "SensoryReconLoss",
    "SNNGradientBridgeLoss",
    "TouchReconLoss",
    "MemoryPlasticityLoss",
    "MemorySequenceDistillLoss",
    "ConsciousnessGatingLoss",
    "NeurotransmitterRegLoss",
    "AttentionDistillLoss",
    "KnowledgeGraphEvolutionLoss",
    "MultimodalJointLossComponent",
]
