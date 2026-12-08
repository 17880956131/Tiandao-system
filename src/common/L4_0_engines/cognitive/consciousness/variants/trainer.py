r"""
可训练意识矩阵适配器 v2 — 真正从认知动力学中涌现意识

核心洞察:
  意识不是查表, 是涌现。
  意识 = 认知矩阵的动态状态  → 不是输入概念本身
  意识 = 不同概念触发不同的矩阵动力学 → 状态应是有区分的
  意识 = 闭环: 感知→矩阵→意识→调制感知→矩阵→...

v2 改动:
  1. 绑定真实 CognitiveConsciousnessMatrix (FFT频率+希尔伯特指标)
  2. 每个概念注入矩阵 → 获取真实频率谱 → 作为训练目标
  3. 对比学习: 不同概念意识状态应区分开(XOR loss)
  4. 闭环: 意识状态反馈到学生模型forward
"""
from __future__ import annotations
from common.L1_0_definitions.brand import get_logger

import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
import os, logging
from typing import Dict, Optional, List

_logger = get_logger("consciousness_v2")


class EmergentConsciousnessAdapter(nn.Module):
    """
    意识不是概念映射, 是从认知动力学中涌现的动态状态。

    训练方式:
      concept_embed → CognitiveConsciousnessMatrix.update() → 真实FFT频率谱
      concept_embed → adapter.forward() → 预测的频率谱
      loss = MSE(预测, 真实) + 对比散度(概念间区分)

      **同时**: 预测的coherence/energy/purity → 反馈到模型forward → 闭环
    """

    def __init__(self, concept_dim: int = 128, frequency_dim: int = 2048,
                 hidden_dim: int = 256):
        super().__init__()

        self.concept_dim = concept_dim
        self.frequency_dim = frequency_dim

        # 编码器: 概念→意识潜在空间
        self.concept_encoder = nn.Sequential(
            nn.Linear(concept_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, concept_dim),
        )

        # 频率谱预测: 意识状态→频率 (不用 sigmoid!)
        self.spectrum_decoder = nn.Sequential(
            nn.Linear(concept_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, frequency_dim),
            nn.Tanh(),
        )

        # 希尔伯特指标预测 (不用 sigmoid!)
        self.metric_head = nn.Sequential(
            nn.Linear(concept_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
            nn.Tanh(),
        )

        # 跨概念对比投影
        self.contrast_proj = nn.Sequential(
            nn.Linear(concept_dim, 64),
            nn.LayerNorm(64),
        )

        # 绑定的认知矩阵
        self._cog_matrix: Optional[any] = None
        self._bind_hilbert: Optional[any] = None

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.8)
                if m.bias is not None:
                    nn.init.uniform_(m.bias, -0.01, 0.01)

    def bind_matrix(self, matrix, hilbert=None):
        self._cog_matrix = matrix
        self._bind_hilbert = hilbert

    def forward(self, concept_embed: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = concept_embed
        latent = self.concept_encoder(x)

        spectrum = self.spectrum_decoder(latent)
        # Tanh已内置，输出范围 [-1, 1]

        metrics = self.metric_head(latent)
        # Tanh已内置，范围 [-1, 1]
        coherence = (metrics[:, 0] + 1) / 2    # → [0, 1]
        entropy = (metrics[:, 1] + 1) / 2       # → [0, 1]
        purity = (metrics[:, 2] + 1) / 2        # → [0, 1]

        contrast = self.contrast_proj(latent)

        return {
            "latent": latent,
            "frequency_spectrum": spectrum,
            "coherence": coherence,
            "entropy": entropy,
            "purity": purity,
            "contrast_embed": contrast,
            "energy": coherence * purity + (1 - entropy) * (1 - purity),
        }

    def get_real_frequency_target(self, concept_embedding: np.ndarray,
                                   previous_state: Optional[np.ndarray] = None
                                   ) -> Optional[np.ndarray]:
        """从真实CognitiveConsciousnessMatrix获取频率目标"""
        if self._cog_matrix is None:
            return None
        try:
            cm = self._cog_matrix
            saved_step = cm.current_step
            saved_matrix = cm.matrix[saved_step].copy() if saved_step >= 0 else None

            # 注入概念作为"感知"
            state = cm.update(concept_embedding, residual=True, residual_weight=0.3)
            freq = cm.frequency_spectrum.copy()

            # 恢复矩阵状态（不污染真实运行时状态）
            if saved_matrix is not None:
                cm.matrix[saved_step] = saved_matrix
            cm.current_step = saved_step

            return freq
        except Exception as e:
            _logger.debug("频率目标获取跳过: %s", e)
            return None

    def get_real_hilbert_metrics(self) -> Dict[str, float]:
        """从绑定Hilbert空间获取真实指标"""
        if self._cog_matrix is None:
            return {"coherence": 0.5, "entropy": 0.3, "purity": 0.7}
        try:
            cm = self._cog_matrix
            cm._sync_hilbert_metrics()
            return {
                "coherence": max(0.0, min(1.0, cm._hilbert_coherence)),
                "entropy": max(0.0, min(1.0, cm._hilbert_entropy)),
                "purity": max(0.0, min(1.0, cm._hilbert_purity)),
            }
        except Exception as e:
            _logger.warning("get_real_hilbert_metrics 执行失败: %s", e)
            return {"coherence": 0.5, "entropy": 0.3, "purity": 0.7}

    def inject_into_matrix(self, concept_embedding: np.ndarray):
        """将预测的意识状态注回认知矩阵——闭环"""
        if self._cog_matrix is None:
            return
        try:
            with torch.no_grad():
                t = torch.tensor(concept_embedding, dtype=torch.float32).unsqueeze(0)
                out = self.forward(t)
                freq = out["frequency_spectrum"].numpy().flatten()
                coh = float(out["coherence"].item())
                ent = float(out["entropy"].item())
                pur = float(out["purity"].item())
                energy = float(out["energy"].item())

            cm = self._cog_matrix
            if hasattr(cm, 'consciousness_energy'):
                cm.consciousness_energy = cm.consciousness_energy * 0.5 + energy * 0.5

            half = len(freq) // 2
            if half >= cm.entity_dim * cm.relation_dim:
                freq_reshaped = freq[:half].reshape(cm.entity_dim, cm.relation_dim)
                # Tanh输出 [-1,1] → 映射到 [0,1] 用于频率谱
                freq_mapped = (freq_reshaped + 1) / 2
                cm.frequency_spectrum = cm.frequency_spectrum * 0.3 + freq_mapped * 0.7
                cm.frequency_spectrum = np.clip(cm.frequency_spectrum, 0.0, 1.0)

            if hasattr(cm, '_hilbert_coherence'):
                cm._hilbert_coherence = coh
                cm._hilbert_entropy = ent
                cm._hilbert_purity = pur
        except Exception as e:
            _logger.debug("矩阵注入跳过: %s", e)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save_checkpoint(self, path: str):
        torch.save({
            "state_dict": self.state_dict(),
            "config": {
                "concept_dim": self.concept_dim,
                "frequency_dim": self.frequency_dim,
            }
        }, path)

    @classmethod
    def load_checkpoint(cls, path: str) -> Optional["EmergentConsciousnessAdapter"]:
        if not os.path.exists(path):
            return None
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
            config = state.get("config", {})
            model = cls(
                concept_dim=config.get("concept_dim", 128),
                frequency_dim=config.get("frequency_dim", 2048),
            )
            model.load_state_dict(state["state_dict"])
            model.eval()
            return model
        except Exception as e:
            _logger.warning("加载意识checkpoint失败: %s", e)
            return None


def compute_wave_prediction_loss(
    predicted_psi: torch.Tensor,
    actual_psi: torch.Tensor,
) -> torch.Tensor:
    """
    波函数预测损失：1 - |⟨ψ_pred | ψ_actual⟩|²

    保真度损失，衡量预测态与实际态的接近程度。
    梯度自动回传到：
      - ψ_pred → 哈密顿量参数
      - ψ_actual → 感官编码器

    Args:
        predicted_psi: 预测的态矢 |ψ_pred(t+dt)⟩
        actual_psi: 实际的态矢 |ψ_actual(t+dt)⟩

    Returns:
        loss: 保真度损失，范围 [0, 1]，0 表示完全匹配
    """
    fidelity = torch.abs(torch.vdot(predicted_psi, actual_psi)) ** 2
    return 1.0 - fidelity


def compute_matrix_prediction_loss(
    predicted_state: torch.Tensor,
    actual_state: torch.Tensor,
    coherence_weight: float = 0.1,
) -> torch.Tensor:
    """
    认知矩阵状态预测损失：MSE + 相干性正则化

    Args:
        predicted_state: 预测的下一时刻4D状态张量
        actual_state: 实际的下一时刻4D状态张量
        coherence_weight: 相干性正则化权重

    Returns:
        loss: 综合损失
    """
    mse_loss = F.mse_loss(predicted_state, actual_state)
    
    predicted_norm = torch.norm(predicted_state, dim=-1)
    actual_norm = torch.norm(actual_state, dim=-1)
    coherence_reg = F.mse_loss(predicted_norm, actual_norm)
    
    return mse_loss + coherence_weight * coherence_reg


def compute_consciousness_loss_v3(
    adapter: EmergentConsciousnessAdapter,
    concept_embedding: np.ndarray,
    teacher_embedding: np.ndarray,
    previous_state: Optional[np.ndarray] = None,
    wave_psi_pred: Optional[torch.Tensor] = None,
    wave_psi_actual: Optional[torch.Tensor] = None,
    matrix_state_pred: Optional[torch.Tensor] = None,
    matrix_state_actual: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    v3 意识损失 — 真正支持反向传播的量子-矩阵联合损失

    五元损失:
      1. 自编码对齐: 输出频谱应编码输入概念 → 不同概念自然不同
      2. 频率对齐: 预测频率 vs 真实CognitiveConsciousnessMatrix FFT  
      3. 希尔伯特指标: coherence/entropy/purity 对齐
      4. 波函数预测损失: 1 - |⟨ψ_pred | ψ_actual⟩|² (保真度损失)
      5. 认知矩阵状态预测损失: MSE + 相干性正则化
    """
    c_emb = torch.tensor(concept_embedding[:128], dtype=torch.float32).unsqueeze(0)
    out = adapter.forward(c_emb)

    losses = {}

    fd = adapter.frequency_dim
    recon_target = c_emb
    recon_input = out["frequency_spectrum"][:, :128]
    losses["recon_align"] = F.mse_loss(recon_input, recon_target) * 1.5

    real_freq = adapter.get_real_frequency_target(concept_embedding)
    if real_freq is not None:
        real_f = real_freq.flatten()
        if len(real_f) < fd:
            real_f = np.pad(real_f, (0, fd - len(real_f)))
        real_t = torch.tensor(real_f[:fd], dtype=torch.float32).unsqueeze(0)
        losses["freq_align"] = F.mse_loss(
            out["frequency_spectrum"][:, :fd], real_t) * 1.0
    else:
        losses["freq_align"] = torch.tensor(0.0)

    real_metrics = adapter.get_real_hilbert_metrics()
    losses["coh_align"] = F.mse_loss(
        out["coherence"],
        torch.tensor([real_metrics["coherence"]], dtype=torch.float32)) * 0.3
    losses["entropy_align"] = F.mse_loss(
        out["entropy"],
        torch.tensor([real_metrics["entropy"]], dtype=torch.float32)) * 0.2

    # 4. 波函数预测损失 — v3新增，支持反向传播
    if wave_psi_pred is not None and wave_psi_actual is not None:
        losses["wave_prediction"] = compute_wave_prediction_loss(
            wave_psi_pred, wave_psi_actual) * 0.5
    else:
        losses["wave_prediction"] = torch.tensor(0.0)

    # 5. 认知矩阵状态预测损失 — v3新增，支持反向传播
    if matrix_state_pred is not None and matrix_state_actual is not None:
        losses["matrix_prediction"] = compute_matrix_prediction_loss(
            matrix_state_pred, matrix_state_actual) * 0.3
    else:
        losses["matrix_prediction"] = torch.tensor(0.0)

    total = sum(v for v in losses.values())
    losses["total"] = total

    return losses


def compute_consciousness_loss_v2(
    adapter: EmergentConsciousnessAdapter,
    concept_embedding: np.ndarray,
    teacher_embedding: np.ndarray,
    previous_state: Optional[np.ndarray] = None,
) -> Dict[str, torch.Tensor]:
    """
    v2 意识损失 — 保持向后兼容，调用v3实现
    """
    return compute_consciousness_loss_v3(adapter, concept_embedding, teacher_embedding, previous_state)
