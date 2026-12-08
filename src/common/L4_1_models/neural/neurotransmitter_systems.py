# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
neurotransmitter_systems.py
=======================================
六大神经递质 / 调质系统的功能模型，补全 brain_core.py 中缺少的四种:

  1. SerotoninStabilizer        (血清素系统)    — 情绪基线稳定 + 冲动控制
  2. GlutamateExcitatoryNetwork  (谷氨酸系统)    — 兴奋性突触传导 + LTP 可塑性
  3. AcetylcholineArousal        (乙酰胆碱系统)  — 注意力门控 + 觉醒调节
  4. NoradrenalineAlertness      (去甲肾上腺系统) — 警觉增益 + 应急响应
  5. OccipitalVisualCortex       (枕叶视觉皮层)  — V1/V2/V4 层级特征提取

生物学依据:
  - 血清素 (5-HT): 中缝核 → 全脑投射, 调节情绪/睡眠/食欲, 低水平与抑郁/冲动相关
  - 谷氨酸 (Glu): 主要兴奋性递质, NMDA/AMPA 受体介导 LTP/LTD, 是学习的基础
  - 乙酰胆碱 (ACh): 基底前脑 → 皮层投射, 调节注意力和觉醒, ACh 释放增加皮层激活
  - 去甲肾上腺素 (NE): 蓝斑核 → 全脑投射, 应激时大量释放, 提高警觉和信号噪声比
  - 枕叶皮层: V1(初级视觉) → V2(轮廓/纹理) → V4(颜色/形状), 层级特征提取

信号流:
    感觉输入 → 枕叶V1/V2/V4(特征提取) → 丘脑门控
                    ↓
    ACh(注意力增益) → 皮层激活增强
    NE(警觉增益)   → 信号噪声比提升
    5-HT(情绪稳定) → 抑制过激反应
    Glu(LTP/STDP)  → 突触可塑性驱动学习
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# 1. 血清素系统 (SerotoninStabilizer) — 情绪稳定 + 冲动控制
# ===========================================================================
class SerotoninStabilizer(nn.Module):
    """
    血清素系统: 中缝核 (Raphe Nuclei) 的 5-HT 投射。

    生物学依据:
      - 5-HT 稳定情绪基线, 低 5-HT → 冲动攻击行为增加
      - 5-HT 调节睡眠-觉醒周期 (与褪黑素通路交叉)
      - SSRI 类药物通过抑制 5-HT 再摄取来提升突触间 5-HT 水平

    在本系统中的作用:
      - 接收情绪激活向量, 计算"情绪偏离度" (当前情绪 vs 基线)
      - 偏离过大时释放 5-HT 做负反馈抑制
      - 输出 serotonin_level 调制情绪模块的增益

    >>> ss = SerotoninStabilizer(emotion_dim=8)
    >>> result = ss(emotion_vec=np.array([0.1, 0.9, 0.3, 0.2, 0.1, 0.8, 0.2, 0.1]))
    >>> result['serotonin_level']
    """

    _tiandao_meta = {
        "name": "serotonin_stabilizer",
        "brain_region": "serotonergic",
        "brain_function": "中缝核 — 血清素情绪稳定与冲动控制",
        "capabilities": ["mood_stabilization", "impulse_control", "sleep_regulation"],
        "call_site": "aux_post",
        "call_method": "stabilize",
        "call_interval": 2,
        "priority": 55,
        "pyramid_direction": "down",
        "target_system": "emotion_system",
        "trainable": True,
        "train_method": "train_sensory_step",
        "train_interval": 5,
    }

    def __init__(self, emotion_dim: int = 8, baseline: float = 0.4,
                 reuptake_rate: float = 0.08):
        super().__init__()
        self.emotion_dim = emotion_dim
        self.baseline = baseline              # 情绪基线 (健康水平)
        self.reuptake_rate = reuptake_rate    # 5-HT 再摄取速率 (SSRI 会降低此值)

        # --- 情绪基线编码器 ---
        self.baseline_encoder = nn.Sequential(
            nn.Linear(emotion_dim, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

        # --- 5-HT 释放门控 (偏离度越大, 释放越多) ---
        self.release_gate = nn.Sequential(
            nn.Linear(emotion_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

        self.emotion_history: List[np.ndarray] = []
        self.serotonin_level = 0.4
        self._t = 0

    def forward(self, emotion_vec: np.ndarray) -> Dict[str, Any]:
        """
        血清素稳态调节。
        输入: emotion_vec — 当前情绪激活向量 (emotion_dim 维, 0~1)
        返回: {'serotonin_level': 5-HT水平, 'deviation': 情绪偏离度,
               'stabilized_emotion': 调节后的情绪向量, 'impulse_inhibition': 冲动抑制强度}
        """
        self._t += 1
        emo = np.asarray(emotion_vec, dtype=np.float32).flatten()
        if len(emo) < self.emotion_dim:
            emo = np.pad(emo, (0, self.emotion_dim - len(emo)))
        emo = emo[:self.emotion_dim]

        emo_t = torch.from_numpy(emo).unsqueeze(0)

        # --- 计算情绪基线 ---
        baseline_val = float(self.baseline_encoder(emo_t).squeeze().detach())

        # --- 计算情绪偏离度 (方差越大, 偏离越严重) ---
        deviation = float(np.std(emo))
        max_dev = float(np.max(np.abs(emo - baseline_val)))

        # --- 5-HT 释放: 偏离越大, 释放越多 (负反馈) ---
        release_signal = self.release_gate(emo_t)
        release = float(release_signal.squeeze().detach())

        # 5-HT 水平动态更新: 释放 - 再摄取
        self.serotonin_level += release * 0.1
        self.serotonin_level -= self.reuptake_rate
        self.serotonin_level = float(np.clip(self.serotonin_level, 0.05, 0.95))

        # --- 冲动抑制: 5-HT 越高, 抑制越强 ---
        impulse_inhibition = float(1.0 / (1.0 + math.exp(
            -(self.serotonin_level - 0.4) * 5.0
        )))

        # --- 稳定后的情绪: 向基线拉回 ---
        stabilized = emo * (1.0 - impulse_inhibition * 0.3) + \
                     baseline_val * (impulse_inhibition * 0.3)
        stabilized = np.clip(stabilized, 0.0, 1.0)

        self.emotion_history.append(emo.copy())
        if len(self.emotion_history) > 50:
            self.emotion_history.pop(0)

        return {
            "serotonin_level": self.serotonin_level,
            "deviation": deviation,
            "max_deviation": max_dev,
            "stabilized_emotion": stabilized,
            "impulse_inhibition": impulse_inhibition,
            "baseline": baseline_val,
        }

    def get_mood_stability(self) -> float:
        """返回情绪稳定度 (0~1, 越高越稳定)"""
        if len(self.emotion_history) < 3:
            return 0.5
        recent = np.array(self.emotion_history[-10:])
        avg_std = float(np.mean(np.std(recent, axis=0)))
        return float(1.0 / (1.0 + avg_std * 5.0))

    def train_sensory_step(self, sensory_tensor: torch.Tensor) -> Dict[str, Any]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        x = sensory_tensor.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.size(-1) < self.emotion_dim:
            x = F.pad(x, (0, self.emotion_dim - x.size(-1)))
        x = x[:, :self.emotion_dim]
        baseline_pred = self.baseline_encoder(x)
        release_pred = self.release_gate(x)
        # 自监督: 基线应接近均值, 释放应与偏离度相关
        target_baseline = x.mean(dim=-1, keepdim=True)
        loss = F.mse_loss(baseline_pred, target_baseline) + \
               F.mse_loss(release_pred, (x.std(dim=-1, keepdim=True)).clamp(0, 1))
        # [P207] 修复：移除自 backward，由训练引擎统一调度 backward
        # 返回 tensor loss 保留计算图，包装器会优先用 'loss' key
        return {
            'loss': loss,  # 保留计算图的 tensor loss
            'recon_loss': float(loss.item()),
            'name': 'serotonin',
        }


# ===========================================================================
# 2. 谷氨酸兴奋性网络 (GlutamateExcitatoryNetwork) — LTP / STDP 可塑性
# ===========================================================================
class GlutamateExcitatoryNetwork(nn.Module):
    """
    谷氨酸系统: 主要兴奋性神经递质, 通过 NMDA/AMPA 受体驱动突触可塑性。

    生物学依据:
      - AMPA 受体: 快速兴奋传递 (毫秒级)
      - NMDA 受体: 电压依赖性, 钙离子内流触发 LTP (长时程增强)
      - STDP (Spike-Timing-Dependent Plasticity): pre-before-post → LTP, 反之 → LTD
      - 谷氨酸过剩 → 兴奋性毒性 (癫痫模拟)

    在本系统中的作用:
      - 模拟 AMPA 快速传导 + NMDA 慢速可塑性
      - STDP 规则驱动突触权重更新
      - 输出可塑性信号调制全局学习率

    >>> gen = GlutamateExcitatoryNetwork(input_dim=32, hidden_dim=64)
    >>> result = gen(torch.randn(1, 32), pre_spike=torch.randn(1, 32), post_spike=torch.randn(1, 32))
    """

    _tiandao_meta = {
        "name": "glutamate_excitatory",
        "brain_region": "glutamatergic",
        "brain_function": "谷氨酸 — 兴奋性传导与突触可塑性",
        "capabilities": ["excitatory_transmission", "ltp", "stdp", "synaptic_plasticity"],
        "call_site": "encode_pre",
        "call_method": "transmit",
        "call_interval": 1,
        "priority": 30,
        "pyramid_direction": "up",
        "target_system": "learning_system",
        "trainable": True,
        "train_method": "train_sensory_step",
        "train_interval": 5,
    }

    def __init__(self, input_dim: int = 32, hidden_dim: int = 64,
                 nmda_gain: float = 0.3, ampa_tau: float = 5.0,
                 stdp_lr: float = 0.01):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.nmda_gain = nmda_gain          # NMDA 增益 (慢速可塑性强度)
        self.ampa_tau = ampa_tau            # AMPA 时间常数 (ms)
        self.stdp_lr = stdp_lr              # STDP 学习率

        # --- AMPA 快速传导通路 ---
        self.ampa_pathway = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )

        # --- NMDA 慢速可塑性通路 (电压依赖) ---
        self.nmda_pathway = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),   # NMDA 需要"去极化"才能完全激活
        )

        # --- STDP 突触权重矩阵 ---
        self.synaptic_weights = nn.Parameter(
            torch.randn(input_dim, hidden_dim) * 0.1
        )

        # --- 兴奋性稳态监控 ---
        self.excitability_history: List[float] = []
        self._t = 0

    def forward(
        self,
        x: torch.Tensor,
        pre_spike: Optional[torch.Tensor] = None,
        post_spike: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        谷氨酸兴奋性传导 + 可塑性更新。
        输入: x — 当前输入特征
              pre_spike — 突触前脉冲 (用于 STDP)
              post_spike — 突触后脉冲 (用于 STDP)
        返回: {'excitatory_output': 兴奋性输出, 'ampa_signal': AMPA快信号,
               'nmda_signal': NMDA慢信号, 'plasticity': 突触变化量, 'excitability': 兴奋度}
        """
        self._t += 1
        x = x.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)

        # --- AMPA 快速传导 ---
        ampa_signal = self.ampa_pathway(x)

        # --- NMDA 慢速传导 (依赖膜电位/输入强度) ---
        voltage = torch.sigmoid(x.mean(dim=-1, keepdim=True))  # 简化的膜电位
        nmda_signal = self.nmda_pathway(x) * (self.nmda_gain + voltage)

        # --- 突触传导 (加权) ---
        synaptic_output = torch.matmul(x, self.synaptic_weights)

        # --- 兴奋性输出 = AMPA + NMDA + 突触 ---
        excitatory_output = ampa_signal + nmda_signal * 0.5 + synaptic_output * 0.3

        # --- STDP 突触可塑性 ---
        plasticity = 0.0
        if pre_spike is not None and post_spike is not None:
            pre = pre_spike.float()
            post = post_spike.float()
            if pre.dim() == 1:
                pre = pre.unsqueeze(0)
            if post.dim() == 1:
                post = post.unsqueeze(0)

            # STDP: Δw = η * (pre·post^T) — 正相关 → LTP
            # 简化的 Hebbian + anti-Hebbian
            if pre.size(-1) == self.input_dim and post.size(-1) == self.hidden_dim:
                delta_w = self.stdp_lr * torch.matmul(
                    pre.T, post
                ) - self.stdp_lr * 0.1 * self.synaptic_weights
                with torch.no_grad():
                    self.synaptic_weights += delta_w
                    self.synaptic_weights.clamp_(-1.0, 1.0)
                plasticity = float(torch.norm(delta_w).item())

        # --- 兴奋度监控 (防止兴奋性毒性) ---
        excitability = float(torch.mean(torch.relu(excitatory_output)).item())
        self.excitability_history.append(excitability)
        if len(self.excitability_history) > 50:
            self.excitability_history.pop(0)

        return {
            "excitatory_output": excitatory_output,
            "ampa_signal": ampa_signal,
            "nmda_signal": nmda_signal,
            "plasticity": plasticity,
            "excitability": excitability,
            "weight_norm": float(torch.norm(self.synaptic_weights).item()),
        }

    def get_plasticity_rate(self) -> float:
        """返回当前可塑性水平 (0~1, 越高学习能力越强)"""
        if not self.excitability_history:
            return 0.5
        recent = self.excitability_history[-10:]
        avg = sum(recent) / len(recent)
        return float(1.0 / (1.0 + math.exp(-(avg - 0.3) * 5.0)))

    def train_sensory_step(self, sensory_tensor: torch.Tensor) -> Dict[str, Any]:
        x = sensory_tensor.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.size(-1) < self.input_dim:
            x = F.pad(x, (0, self.input_dim - x.size(-1)))
        x = x[:, :self.input_dim]

        ampa = self.ampa_pathway(x)
        nmda = self.nmda_pathway(x)
        # 自监督: AMPA + NMDA 应能重建输入的统计特征
        combined = ampa + nmda
        target = x[:, :self.hidden_dim] if x.size(-1) >= self.hidden_dim else \
                 F.pad(x, (0, self.hidden_dim - x.size(-1)))
        loss = F.mse_loss(combined, target.detach() * 0.5) * 0.01
        # [P207] 修复：移除自 backward，由训练引擎统一调度 backward
        return {
            'loss': loss,
            'recon_loss': float(loss.item()),
            'name': 'glutamate',
        }


# ===========================================================================
# 3. 乙酰胆碱系统 (AcetylcholineArousal) — 注意力门控 + 觉醒调节
# ===========================================================================
class AcetylcholineArousal(nn.Module):
    """
    乙酰胆碱系统: 基底前脑 (Basal Forebrain) → 皮层投射。

    生物学依据:
      - ACh 释放增加皮层激活, 提高注意力和信号处理效率
      - ACh 门控"自上而下注意力", 增强任务相关信号, 抑制无关信号
      - ACh 水平在清醒时高, 睡眠时低
      - ACh 调节 Theta 频段 (4-8 Hz) 与注意力相关

    在本系统中的作用:
      - 接收任务相关性信号, 计算注意力增益
      - 输出 ACh 水平调制丘脑门控 + 皮层增益
      - 实现信号选择性增强 (SNR 提升)

    >>> ach = AcetylcholineArousal(signal_dim=32)
    >>> result = ach(torch.randn(1, 32), task_relevance=torch.tensor([0.8]))
    """

    _tiandao_meta = {
        "name": "acetylcholine_arousal",
        "brain_region": "cholinergic",
        "brain_function": "基底前脑 — 乙酰胆碱注意力门控与觉醒调节",
        "capabilities": ["attention_gating", "arousal_control", "snr_enhancement"],
        "call_site": "encode_pre",
        "call_method": "modulate",
        "call_interval": 1,
        "priority": 35,
        "pyramid_direction": "down",
        "target_system": "attention_system",
        "trainable": True,
        "train_method": "train_sensory_step",
        "train_interval": 5,
    }

    def __init__(self, signal_dim: int = 32, ach_baseline: float = 0.3,
                 attention_gain: float = 2.0):
        super().__init__()
        self.signal_dim = signal_dim
        self.ach_baseline = ach_baseline        # ACh 基线水平
        self.attention_gain = attention_gain    # 注意力增益倍数

        # --- 任务相关性编码器 (输入信号 → 注意力权重) ---
        self.attention_encoder = nn.Sequential(
            nn.Linear(signal_dim, 16),
            nn.Tanh(),
            nn.Linear(16, signal_dim),
            nn.Sigmoid(),   # 0~1 的注意力权重
        )

        # --- ACh 释放调控 (任务相关 → ACh 升高) ---
        self.ach_release = nn.Sequential(
            nn.Linear(1, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )

        # --- Theta 频段振荡器 (4-8 Hz, 模拟注意力节律) ---
        self.theta_phase = 0.0
        self.theta_freq = 6.0   # Hz

        self.ach_level = ach_baseline
        self.attention_history: List[float] = []
        self._t = 0

    def forward(
        self,
        signal: torch.Tensor,
        task_relevance: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        乙酰胆碱注意力调制。
        输入: signal — 输入信号
              task_relevance — 任务相关性 (0~1, 标量)
        返回: {'modulated_signal': 调制后信号, 'ach_level': ACh水平,
               'attention_weights': 注意力权重, 'snr': 信号噪声比增益,
               'theta_phase': 当前theta相位}
        """
        self._t += 1
        x = signal.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)

        # --- 计算注意力权重 ---
        attention_weights = self.attention_encoder(x)

        # --- ACh 释放 ---
        if task_relevance is not None:
            tr = task_relevance.float().view(-1, 1)
            release = float(self.ach_release(tr).squeeze().detach())
        else:
            # 默认: 根据信号方差估计任务相关性
            tr_val = float(x.std().item())
            release = float(self.ach_release(
                torch.tensor([[tr_val]], dtype=torch.float32)
            ).squeeze().detach())

        self.ach_level = 0.9 * self.ach_level + 0.1 * (
            self.ach_baseline + release * 0.6
        )
        self.ach_level = float(np.clip(self.ach_level, 0.05, 0.95))

        # --- Theta 振荡更新 ---
        self.theta_phase += 2 * math.pi * self.theta_freq * 0.001  # 1ms 步长
        if self.theta_phase > 2 * math.pi:
            self.theta_phase -= 2 * math.pi

        # --- 信号调制: ACh 增强注意力增益 ---
        ach_gain = self.ach_level * self.attention_gain
        modulated = x * (1.0 + ach_gain * attention_weights)

        # --- SNR 估算 ---
        signal_power = float(torch.mean(x ** 2).item())
        noise_power = float(torch.mean(
            (x - x.mean(dim=-1, keepdim=True)) ** 2
        ).item()) + 1e-8
        original_snr = signal_power / noise_power
        modulated_snr = float(torch.mean(modulated ** 2).item()) / (
            float(torch.mean(
                (modulated - modulated.mean(dim=-1, keepdim=True)) ** 2
            ).item()) + 1e-8
        )
        snr_gain = modulated_snr / (original_snr + 1e-8)

        self.attention_history.append(float(attention_weights.mean().item()))
        if len(self.attention_history) > 50:
            self.attention_history.pop(0)

        return {
            "modulated_signal": modulated,
            "ach_level": self.ach_level,
            "attention_weights": attention_weights.detach(),
            "snr_gain": snr_gain,
            "theta_phase": self.theta_phase,
            "release": release,
        }

    def get_attention_focus(self) -> float:
        """返回当前注意力集中度 (0~1)"""
        if not self.attention_history:
            return 0.3
        recent = self.attention_history[-10:]
        avg = sum(recent) / len(recent)
        return float(min(1.0, avg * 2.0))

    def train_sensory_step(self, sensory_tensor: torch.Tensor) -> Dict[str, Any]:
        x = sensory_tensor.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.size(-1) < self.signal_dim:
            x = F.pad(x, (0, self.signal_dim - x.size(-1)))
        x = x[:, :self.signal_dim]

        attn = self.attention_encoder(x)
        # 自监督: 注意力权重应稀疏 (信息瓶颈)
        entropy = -torch.sum(attn * torch.log(attn + 1e-8), dim=-1).mean()
        sparsity_loss = entropy * 0.1  # 鼓励低熵 = 集中注意力
        recon_loss = F.mse_loss(x * attn, x.detach() * attn.detach()) * 0.01
        loss = sparsity_loss + recon_loss
        # [P207] 修复：移除自 backward，由训练引擎统一调度 backward
        return {
            'loss': loss,
            'recon_loss': float(loss.item()),
            'name': 'acetylcholine',
        }


# ===========================================================================
# 4. 去甲肾上腺素系统 (NoradrenalineAlertness) — 警觉增益 + 应急响应
# ===========================================================================
class NoradrenalineAlertness(nn.Module):
    """
    去甲肾上腺素系统: 蓝斑核 (Locus Coeruleus) → 全脑 NE 投射。

    生物学依据:
      - LC-NE 系统是大脑的"警报中心"
      - 低频放电 (tonic): 维持基线警觉
      - 高频爆发 (phasic): 应急响应, 提高决策准确度
      - NE 释放增加信噪比, 优化决策网络
      - Yerkes-Dodson 法则: 适度 NE → 最佳表现; 过高 → 焦虑; 过低 → 嗜睡

    在本系统中的作用:
      - 接收"紧急度"信号, 计算 NE 释放量
      - 输出 alertness_level 调制全局增益
      - 实现"战或逃"响应的信号增益

    >>> na = NoradrenalineAlertness(signal_dim=32)
    >>> result = na(torch.randn(1, 32), urgency=0.7, stress=0.3)
    """

    _tiandao_meta = {
        "name": "noradrenaline_alertness",
        "brain_region": "noradrenergic",
        "brain_function": "蓝斑核 — 去甲肾上腺素警觉与应急响应",
        "capabilities": ["alertness", "stress_response", "snr_optimization"],
        "call_site": "encode_pre",
        "call_method": "alert",
        "call_interval": 1,
        "priority": 25,
        "pyramid_direction": "down",
        "target_system": "consciousness_system",
        "trainable": True,
        "train_method": "train_sensory_step",
        "train_interval": 5,
    }

    def __init__(self, signal_dim: int = 32, ne_baseline: float = 0.2,
                 max_gain: float = 3.0):
        super().__init__()
        self.signal_dim = signal_dim
        self.ne_baseline = ne_baseline       # 基线 NE (tonic 放电)
        self.max_gain = max_gain             # 最大增益倍数

        # --- 紧急度评估网络 ---
        self.urgency_detector = nn.Sequential(
            nn.Linear(signal_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

        # --- NE 释放门控 (phasic 爆发) ---
        self.ne_release_gate = nn.Sequential(
            nn.Linear(2, 8),     # urgency + stress
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )

        # --- 增益调制网络 ---
        self.gain_modulator = nn.Sequential(
            nn.Linear(signal_dim, signal_dim),
            nn.Tanh(),
        )

        self.ne_level = ne_baseline
        self.alertness_history: List[float] = []
        self._t = 0
        self._phasic_burst = 0.0

    def forward(
        self,
        signal: torch.Tensor,
        urgency: float = 0.0,
        stress: float = 0.0,
    ) -> Dict[str, Any]:
        """
        去甲肾上腺素警觉调制。
        输入: signal — 输入信号
              urgency — 紧急度 (0~1)
              stress — 压力水平 (0~1)
        返回: {'amplified_signal': 增益后信号, 'ne_level': NE水平,
               'alertness': 警觉度, 'gain': 增益倍数, 'phasic_burst': 爆发强度}
        """
        self._t += 1
        x = signal.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)

        # --- 自动检测紧急度 (信号方差/突变) ---
        # [P207] 修复：batch 输入时 urgency_detector 输出多个元素，需安全转标量
        _urg_out = self.urgency_detector(x).squeeze().detach()
        detected_urgency = float(_urg_out.mean().item()) if _urg_out.numel() > 1 else float(_urg_out.item())
        total_urgency = max(detected_urgency, urgency)

        # --- NE 释放 (phasic 爆发) ---
        us_input = torch.tensor([[total_urgency, stress]], dtype=torch.float32)
        _rel_out = self.ne_release_gate(us_input).squeeze().detach()
        release = float(_rel_out.mean().item()) if _rel_out.numel() > 1 else float(_rel_out.item())

        # phasic 爆发: 快速上升, 指数衰减
        self._phasic_burst = max(release, self._phasic_burst * 0.7)
        self.ne_level = 0.95 * self.ne_level + 0.05 * (
            self.ne_baseline + self._phasic_burst * 0.7
        )
        self.ne_level = float(np.clip(self.ne_level, 0.05, 1.0))

        # --- Yerkes-Dodson: 适度 NE → 最佳增益; 过高 → 增益反而下降 ---
        # 倒U型函数: gain = max_gain * 4*ne*(1-ne)
        yerkes_dodson = 4.0 * self.ne_level * (1.0 - self.ne_level)
        gain = 1.0 + (self.max_gain - 1.0) * yerkes_dodson

        # --- 信号增益调制 ---
        modulated = self.gain_modulator(x)
        amplified = x + (modulated - x) * (gain - 1.0) * 0.3  # 残差增益
        amplified = x * gain * 0.5 + amplified * 0.5

        # --- 警觉度 (0~1) ---
        alertness = float(yerkes_dodson)  # Yerkes-Dodson 曲线本身就是警觉度

        self.alertness_history.append(alertness)
        if len(self.alertness_history) > 50:
            self.alertness_history.pop(0)

        return {
            "amplified_signal": amplified,
            "ne_level": self.ne_level,
            "alertness": alertness,
            "gain": gain,
            "phasic_burst": self._phasic_burst,
            "detected_urgency": detected_urgency,
            "stress": stress,
        }

    def get_optimal_performance(self) -> float:
        """返回当前是否处于最佳表现区间 (Yerkes-Dodson)"""
        if not self.alertness_history:
            return 0.5
        recent = self.alertness_history[-10:]
        avg = sum(recent) / len(recent)
        # 0.7~0.95 是 Yerkes-Dodson 最佳区间
        if 0.7 <= avg <= 0.95:
            return 1.0
        elif 0.5 <= avg < 0.7:
            return 0.7
        else:
            return 0.3

    def train_sensory_step(self, sensory_tensor: torch.Tensor) -> Dict[str, Any]:
        x = sensory_tensor.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.size(-1) < self.signal_dim:
            x = F.pad(x, (0, self.signal_dim - x.size(-1)))
        x = x[:, :self.signal_dim]

        urgency = self.urgency_detector(x)
        modulated = self.gain_modulator(x)
        # 自监督: 检测到的紧急度应与信号方差相关
        target_urgency = x.std(dim=-1, keepdim=True).clamp(0, 1)
        loss = F.mse_loss(urgency, target_urgency.detach()) * 0.01
        loss += F.mse_loss(modulated, x.detach()) * 0.005  # 增益网络应接近恒等
        # [P207] 修复：移除自 backward，由训练引擎统一调度 backward
        return {
            'loss': loss,
            'recon_loss': float(loss.item()),
            'name': 'noradrenaline',
        }


# ===========================================================================
# 5. 枕叶视觉皮层 (OccipitalVisualCortex) — V1/V2/V4 层级特征提取
# ===========================================================================
class OccipitalVisualCortex(nn.Module):
    """
    枕叶视觉皮层: V1 → V2 → V4 的层级视觉处理通路。

    生物学依据:
      - V1 (初级视觉皮层): 感受野小, 检测边缘/方向 (Gabor 滤波器)
      - V2: 轮廓整合, 纹理边界, 简单形状
      - V4: 颜色/形状识别, 中等复杂度特征
      - What 通路: V1 → V2 → V4 → 颞叶 (物体识别)
      - Where 通路: V1 → V2 → MT → 顶叶 (空间定位)

    在本系统中的作用:
      - 模拟 V1/V2/V4 三级特征提取
      - 输出多尺度视觉特征供认知模块使用
      - 提供视觉注意力反馈

    >>> ovc = OccipitalVisualCortex(input_channels=3, feature_dim=64)
    >>> result = ovc(torch.randn(1, 3, 32, 32))
    """

    _tiandao_meta = {
        "name": "occipital_visual_cortex",
        "brain_region": "occipital",
        "brain_function": "枕叶皮层 — V1/V2/V4 层级视觉特征提取",
        "capabilities": ["edge_detection", "shape_recognition", "color_processing",
                         "hierarchical_features"],
        "call_site": "encode_pre",
        "call_method": "extract_features",
        "call_interval": 1,
        "priority": 15,
        "pyramid_direction": "up",
        "target_system": "vision_system",
    }

    def __init__(self, input_channels: int = 3, feature_dim: int = 64,
                 v1_channels: int = 16, v2_channels: int = 32,
                 v4_channels: int = 48):
        super().__init__()
        self.input_channels = input_channels
        self.feature_dim = feature_dim

        # --- V1: 边缘/方向检测 (模拟简单细胞 Gabor 滤波) ---
        self.v1 = nn.Sequential(
            nn.Conv2d(input_channels, v1_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(v1_channels),
            nn.ReLU(),
            nn.MaxPool2d(2),   # 降采样
        )

        # --- V2: 轮廓/纹理整合 ---
        self.v2 = nn.Sequential(
            nn.Conv2d(v1_channels, v2_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(v2_channels),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # --- V4: 颜色/形状识别 ---
        self.v4 = nn.Sequential(
            nn.Conv2d(v2_channels, v4_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(v4_channels),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),   # 全局池化
        )

        # --- 特征映射到统一维度 ---
        self.feature_proj = nn.Sequential(
            nn.Linear(v4_channels, feature_dim),
            nn.Tanh(),
        )

        # --- 方向选择性记录 (V1 简单细胞方向调谐) ---
        self.orientation_weights: List[float] = []
        self._t = 0

    def forward(self, visual_input: torch.Tensor) -> Dict[str, Any]:
        """
        枕叶皮层层级特征提取。
        输入: visual_input — 视觉输入 [B, C, H, W] 或 [C, H, W]
        返回: {'features': 统一特征向量, 'v1_features': V1输出,
               'v2_features': V2输出, 'v4_features': V4输出,
               'activation_strength': 激活强度}
        """
        self._t += 1
        x = visual_input.float()
        if x.dim() == 3:
            x = x.unsqueeze(0)

        # 确保通道数匹配
        if x.size(1) != self.input_channels:
            if x.size(1) > self.input_channels:
                x = x[:, :self.input_channels]
            else:
                x = F.pad(x, (0, 0, 0, 0, 0, self.input_channels - x.size(1)))

        # --- V1: 边缘检测 ---
        v1_out = self.v1(x)

        # --- V2: 轮廓整合 ---
        v2_out = self.v2(v1_out)

        # --- V4: 形状/颜色 ---
        v4_out = self.v4(v2_out)   # [B, v4_channels, 1, 1]
        v4_flat = v4_out.view(v4_out.size(0), -1)   # [B, v4_channels]

        # --- 统一特征投影 ---
        features = self.feature_proj(v4_flat)   # [B, feature_dim]

        # --- 激活强度 ---
        activation = float(torch.mean(torch.relu(features)).item())
        self.orientation_weights.append(activation)
        if len(self.orientation_weights) > 50:
            self.orientation_weights.pop(0)

        return {
            "features": features,
            "v1_features": v1_out,
            "v2_features": v2_out,
            "v4_features": v4_out,
            "v4_flat": v4_flat,
            "activation_strength": activation,
        }

    def get_visual_salience(self) -> float:
        """返回当前视觉显著性 (0~1)"""
        if not self.orientation_weights:
            return 0.5
        recent = self.orientation_weights[-10:]
        avg = sum(recent) / len(recent)
        return float(min(1.0, avg * 2.0))

    def train_sensory_step(self, sensory_tensor: torch.Tensor) -> Dict[str, float]:
        x = sensory_tensor.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)

        # 如果是 1D 信号, 重塑为 2D "图像"
        if x.dim() == 2:
            side = int(math.sqrt(x.size(-1)))
            if side * side <= x.size(-1):
                x_2d = x[:, :side * side].view(x.size(0), 1, side, side)
                if self.input_channels != 1:
                    x_2d = x_2d.repeat(1, self.input_channels, 1, 1)
            else:
                side = 4
                x_2d = x[:, :16].view(x.size(0), 1, side, side)
                x_2d = x_2d.repeat(1, self.input_channels, 1, 1)
        else:
            x_2d = x

        v1_out = self.v1(x_2d)
        v2_out = self.v2(v1_out)
        v4_out = self.v4(v2_out)
        v4_flat = v4_out.view(v4_out.size(0), -1)
        features = self.feature_proj(v4_flat)

        # 自监督: 特征应能重建输入的统计量
        target = x_2d.mean(dim=[2, 3])  # [B, C] 空间均值
        if features.size(-1) >= target.size(-1):
            pred = features[:, :target.size(-1)]
        else:
            pred = F.pad(features, (0, target.size(-1) - features.size(-1)))
        loss = F.mse_loss(pred, target.detach()) * 0.01
        # [P1052-批6] 移除自 backward（本文件最后一个独立 backward），返回保留计算图的
        # tensor loss，由统一训练引擎一次 backward；补齐 'loss' key 与其余四个系统一致。
        return {'loss': loss, 'recon_loss': float(loss.item()), 'name': 'occipital'}


# ===========================================================================
# 便捷函数: 创建完整的神经递质系统
# ===========================================================================
def create_neurotransmitter_systems(
    signal_dim: int = 32,
    emotion_dim: int = 8,
    visual_channels: int = 3,
) -> Dict[str, nn.Module]:
    """
    创建四大神经递质系统 + 枕叶视觉皮层。
    返回: {name: module} 的字典，方便注册到 _extension_modules。
    """
    return {
        "serotonin": SerotoninStabilizer(emotion_dim=emotion_dim),
        "glutamate": GlutamateExcitatoryNetwork(input_dim=signal_dim, hidden_dim=signal_dim * 2),
        "acetylcholine": AcetylcholineArousal(signal_dim=signal_dim),
        "noradrenaline": NoradrenalineAlertness(signal_dim=signal_dim),
        "occipital_cortex": OccipitalVisualCortex(
            input_channels=visual_channels, feature_dim=signal_dim
        ),
    }


def count_neurotransmitter_params(systems: Dict[str, nn.Module]) -> int:
    """统计神经递质系统的总参数量"""
    return sum(
        int(p.numel())
        for m in systems.values()
        for p in m.parameters()
        if p.requires_grad
    )
