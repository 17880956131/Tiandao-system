# -*- coding: utf-8 -*-
"""
具身认知编码器 — P168 代码长度治理提取

从 embodied_cognitive_engine.py 提取：
  VisualEncoder / AudioEncoder / MotionEncoder / DeviceStateEncoder /
  MultimodalFusion / ActionDecisionHead / STDPPlanner
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


# ═══════════════════════════════════════════════════════════════
# 模态编码器（复用P192/P193验证过的架构）
# ═══════════════════════════════════════════════════════════════
class VisualEncoder(nn.Module):
    """视觉编码器 — 复用P192的CNN架构（3层CNN+自适应池化+线性投影）"""

    def __init__(self, d_model: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.fc = nn.Linear(64 * 4 * 4, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, H, W) 或 (3, H, W)
        if x.dim() == 3:
            x = x.unsqueeze(0)
        x = self.conv(x).view(x.size(0), -1)
        return self.fc(x)


class AudioEncoder(nn.Module):
    """音频编码器 — 复用P193的1D CNN架构"""

    def __init__(self, d_model: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, 5, stride=4, padding=2), nn.ReLU(),
            nn.Conv1d(16, 32, 5, stride=4, padding=2), nn.ReLU(),
            nn.Conv1d(32, 64, 5, stride=4, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.fc = nn.Linear(64 * 8, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, L) 或 (L,)
        if x.dim() == 1:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.conv(x).view(x.size(0), -1)
        return self.fc(x)


class MotionEncoder(nn.Module):
    """运动编码器 — 处理IMU数据（加速度+陀螺仪+磁力计+姿态）"""

    def __init__(self, d_model: int = 256):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(12, 128), nn.ReLU(),
            nn.Linear(128, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 12) — 加速度3+陀螺仪3+磁力计3+姿态3
        return self.fc(x)


class DeviceStateEncoder(nn.Module):
    """设备状态编码器 — 处理DeviceState（电量/温度/负载/网络等）"""

    def __init__(self, d_model: int = 256):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(8, 64), nn.ReLU(),
            nn.Linear(64, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 8) — 电量/温度/CPU负载/内存/网络类型/屏幕亮度/音量/充电状态
        return self.fc(x)


# ═══════════════════════════════════════════════════════════════
# 多模态融合+决策网络
# ═══════════════════════════════════════════════════════════════
class MultimodalFusion(nn.Module):
    """多模态融合 — 将各模态编码投影到统一认知空间

    P195b修复（2026-09-07）：modal_weights此前只被计算返回，未参与fused计算，
    导致融合权重永远收不到梯度（固定0.25）。现在权重直接参与加权融合。
    """

    def __init__(self, d_model: int = 256, n_modalities: int = 4):
        super().__init__()
        self.modal_weights = nn.Parameter(torch.ones(n_modalities) / n_modalities)
        self.fusion_proj = nn.Sequential(
            nn.Linear(d_model * n_modalities, d_model * 2), nn.ReLU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.n_modalities = n_modalities

    def forward(self, modal_features: list) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            modal_features: list of (B, d_model) tensors，顺序：视觉/音频/运动/设备
        Returns:
            fused: (B, d_model) 融合特征
            weights: (n_modalities,) 模态权重（softmax后，可学习）
        """
        # 空列表检查：至少需要一个模态特征
        if not modal_features:
            raise ValueError(
                "MultimodalFusion.forward requires at least one modality feature")
        # 统一所有模态到第一个模态的设备（防止GPU/CPU混用导致cat失败）
        ref_device = modal_features[0].device
        modal_features = [f.to(ref_device) for f in modal_features]
        # 填充缺失模态（用零向量，在统一设备上创建）
        while len(modal_features) < self.n_modalities:
            modal_features.append(
                torch.zeros_like(modal_features[0], device=ref_device))
        # 权重参与计算：每个模态特征先乘权重再拼接（权重获得梯度）
        weights = F.softmax(self.modal_weights, dim=0)
        weighted_feats = [w * feat for w, feat in zip(weights, modal_features)]
        concat = torch.cat(weighted_feats, dim=-1)
        fused = self.fusion_proj(concat)
        return fused, weights


class ActionDecisionHead(nn.Module):
    """Action决策头 — 从融合特征映射到Action类型+参数"""

    # 可用Action类型（与MobileBodyAPI的ActionExecutor对应）
    ACTION_TYPES = [
        "vibrate",        # 震动反馈
        "play_sound",     # 播放声音（TTS）
        "open_app",       # 打开应用
        "tap",            # 点击屏幕
        "swipe",          # 滑动
        "input_text",     # 输入文本
        "press_key",      # 按键
        "none",           # 不行动（观察中）
    ]

    def __init__(self, d_model: int = 256):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.ReLU(),
            nn.Linear(d_model // 2, len(self.ACTION_TYPES)),
        )
        # Action参数回归（震动时长/文本内容长度等通用参数）
        self.param_regressor = nn.Sequential(
            nn.Linear(d_model, 64), nn.ReLU(),
            nn.Linear(64, 4),  # duration_ms / text_length / x / y
        )

    def forward(self, fused: torch.Tensor) -> Dict[str, Any]:
        logits = self.classifier(fused)
        probs = F.softmax(logits, dim=-1)
        action_idx = torch.argmax(probs, dim=-1).item()
        action_type = self.ACTION_TYPES[action_idx]
        confidence = probs[0, action_idx].item()
        params = self.param_regressor(fused)
        return {
            "action_type": action_type if confidence > 0.3 else "none",
            "confidence": confidence,
            "action_probs": {t: p for t, p in zip(self.ACTION_TYPES, probs[0].tolist())},
            "params": {
                "duration_ms": int(abs(params[0, 0].item()) * 500) + 50,
                "text_length": int(abs(params[0, 1].item()) * 50) + 1,
                "x": float(torch.sigmoid(params[0, 2]).item()),
                "y": float(torch.sigmoid(params[0, 3]).item()),
            },
        }


# ═══════════════════════════════════════════════════════════════
# STDP规划器（任务3：融合特征闭环利用）
# ═══════════════════════════════════════════════════════════════
class STDPPlanner:
    """轻量STDP规划器（numpy，在线Hebbian学习）

    输入融合特征（d_model维）→ 动作偏好分数（n_actions维）。
    机制（从零实现，无第三方权重）：
      - Winner-Take-All：选出top-k活跃输入维度（特征竞争）
      - Hebbian更新：活跃输入×被选动作 的连接增强，非活跃衰减
      - 在线学习：每次决策后更新，持续适应感知统计

    与神经网络决策融合（0.7*NN + 0.3*STDP），形成"神经+STDP"双通道闭环。
    """

    def __init__(self, d_model: int = 256, n_actions: int = 11,
                 lr: float = 0.01, k: int = 8, fatigue: float = 0.004):
        import numpy as np
        self.d_model = d_model
        self.n_actions = n_actions
        self.lr = lr
        self.k = k  # WTA top-k
        self.fatigue = fatigue  # 习惯疲劳率（每次learn被选动作列衰减比例）
        # 连接矩阵：输入维度 × 动作，随机初始化（从零开始）
        rng = np.random.default_rng(0)
        self.W = rng.normal(0, 0.1, (d_model, n_actions)).astype(np.float32)
        # 归一化列，避免初始偏差
        norms = np.linalg.norm(self.W, axis=0, keepdims=True) + 1e-8
        self.W = self.W / norms
        self.learn_count = 0

    def plan(self, fused: np.ndarray) -> np.ndarray:
        """融合特征 → 动作偏好分数"""
        v = fused.flatten().astype(np.float32)
        if v.size != self.d_model:
            if v.size < self.d_model:
                v = np.pad(v, (0, self.d_model - v.size))
            else:
                v = v[:self.d_model]
        scores = self.W.T @ v  # (n_actions,)
        return scores

    def learn(self, fused: np.ndarray, action_idx: int, reward: float = 1.0):
        """在线三因子Hebbian（P195i）：前突触 × 后突触 × 奖励调制

        奖励>0 → 增强选中连接（Hebbian）
        奖励<0 → 抑制选中连接（anti-Hebbian，学到"这个模式不该做这个动作"）
        奖励=0 → 中性（仅疲劳衰减）

        含两种生物机制：
          - 习惯疲劳（fatigue）：被选动作列轻微衰减，
            反复选择同一动作→竞争力下降→促使适应新模式
          - 奖励打破自举锁定：无奖励时learn目标=plan的argmax（自举，
            必然锁定初始偏好）；有奖励时learn目标携带"什么模式→什么动作"
            的语义信息，可分化不同模式的动作偏好
        """
        v = fused.flatten().astype(np.float32)
        if v.size != self.d_model:
            if v.size < self.d_model:
                v = np.pad(v, (0, self.d_model - v.size))
            else:
                v = v[:self.d_model]
        # WTA：top-k活跃输入
        winners = np.argsort(-np.abs(v))[:self.k]
        if reward > 0:
            # 正奖励：增强 winner→action 连接
            self.W[winners, action_idx] += self.lr * reward * v[winners]
        elif reward < 0:
            # 负奖励：抑制 winner→action 连接（anti-Hebbian）
            self.W[winners, action_idx] -= self.lr * abs(reward) * v[winners]
        # 习惯疲劳：被选动作列轻微衰减（0.4%），防止单一动作永久锁定
        self.W[:, action_idx] *= (1.0 - self.fatigue)
        # 全局归一化（保持尺度稳定）
        col_norm = np.linalg.norm(self.W[:, action_idx]) + 1e-8
        self.W[:, action_idx] = self.W[:, action_idx] / col_norm
        self.learn_count += 1

    def state_dict(self) -> dict:
        import numpy as np
        return {"W": self.W.copy(), "learn_count": self.learn_count}

    def load_state_dict(self, sd: dict):
        import numpy as np
        self.W = np.array(sd["W"], dtype=np.float32)
        self.learn_count = sd.get("learn_count", 0)

