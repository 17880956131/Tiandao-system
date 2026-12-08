# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
brain_core.py
=======================================
人脑"皮层下环路 (Subcortical Loop)" 的五个核心脑区模块，
填补之前系统只有"新皮层 + 工作记忆"而缺少"深层脑区"的结构性缺陷：

  1. Thalamus         (丘脑)           — 感觉门控 + 中继站，唤醒态调节
  2. BasalGanglia     (基底神经节)     — 动作/概念选择，Go/No-Go 竞争抑制
  3. HippocampusConsolidator (海马体)  — 情景→语义的记忆巩固与离线回放
  4. DopamineReward   (多巴胺奖励系统) — TD 误差 + 奖励预测 + 可塑性调制
  5. Cerebellum       (小脑)           — 前向预测模型 + 时序协调 + 误差修正

信号流:
    输入 → 丘脑(门控) → 皮层 + 基底节(选择) ← 小脑(预测)
                    ↑                    ↑
                    └── 多巴胺(RPE) ───────┘
                                    ↓
                              海马体(巩固)
"""

from __future__ import annotations
from common.L4_1_models.neural.thalamus_trainable_mixin import ThalamusTrainableMixin
from common.L4_1_models.neural.hippocampus_consolidator_trainable_mixin import HippocampusConsolidatorTrainableMixin
from common.L4_1_models.neural.dopamine_reward_trainable_mixin import DopamineRewardTrainableMixin
from common.L4_1_models.neural.cerebellum_predictor_trainable_mixin import CerebellumPredictorTrainableMixin
from common.L4_1_models.neural.basal_ganglia_trainable_mixin import BasalGangliaTrainableMixin
from common.L4_1_models.neural.basal_ganglia_neuro_modulator_patch import (
    extend_basal_ganglia_with_neuro_modulator,
    get_neuro_modulation_stats,
)
from common.L4_1_models.neural.thalamus_neuro_modulator_patch import (
    extend_thalamus_with_neuro_modulator,
    get_thalamus_neuro_modulation_stats,
)

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
_logger = logging.getLogger(__name__)


# ===========================================================================
# 1. 丘脑 (Thalamus) — 感觉门控 & 中继站
# ===========================================================================
class Thalamus(ThalamusTrainableMixin, nn.Module):
    """
    丘脑: 所有上行感觉信号的"总闸门"。

    生物学依据:
      - 丘脑是除嗅觉外所有感觉输入进入新皮层的唯一中转站
      - 丘脑网状核 (TRN) 对输入做"门控"——清醒态全开，睡眠态只放关键信号
      - 蓝斑核的去甲肾上腺素调制丘脑门控阈值

    在本系统中的作用:
      - 把 text / vision / cognitive 三路输入做"归一化 + 门控加权"
      - 门控强度由 arousal (唤醒度) + novelty (新颖度) 共同决定
      - 输出"丘脑中继向量"直接注入 Hilbert 空间

    >>> th = Thalamus(input_dim=64)
    >>> out = th(torch.randn(1, 64), arousal=0.7, novelty=0.3)
    >>> out.shape
    torch.Size([1, 64])
    """

    _tiandao_meta = {
        "name": "thalamus",
        "brain_region": "thalamus",
        "brain_function": "丘脑 — 感觉门控与唤醒",
        "capabilities": ["sensory_gating", "arousal_control"],
        "call_site": "encode_pre",
        "call_method": "relay",
        "call_interval": 1,
        "priority": 20,
        "pyramid_direction": "down",
        "target_system": "sensory_system",
    }

    def __init__(self, input_dim: int = 64, num_modalities: int = 3):
        super().__init__()
        self.input_dim = input_dim
        self.num_modalities = num_modalities

        # --- 门控网络 (模拟丘脑网状核 TRN) ---
        self.gate_mlp = nn.Sequential(
            nn.Linear(2, 32),     # arousal + novelty
            nn.Tanh(),
            nn.Linear(32, num_modalities),
            nn.Sigmoid(),
        )

        # --- 中继投影 (模拟丘脑-皮层投射) ---
        self.relay = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.LayerNorm(input_dim),
            nn.Tanh(),
        )

        # --- 记录状态 ---
        self.arousal_history: List[float] = []
        self._t = 0

        # [P254] 训练组件初始化（中继重构投影）
        self._init_thalamus_trainable()

        # [P570] 神经调制接入（注意门控 relay[0]）
        # enabled=false 时零回归（补丁内部检查配置）
        extend_thalamus_with_neuro_modulator(self)

    # ------------------------------------------------------------------
    def forward(
        self,
        text_features: torch.Tensor,
        vision_features: Optional[torch.Tensor] = None,
        cognitive_features: Optional[torch.Tensor] = None,
        arousal: float = 0.5,
        novelty: float = 0.2,
    ) -> Dict[str, Any]:
        """
        丘脑门控前向传播。
        返回: {'relay': 中继向量, 'gates': 各路门控权重, 'arousal': 当前唤醒度}
        """
        self._t += 1
        arousal = float(arousal)
        novelty = float(novelty)
        self.arousal_history.append(arousal)

        # --- 计算各模态的门控权重 ---
        # [P207] 修复：内部新建的 tensor 必须使用模型参数所在设备，
        # 否则当模型在 xpu/gpu 时会报 "Expected all tensors to be on the same device"
        try:
            _param_device = next(self.parameters()).device
        except (StopIteration, AttributeError, RuntimeError) as e:
            _logger.warning("forward 执行失败: %s", e)
            _param_device = torch.device("cpu")
        gate_signal = torch.tensor(
            [[arousal, novelty]], dtype=torch.float32, device=_param_device,
        )
        gates = self.gate_mlp(gate_signal)  # [1, num_modalities]

        # --- 收集各模态特征 ---
        modalities = [text_features]
        if vision_features is not None:
            modalities.append(vision_features)
        if cognitive_features is not None:
            modalities.append(cognitive_features)

        # --- 对齐维度 ---
        aligned = []
        for i, feat in enumerate(modalities):
            if feat is None:
                continue
            feat = feat.float()
            # 对齐到 input_dim
            if feat.shape[-1] != self.input_dim:
                # 简单平均/复制到目标维度
                if feat.shape[-1] > self.input_dim:
                    feat = feat[..., : self.input_dim]
                else:
                    pad = torch.zeros(
                        *feat.shape[:-1], self.input_dim - feat.shape[-1]
                    )
                    feat = torch.cat([feat, pad], dim=-1)
            aligned.append(feat * gates[0, min(i, self.num_modalities - 1)])

        # --- 融合 + 中继 ---
        fused = torch.stack(aligned, dim=0).sum(dim=0)
        relay = self.relay(fused)

        gate_values = gates[0].detach().cpu().numpy().tolist()

        return {
            "relay": relay,
            "gates": gate_values,
            "arousal": arousal,
            "novelty": novelty,
        }

    # ------------------------------------------------------------------
    def get_gate_profile(self) -> Dict[str, float]:
        """返回当前门控画像 (用于诊断和概念注入)"""
        if not self.arousal_history:
            return {"arousal": 0.5, "gate_openness": 0.5}
        recent = self.arousal_history[-10:]
        mean_a = sum(recent) / len(recent)
        return {
            "arousal": float(mean_a),
            "gate_openness": float(0.3 + 0.7 * mean_a),
        }

    # ------------------------------------------------------------------
    # 标准训练接口
    # ------------------------------------------------------------------
    # [P1043 批次八] 标准 ``train_step(batch, global_step) -> TrainStepResult``
    # 由 ThalamusTrainableMixin 提供；本类不再保留旧式双签名 train_step 覆写。
    # 旧感官孤岛步 ``train_sensory_step`` 保留为 kill-switch 回退路径
    # （现场 Adam 拆除归 B2，待 4 组件全部入组对账后另批）。

    def train_sensory_step(self, sensory_tensor: torch.Tensor,
                            optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        x = sensory_tensor.float()
        # 构造多模态输入: text(当前输入) + vision(零向量) + cognitive(延迟副本)
        text_feat = x[:, :self.input_dim] if x.size(-1) >= self.input_dim else \
            nn.functional.pad(x, (0, self.input_dim - x.size(-1)))
        vision_feat = torch.zeros_like(text_feat)
        cog_feat = text_feat * 0.5
        arousal = float(torch.sigmoid(x.mean()))
        result = self.forward(text_feat, vision_feat, cog_feat, arousal=arousal)
        relay = result["relay"]
        loss = nn.functional.mse_loss(relay, text_feat)
        # [P306] 移除单独backward/step，改为返回loss由统一训练引擎处理
        # 原代码：if optimizer is not None: optimizer.zero_grad(); loss.backward(); optimizer.step()
        return loss, {'recon_loss': float(loss.item()), 'name': 'thalamus'}


    # P179 标准TrainableComponent接口适配
    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]
    def get_component_name(self):
        return "thalamus"
    def is_trainable(self):
        return True
# ===========================================================================
# 2. 基底神经节 (Basal Ganglia) — 策略评估 + 动作选择
# ===========================================================================
class BasalGanglia(BasalGangliaTrainableMixin, nn.Module):
    """
    基底神经节 v2: 策略评估 + 动作选择双通路。

    升级自 v1 (只做竞争 WTA):
      - 新增 PolicyNetwork: 输入状态, 输出各动作的 logit (策略 π(a|s))
      - 新增 ValueNetwork:  输入状态, 估计 V(s) (价值函数)
      - 新增 RPE Critic:   计算 TD 误差, 指导策略更新
      - 多巴胺信号同时调制策略网络和价值网络

    生物学依据:
      - D1 受体 → 直接通路 (Go): 增加动作激活概率
      - D2 受体 → 间接通路 (No-Go): 抑制竞争动作
      - VTA 多巴胺同时调制 Striatum (策略) 和 SNc → 运动输出
    """

    _tiandao_meta = {
        "name": "basal_ganglia",
        "brain_region": "basal_ganglia",
        "brain_function": "基底神经节 — 动作选择与策略学习",
        "capabilities": ["action_selection", "policy_learning", "reinforcement"],
        "call_site": "cognitive_post",
        "call_method": "select_action",
        "call_interval": 2,
        "priority": 60,
        "pyramid_direction": "up",
        "target_system": "motor_system",
    }

    def __init__(self, state_dim: int = 64, num_actions: int = 8,
                 max_candidates: int = 20, num_selected: int = 3):
        super().__init__()
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.max_candidates = max_candidates
        self.num_selected = num_selected

        # --- 状态编码器 (把概念权重向量 → 状态特征) ---
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
        )

        # --- 策略网络 π(a|s): 状态 → 各动作的 logit ---
        self.policy_net = nn.Sequential(
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, num_actions),
        )

        # --- 价值网络 V(s): 状态 → 预期累积奖励 ---
        self.value_net = nn.Sequential(
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

        # --- 动作候选空间: 8 个内置动作 (对应 8 种行为类型) ---
        self.action_names = [
            "explore",      # 探索新概念
            "exploit",      # 利用已知知识
            "reflect",      # 反思/元认知
            "query",        # 主动提问
            "associate",    # 联想/类比
            "consolidate",  # 巩固记忆
            "abstract",     # 抽象化
            "rest",         # 休息/整合
        ]

        # [P254] 训练组件初始化（策略价值自举投影）
        self._init_basal_ganglia_trainable()
        assert len(self.action_names) == num_actions, "num_actions must match action_names"

        # --- Hebbian 习惯强度 (已被选择过的动作得到习惯性加权) ---
        self.habit_strength: Dict[str, float] = {}
        for name in self.action_names:
            self.habit_strength[name] = 0.0

        # --- 经验回放缓冲区 (存储过去的状态-动作-奖励序列) ---
        self.replay_buffer: List[Dict] = []
        self.buffer_max = 50

        self._t = 0
        self._last_value = 0.0

        # [P568] 神经调制接入（多巴胺门控 state_encoder[0]）
        # enabled=false 时零回归（补丁内部检查配置）
        extend_basal_ganglia_with_neuro_modulator(self)

    # ------------------------------------------------------------------
    def encode_state(self, concept_weights: Dict[str, float]) -> torch.Tensor:
        """把概念权重字典编码成 state_dim 维状态向量"""
        # 取 top-N 概念的权重作为特征
        top = sorted(concept_weights.items(), key=lambda x: -x[1])[:self.state_dim]
        feat = np.zeros(self.state_dim, dtype=np.float32)
        for idx, (_, w) in enumerate(top):
            feat[idx] = float(w)
        return torch.from_numpy(feat).unsqueeze(0)

    # ------------------------------------------------------------------
    def forward_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """标准训练接口: 接受 Tensor 输入, 经过价值网络返回可微标量"""
        x = x.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        # 维度适配到 state_dim
        if x.size(-1) < self.state_dim:
            x = torch.nn.functional.pad(x, (0, self.state_dim - x.size(-1)))
        elif x.size(-1) > self.state_dim:
            x = x[:, :self.state_dim]
        # 使用 state_encoder 和 value_net (可训练层)
        feat = self.state_encoder(x)
        value = self.value_net(feat)
        return value.mean()

    def forward(
        self,
        candidate_weights: Dict[str, float],
        dopamine_level: float = 0.3,
        reward: Optional[float] = None,
        done: bool = False,
    ) -> Dict[str, Any]:
        """
        完整的 BG 前向: 策略评估 + 动作选择。

        参数:
          candidate_weights: 当前候选概念及其权重 (状态描述)
          dopamine_level:    多巴胺水平 (0~1), 调制策略的探索性
          reward:            外部奖励 (可选), 用于 RPE 计算
          done:              是否为 episode 结束

        返回:
          {'selected_actions': [动作名], 'action_probs': [概率],
           'value': V(s), 'rpe': TD误差, 'policy_entropy': 策略熵,
           'value_loss': 价值网络损失, 'policy_loss': 策略损失}
        """
        self._t += 1

        # --- 1) 状态编码 ---
        if isinstance(candidate_weights, torch.Tensor):
            return self.forward_tensor(candidate_weights)
        state_tensor = self.encode_state(candidate_weights)
        state_feat = self.state_encoder(state_tensor)          # [1, 64]
        v_s = float(self.value_net(state_feat).detach().squeeze())      # V(s)

        # --- 2) 策略 π(a|s) ---
        logits = self.policy_net(state_feat).squeeze()         # [num_actions]
        # 多巴胺调制探索率: 高 DA → 低温度(更确定); 低 DA → 高温度(更探索)
        temperature = max(0.3, 2.0 - dopamine_level * 1.7)
        probs = F.softmax(logits / temperature, dim=-1)        # [num_actions]

        # --- 3) RPE (TD 误差) 计算 ---
        prev_value = self._last_value
        rpe = 0.0
        if reward is not None:
            gamma = 0.95
            rpe = float(reward) + (0.0 if done else gamma * v_s) - prev_value
            rpe = float(np.clip(rpe, -1.0, 1.0))
        self._last_value = v_s

        # --- 4) 动作选择 (Top-K + 随机扰动) ---
        # 以概率采样 num_selected 个动作
        selected_indices = torch.argsort(probs, descending=True)[:self.num_selected]
        probs_detached = probs.detach()
        selected = [(self.action_names[idx], float(probs_detached[idx])) for idx in selected_indices]

        # --- 5) 更新习惯强度 (被选中的动作加强) ---
        for name, prob in selected:
            if name in self.habit_strength:
                self.habit_strength[name] = min(
                    1.0, self.habit_strength[name] * 0.95 + 0.05 * prob
                )

        # --- 6) 经验回放 ---
        self.replay_buffer.append({
            "state": state_tensor.detach().cpu().numpy().copy(),
            "probs": probs.detach().cpu().numpy().copy(),
            "v_s": v_s,
            "rpe": rpe,
            "selected": [n for n, _ in selected],
        })
        if len(self.replay_buffer) > self.buffer_max:
            self.replay_buffer.pop(0)

        # --- 7) 策略熵 (衡量策略的随机性/探索程度) ---
        probs_for_entropy = probs.detach()
        entropy = float(-torch.sum(probs_for_entropy * torch.log(probs_for_entropy + 1e-8)))

        return {
            "selected_actions": [n for n, _ in selected],
            "action_probs": [float(p) for p in probs_detached],
            "action_names": self.action_names,
            "value": v_s,
            "rpe": rpe,
            "policy_entropy": entropy,
            "habit_strength": dict(self.habit_strength),
            "dopamine_level": dopamine_level,
        }

    # ------------------------------------------------------------------
    def update_from_replay(self, lr: float = 0.001) -> Dict[str, float]:
        """
        从经验回放中更新策略网络和价值网络 (简化的 Actor-Critic)。
        返回: {'policy_loss': float, 'value_loss': float}
        """
        if len(self.replay_buffer) < 5:
            return {"policy_loss": 0.0, "value_loss": 0.0}

        # 用最新几个样本
        batch = self.replay_buffer[-min(8, len(self.replay_buffer)):]

        # 价值损失: MSE(V(s), r + γV(s'))
        value_losses = []
        policy_losses = []
        gamma = 0.95

        for i, sample in enumerate(batch):
            state = torch.from_numpy(sample["state"])
            probs = torch.from_numpy(sample["probs"])
            rpe = sample["rpe"]

            # 价值损失: MSE(rpe)
            v_pred = self.value_net(state).squeeze()
            v_target = torch.tensor(rpe + v_pred.item(), dtype=torch.float32)
            value_losses.append(F.mse_loss(v_pred, v_target))

            # 策略损失: -E[log π(a|s) * RPE]  (策略梯度)
            # 只用最新样本的 RPE 近似回报
            if i == len(batch) - 1:
                policy_loss = -torch.sum(probs * torch.log(probs + 1e-8)) * abs(rpe)
                policy_losses.append(policy_loss)

        total_v_loss = sum(value_losses) / max(1, len(value_losses))
        total_p_loss = sum(policy_losses) / max(1, len(policy_losses))

        # 梯度清零，累积更新
        self.zero_grad()
        (total_v_loss + total_p_loss * 0.1).backward()
        # 简单裁剪
        for p in self.parameters():
            if p.grad is not None:
                p.grad.data.clamp_(-0.5, 0.5)

        with torch.no_grad():
            for p in self.parameters():
                if p.grad is not None:
                    p -= lr * p.grad

        return {
            "policy_loss": float(total_p_loss),
            "value_loss": float(total_v_loss),
        }

    # ------------------------------------------------------------------
    def get_action_signature(self) -> Dict[str, float]:
        """返回当前策略的动作签名 (用于诊断和概念注入)"""
        sig = {}
        for name, habit in self.habit_strength.items():
            if habit > 0.01:
                sig[name] = habit
        return sig

    # ------------------------------------------------------------------
    # 标准训练接口
    # ------------------------------------------------------------------
    def train_step(self, x, target=None, optimizer=None):
        """[P254] 兼容双签名：dict(batch, global_step) 走统一图契约；
        tensor 走旧感官接口（train_sensory_step）"""
        if isinstance(x, dict):
            return self.train_step_unified(x, target if target is not None else 0)
        return self.train_sensory_step(x)

    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())


    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None,
                           optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
        """[P360] 注意：这是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口"""
        import warnings as _w
        _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        x = sensory.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        B = x.shape[0]

        state_feat = self.state_encoder(x[:, :self.state_dim])
        v_s = self.value_net(state_feat).squeeze(-1)
        logits = self.policy_net(state_feat)
        probs = nn.functional.softmax(logits, dim=-1)

        pi_loss = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1).mean()
        v_target = torch.randn(B, device=v_s.device) * 0.1
        v_loss = nn.functional.mse_loss(v_s, v_target) * 0.1
        loss = v_loss + pi_loss * 0.05
        # [P306] 移除单独backward/step，改为返回loss由统一训练引擎处理
        # 原代码：if optimizer is not None: optimizer.zero_grad(); loss.backward(); optimizer.step()
        return {'recon_loss': loss, 'pipeline': 'basal_ganglia'}  # P204: 返回 tensor

    # P179 标准TrainableComponent接口
    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]
    def get_component_name(self):
        return "basal_ganglia"
    def get_train_config(self):
        """[P368] TrainableComponent 接口：返回当前训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        if not hasattr(self, '_train_config') or self._train_config is None:
            try:
                self._train_config = self.get_default_train_config()
            except Exception as e:
                _logger.warning("get_train_config 执行失败: %s", e)
                self._train_config = ComponentTrainConfig(name=getattr(self, 'get_component_name', lambda: 'unknown')())
        return self._train_config


    def is_trainable(self):
        return True
    def train_step(self, batch, global_step):
        """[P254] 统一图契约训练步（转发 Mixin train_step_unified；
        旧实现/键不匹配被 L8 跳过，已对齐为 TrainStepResult）"""
        return self.train_step_unified(batch, global_step)
# ===========================================================================
# 3. 海马体巩固器 (HippocampusConsolidator) — 记忆整合
# ===========================================================================
class HippocampusConsolidator(HippocampusConsolidatorTrainableMixin, nn.Module):
    """
    海马体 (Hippocampus + Entorhinal Cortex):
      - 快速编码: 情景记忆一次性写入
      - 慢速巩固: 在"离线"期回放，把情景记忆转成语义知识

    生物学依据:
      - CA1/CA3 形成递归网络做"模式补全"
      - 内嗅皮层的 grid cells 提供认知地图
      - 清醒期 → 海马体快速编码
      - 睡眠/静息期 → 海马体→新皮层回放 (consolidation)

    在本系统中的作用:
      - 输入: 当前训练的情景 (combined_concepts 的快照)
      - 存储: episodic_buffer (最近 N 个情景)
      - 输出: consolidation 后的语义知识 (直接注入 semantic_space)
    """

    _tiandao_meta = {
        "name": "hippocampus",
        "brain_region": "hippocampus",
        "brain_function": "海马体 — 情节记忆与记忆巩固",
        "capabilities": ["episodic_memory", "consolidation", "replay"],
        "call_site": "aux_post",
        "call_method": "store_episode",
        "call_interval": 3,
        "priority": 70,
        "pyramid_direction": "up",
        "target_system": "memory_system",
    }

    def __init__(self, episodic_buffer_size: int = 20, consolidate_every: int = 5):
        super().__init__()
        self.episodic_buffer_size = episodic_buffer_size
        self.consolidate_every = consolidate_every

        # 情景记忆 buffer — 保存概念权重快照
        self.episodic_buffer: List[Dict[str, float]] = []

        # 巩固后的语义权重 — 代表"学到的稳定知识"
        self.consolidated: Dict[str, float] = {}

        # CA3 递归网络 (简单线性循环, 模拟模式补全)
        self.ca3_recurrent = nn.Linear(16, 16, bias=False)
        nn.init.eye_(self.ca3_recurrent.weight)  # 初始恒等，便于模式补全

        self._t = 0
        self._last_consolidation = -1
        self._init_hippocampus_consolidator_trainable(proj_dim=64)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """标准训练接口: 接收 Tensor, 执行情景存储+巩固, 返回可微 loss"""
        x = x.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        # 把 tensor 转为 concepts dict
        concepts = {}
        for i in range(min(x.size(-1), 32)):
            concepts[f"concept_{i}"] = float(x[0, i].detach())
        self.store_episode(concepts)
        result = self.consolidate(force=True)
        # 返回 novel_patterns 作为可训练信号 (鼓励发现新模式)
        loss_val = float(result.get("novel_patterns", 0)) * 0.1 + 0.01
        return torch.tensor(loss_val, dtype=torch.float32, device=x.device, requires_grad=True)

    # ------------------------------------------------------------------
    def store_episode(self, concepts: Dict[str, float]) -> None:
        """把当前概念快照写入快速情景记忆"""
        snapshot = dict(concepts)
        self.episodic_buffer.append(snapshot)
        if len(self.episodic_buffer) > self.episodic_buffer_size:
            self.episodic_buffer.pop(0)

    # ------------------------------------------------------------------
    def consolidate(self, force: bool = False) -> Dict[str, Any]:
        """
        把情景记忆"回放"成语义知识。
        返回: {'new_semantic': {概念: 稳定权重}, 'n_episodes': 回放数量,
               'novel_patterns': 新发现模式数}
        """
        self._t += 1
        if not force and (self._t - self._last_consolidation) < self.consolidate_every:
            return {"new_semantic": {}, "n_episodes": 0, "novel_patterns": 0}

        if len(self.episodic_buffer) < 2:
            return {"new_semantic": {}, "n_episodes": 0, "novel_patterns": 0}

        # --- 简单的跨情景整合: 统计所有情景中共同出现且权重 > 阈值的概念 ---
        cooccurrence: Dict[str, float] = {}
        n_episodes = len(self.episodic_buffer)

        for epi in self.episodic_buffer:
            for concept, w in epi.items():
                if w < 0.05:
                    continue
                cooccurrence[concept] = cooccurrence.get(concept, 0.0) + w

        # --- 归一化 (除以 episode 数) ---
        for k in cooccurrence:
            cooccurrence[k] /= max(1.0, float(n_episodes))

        # --- 把稳定出现 (在多 episodes 中) 的概念加入 consolidated ---
        new_semantic: Dict[str, float] = {}
        novel_patterns = 0
        for concept, avg_w in cooccurrence.items():
            if avg_w >= 0.1:  # 稳定出现阈值
                prev = self.consolidated.get(concept, 0.0)
                new_val = prev * 0.9 + avg_w * 0.1
                self.consolidated[concept] = new_val
                if prev < 0.05:
                    novel_patterns += 1
                new_semantic[concept] = new_val

        # --- CA3 模式补全: 如果某个已巩固概念被激活，激活其关联概念 ---
        # 简化实现: 不做真实的模式补全，仅在输出中表明 consolidated 的规模
        self._last_consolidation = self._t

        return {
            "new_semantic": new_semantic,
            "n_episodes": n_episodes,
            "novel_patterns": novel_patterns,
            "total_consolidated": len(self.consolidated),
        }

    # ------------------------------------------------------------------
    def get_consolidated_top(self, k: int = 5) -> List[Tuple[str, float]]:
        items = sorted(self.consolidated.items(), key=lambda x: -x[1])
        return items[:k]

    # ------------------------------------------------------------------
    # 标准训练接口
    # ------------------------------------------------------------------
    def train_step(self, x, target=None, optimizer=None):
        """[P255] 兼容双签名：dict(batch, global_step) 走统一图契约（train_step_unified）；
        tensor 走旧感官接口（train_sensory_step）"""
        if isinstance(x, dict):
            return self.train_step_unified(x, target if target is not None else 0)
        if optimizer is not None:
            optimizer.zero_grad()
        result = self.train_sensory_step(x)
        if optimizer is not None:
            optimizer.step()
        return result
    def train_sensory_step(self, sensory_tensor: torch.Tensor) -> Dict[str, float]:
        x = sensory_tensor.float()
        if x.size(-1) != 16:
            if not hasattr(self, '_hp_proj'):
                self._hp_proj = nn.Linear(x.size(-1), 16, device=x.device)
            x = self._hp_proj(x)
        x_noisy = x + torch.randn_like(x) * 0.1
        recon = self.ca3_recurrent(x_noisy)
        recon_2 = self.ca3_recurrent(recon)
        loss = nn.functional.mse_loss(recon, x) + 0.1 * nn.functional.mse_loss(recon_2, x)
        loss.backward()
        return {'recon_loss': float(loss.item()), 'name': 'hippocampus'}


# ===========================================================================
# 4. 多巴胺奖励系统 (DopamineRewardSystem)
# ===========================================================================
class DopamineRewardSystem(DopamineRewardTrainableMixin, nn.Module):
    """
    腹侧被盖区 (VTA) + 多巴胺通路: 奖励预测误差驱动学习。

    生物学依据:
      - Schultz 等人: "多巴胺神经元在奖励出现时发放增加，
        在预期奖励没有出现时发放减少"
      - TD(0) 误差: δ = r + γ V(s') - V(s)
      - 多巴胺信号调制皮层可塑性 (LTP/LTD)

    在本系统中的作用:
      - 追踪预期 value 和实际 reward
      - 计算 RPE (Reward Prediction Error)
      - 输出 dopamine_level，调节丘脑门控 + 基底节选择
    """

    _tiandao_meta = {
        "name": "dopamine",
        "brain_region": "ventral_tegmentum",
        "brain_function": "腹侧被盖区 — 多巴胺奖励预测误差",
        "capabilities": ["reward_prediction", "rpe_computation"],
        "call_site": "loss_compute",
        "call_method": "compute_rpe",
        "call_interval": 1,
        "priority": 80,
        "pyramid_direction": "up",
        "target_system": "reward_system",
    }

    def __init__(self, gamma: float = 0.9, alpha: float = 0.1,
                 baseline_reward: float = 0.1,
                 input_dim: int = 128, hidden_dim: int = 32, output_dim: int = 1):
        super().__init__()
        self.gamma = gamma              # 折扣因子
        self.alpha = alpha              # TD 学习率
        self.baseline_reward = baseline_reward  # 基础"存在奖励"
        # [P373] 维度从参数读（由维度注册中心注入）
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # --- 价值函数 V(s): 用 MLP 近似 ---
        # [P374] 全部用 hidden_dim 参数
        self.value_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, output_dim),
        )

        self.value_history: List[float] = []
        self.rpe_history: List[float] = []
        self.expected_value = 0.0
        self._t = 0
        self._init_dopamine_reward_trainable(proj_dim=self.input_dim, out_dim=self.hidden_dim)  # [P374]

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """标准训练接口: 接受 Tensor 输入, 通过 value_net 计算价值"""
        x = x.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        feat = x[:, :self.hidden_dim] if x.size(-1) >= self.hidden_dim else torch.nn.functional.pad(x, (0, self.hidden_dim - x.size(-1)))
        value = self.value_net(feat)
        return value.squeeze(-1) if value.dim() > 1 else value

    # ------------------------------------------------------------------
    def get_train_config(self):
        """[P427 2026-09-30] TrainableComponent 协议：训练配置（默认值对齐 brain_regions/reward.yaml training）"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(),
            enabled=True,
            learning_rate=1e-4,
            weight_decay=1e-5,
            freeze=False,
            grad_clip=1.0,
            loss_weight=1.0,
        )

    # ------------------------------------------------------------------
    def compute_rpe(
        self,
        current_state_features: np.ndarray,
        actual_reward: Optional[float] = None,
        loss_improvement: float = 0.0,
        novelty: float = 0.0,
    ) -> Dict[str, Any]:
        """
        计算奖励预测误差 (RPE)。

        输入:
          current_state_features: 当前状态特征 (任意长度，会被投影)
          actual_reward: 可选外部奖励
          loss_improvement: loss 下降量 (作为"内部奖励")
          novelty: 新颖度信号 (作为"探索奖励")

        返回:
          {'rpe': 误差值, 'dopamine': 多巴胺发放水平,
           'expected_value': 当前预期价值, 'actual_reward': 实际奖励}
        """
        self._t += 1

        # --- 构造状态表示 (固定 32 维) ---
        feat = np.asarray(current_state_features, dtype=np.float32).flatten()
        if len(feat) < 32:
            feat = np.pad(feat, (0, 32 - len(feat)))
        feat = feat[:32]
        state = torch.tensor(feat, dtype=torch.float32).unsqueeze(0)

        # --- V(s): 预期价值 ---
        with torch.no_grad():
            v_s = float(self.value_net(state).squeeze())

        # --- 实际奖励 = 显式奖励 + loss 改善 + 新颖度 + 基础奖励 ---
        r = (
            float(actual_reward if actual_reward is not None else 0.0)
            + float(loss_improvement) * 2.0   # loss 下降是强内部奖励
            + float(novelty) * 0.5
            + self.baseline_reward
        )

        # --- TD(0) 误差: δ = r + γ V(s') - V(s) ---
        # 简化: 用下一时刻的价值估计做 V(s')
        if self.value_history:
            v_next = self.value_history[-1]
        else:
            v_next = 0.0

        rpe = r + self.gamma * v_next - v_s
        rpe = float(np.clip(rpe, -1.0, 1.0))

        # --- 更新预期价值 (TD 学习) ---
        self.expected_value = self.expected_value + self.alpha * rpe

        # --- 多巴胺发放 = sigmoid(RPE × 增益) ---
        dopamine = 1.0 / (1.0 + math.exp(-rpe * 5.0))  # 0~1
        dopamine = 0.1 + 0.8 * dopamine  # 基线 0.1，最高 0.9

        self.value_history.append(v_s)
        self.rpe_history.append(rpe)
        if len(self.value_history) > 100:
            self.value_history.pop(0)
            self.rpe_history.pop(0)

        return {
            "rpe": rpe,
            "dopamine": dopamine,
            "expected_value": self.expected_value,
            "actual_reward": r,
            "value_estimate": v_s,
        }

    # ------------------------------------------------------------------
    def get_arousal_from_dopamine(self) -> float:
        """把多巴胺水平映射为唤醒度 (给丘脑用)"""
        if not self.rpe_history:
            return 0.5
        recent = self.rpe_history[-5:]
        avg_abs = sum(abs(x) for x in recent) / len(recent)
        return float(min(1.0, 0.3 + avg_abs))

    # ------------------------------------------------------------------
    # 标准训练接口
    # ------------------------------------------------------------------
    def train_step(self, x, target=None, optimizer=None):
        """[P255] 兼容双签名：dict(batch, global_step) 走统一图契约（train_step_unified）；
        tensor 走旧感官接口（train_sensory_step）"""
        if isinstance(x, dict):
            return self.train_step_unified(x, target if target is not None else 0)
        if optimizer is not None:
            optimizer.zero_grad()
        result = self.train_sensory_step(x)
        if optimizer is not None:
            optimizer.step()
        return result
    def train_sensory_step(self, sensory_tensor: torch.Tensor) -> Dict[str, Any]:
        """Phase 9 修复：
          1. 对输入做 L2 归一化，防止 value_net 输出尺度爆炸
          2. target 做 clamp 限制范围
          3. 添加梯度裁剪（组件内部）
        [P207] 修复：移除自 backward，由训练引擎统一调度 backward
        """
        x = sensory_tensor.float()
        if x.size(-1) != 32:
            if not hasattr(self, '_da_proj'):
                self._da_proj = nn.Linear(x.size(-1), 32, device=x.device)
            x = self._da_proj(x)
        # Phase 9: 输入归一化
        x = torch.nn.functional.normalize(x, dim=-1)
        v_pred = self.value_net(x)
        # 自编码: 预测值应接近输入激活的均值
        target = x.mean(dim=-1, keepdim=True).clamp(-1.0, 1.0)
        loss = nn.functional.mse_loss(v_pred, target)
        # [P207] 修复：移除自 backward 和 clip_grad_norm_，由训练引擎统一调度
        # 返回 tensor loss 保留计算图
        return {
            'loss': loss,
            'recon_loss': float(loss.item()),
            'name': 'dopamine',
        }


# ===========================================================================


# [P168] 小脑已拆分到单独文件
from common.L4_1_models.neural.cerebellum import Cerebellum
