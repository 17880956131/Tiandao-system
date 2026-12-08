# -*- coding: utf-8 -*-
"""P195 具身认知引擎 — 移动端五层状态到全脑认知的适配器

替换SimpleCognitiveModel（基于规则的硬编码），使用真正的神经网络认知：
  - 视觉编码器（CNN，复用P192设计）
  - 音频编码器（1D CNN，复用P193设计）
  - 运动编码器（MLP，处理IMU数据）
  - 多模态融合（拼接+投影到统一认知空间）
  - 决策网络（从融合特征映射到Action类型+参数）
  - 认知指标更新（能量/注意力/清晰度从融合特征动态计算）

两种模式：
  - light: 只用编码器+融合+决策网络（快速，适合手机端实时推理）
  - full:  额外加载融合语言模型做深度认知推理（慢速，但认知能力更强）

接口与SimpleCognitiveModel完全兼容，可直接替换。

创建：2026-09-07
"""
from __future__ import annotations
import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.brand import get_logger
from .body_states import WorldState
from .engine_system_mixin import EngineSystemMixin
from common.L3_0_base.base.trainer.trainable_component import (
    BaseTrainableComponent, ComponentTrainConfig, TrainStepResult,
    ComponentRegistry,
)

_logger = get_logger("embodied_cognitive_engine")


# [P168] 编码器组已提取到 embodied_encoders.py，re-import 保持向后兼容
from common.L3_0_base.hardware.mobile.embodied_encoders import (  # noqa: F401
    VisualEncoder,
    AudioEncoder,
    MotionEncoder,
    DeviceStateEncoder,
    MultimodalFusion,
    ActionDecisionHead,
    STDPPlanner,
)


# ═══════════════════════════════════════════════════════════════
# 具身认知引擎（主类）
# ═══════════════════════════════════════════════════════════════
class EmbodiedCognitiveEngine(EngineSystemMixin, BaseTrainableComponent):
    """具身认知引擎 — 移动端五层状态到认知决策的真正神经网络实现

    替换SimpleCognitiveModel（基于规则的硬编码）。
    接口完全兼容：perceive_and_decide(world_state) + update_world_state(ws, decision)

    TrainableComponent接口（P145）：
      - get_trainable_params(): 返回所有可训练参数
      - get_component_name(): 返回"embodied_cognitive_engine"
      - train_step(): 具身自监督训练（视觉时序+音频时序+跨模态双向预测）
      - get_default_train_config(): 默认训练配置
    通过ComponentRegistry注册，由WholeBrainTrainingEngine统一调度。

    [P196] EngineSystemMixin扩展：consume_world_state（感知→决策→学习闭环）
    / get_param_count / set_inference_precision（低功耗精度）
    """

    def __init__(
        self,
        d_model: int = 256,
        mode: str = "light",
        device: str = "cpu",
        cognitive_bus_enabled: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.mode = mode  # light / full
        self.device = device
        self.cognitive_bus_enabled = cognitive_bus_enabled
        self._cognitive_bus = None
        # STDP规划器（任务3）：融合特征闭环利用，从零在线学习
        n_actions = len(ActionDecisionHead.ACTION_TYPES)
        self.stdp_planner = STDPPlanner(
            d_model=d_model, n_actions=n_actions, lr=0.01, k=8)
        self.stdp_fusion_alpha = 0.7  # NN权重（STDP=0.3）
        # STDP与NN分工统计（P195h任务2）
        self._consensus_count = 0
        self._stdp_stable_action = "none"
        self._explore_phase = False
        # 环境反馈（P195i）
        self._last_reward = 0.0
        self._reward_prev_frame = None
        self._reward_history = []
        self.explore_epsilon = 0.1  # 探索期随机动作概率（保证各动作有正反馈机会）

        # 模态编码器
        self.visual_encoder = VisualEncoder(d_model).to(device)
        self.audio_encoder = AudioEncoder(d_model).to(device)
        self.motion_encoder = MotionEncoder(d_model).to(device)
        self.device_encoder = DeviceStateEncoder(d_model).to(device)

        # 融合+决策
        self.fusion = MultimodalFusion(d_model, n_modalities=4).to(device)
        self.decision_head = ActionDecisionHead(d_model).to(device)

        # 自监督预测头（P192/P193验证的机制）
        # 视觉时序预测头：visual_t → 预测 visual_{t+1}
        self.visual_pred_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Linear(d_model, d_model),
        ).to(device)
        # 音频时序预测头：audio_t → 预测 audio_{t+1}
        self.audio_pred_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Linear(d_model, d_model),
        ).to(device)
        # 跨模态预测头：visual → audio（看到画面预测声音）
        self.visual_to_audio_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Linear(d_model, d_model),
        ).to(device)
        # 跨模态预测头：audio → visual（听到声音预测画面）
        self.audio_to_visual_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Linear(d_model, d_model),
        ).to(device)
        # 融合级预测头（P195d新增）：融合特征 → 重建视觉/音频目标
        # 让融合模块（含modal_weights）参与训练，学会"重视信息量大的模态"
        self.fused_to_visual_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Linear(d_model, d_model),
        ).to(device)
        self.fused_to_audio_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Linear(d_model, d_model),
        ).to(device)

        # EMA目标编码器（2026-09-07 P195b新增，解决自监督"目标漂移"问题）
        # 标准做法（BYOL/MoCo）：目标特征由不更新梯度的EMA副本编码，
        # 稳定不变，预测头才能真正学习"源→目标"映射。
        # 若用在线编码器同时编码源和目标，目标每步随权重变化（移动目标），
        # 预测头追逐移动目标导致loss无法收敛（合成数据验证已证实）。
        self.ema_visual_encoder = VisualEncoder(d_model).to(device)
        self.ema_audio_encoder = AudioEncoder(d_model).to(device)
        # 初始化为在线编码器权重
        self.ema_visual_encoder.load_state_dict(self.visual_encoder.state_dict())
        self.ema_audio_encoder.load_state_dict(self.audio_encoder.state_dict())
        # EMA动量（0.99 = 目标缓慢跟随在线编码器）
        self.ema_momentum = 0.99
        # EMA参数不参与训练
        for p in self.ema_visual_encoder.parameters():
            p.requires_grad = False
        for p in self.ema_audio_encoder.parameters():
            p.requires_grad = False

        # 认知状态
        self.attention_focus = "idle"
        self._last_modal_weights = None
        self._decision_history = []

        # 统计
        self._total_decisions = 0
        self._action_counts = {}

        _logger.info(
            "EmbodiedCognitiveEngine initialized: d_model=%d, mode=%s, device=%s, "
            "params=%.2fM",
            d_model, mode, device, self.count_parameters() / 1e6,
        )

    # ── TrainableComponent 接口（P145） ─────────────────────────
    def get_component_name(self) -> str:
        """组件名称（注册到ComponentRegistry）"""
        return "embodied_cognitive_engine"

    def get_trainable_params(self) -> list:
        """可训练参数（全部编码器+融合+决策+预测头）"""
        return [p for p in self.parameters() if p.requires_grad]

    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())

    def get_train_config(self):
        """[P368] TrainableComponent 接口：返回当前训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        if not hasattr(self, '_train_config') or self._train_config is None:
            try:
                self._train_config = self.get_default_train_config()
            except Exception:
                self._train_config = ComponentTrainConfig(name=getattr(self, 'get_component_name', lambda: 'unknown')())
        return self._train_config

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """具身自监督训练步骤

        四个自监督目标（不需要人工标注，均为P192/P193验证过的成立关系）：
          1. 视觉时序预测：帧t视觉特征 → 帧t+1视觉特征（MSE，连续帧相似）
          2. 音频时序预测：音频段t特征 → 音频段t+1特征（MSE，连续段相似）
          3. 跨模态双向预测：视觉→音频（同一场景画面预测声音）+ 音频→视觉
          注意：运动(IMU)→视觉内容 的预测目标不成立（运动不决定画面内容），
          已移除（2026-09-07，P195b验证发现）。

        batch格式（与P192/P193验证一致）：
          - visual_t: (B, 3, H, W) 或 (B, d_model) 已编码特征
          - visual_next: (B, 3, H, W) 或 (B, d_model)
          - audio_t: (B, L) 或 (B, d_model)
          - audio_next: (B, L) 或 (B, d_model)
        """
        metrics = {}
        auxiliary_losses = {}

        # ── 1. 视觉时序预测（目标由EMA编码器产生，稳定不变） ──
        visual_loss = None
        if "visual_t" in batch and "visual_next" in batch:
            # 源帧编码可训练（编码器收到梯度）
            vt_feat = self._encode_visual(batch["visual_t"])
            # 目标帧由EMA编码器编码（无梯度，稳定目标）
            with torch.no_grad():
                vn_feat = self.ema_visual_encoder(
                    self._visual_to_4d(batch["visual_next"]).to(self.device)
                )
            pred_vn = self.visual_pred_head(vt_feat)
            visual_loss = F.mse_loss(pred_vn, vn_feat)
            metrics["visual_temporal_loss"] = visual_loss.item()
            auxiliary_losses["visual_temporal"] = visual_loss

        # ── 2. 音频时序预测（目标由EMA编码器产生，稳定不变） ──
        audio_loss = None
        if "audio_t" in batch and "audio_next" in batch:
            at_feat = self._encode_audio(batch["audio_t"])
            with torch.no_grad():
                an_feat = self.ema_audio_encoder(
                    self._audio_to_3d(batch["audio_next"]).to(self.device)
                )
            pred_an = self.audio_pred_head(at_feat)
            audio_loss = F.mse_loss(pred_an, an_feat)
            metrics["audio_temporal_loss"] = audio_loss.item()
            auxiliary_losses["audio_temporal"] = audio_loss

        # ── 3. 跨模态双向预测（同一场景的画面与声音互相关联） ──
        if "visual_t" in batch and "audio_t" in batch:
            vt_feat = self._encode_visual(batch["visual_t"])
            at_feat = self._encode_audio(batch["audio_t"])
            # 视觉 → 音频（看到画面预测声音）：源可训练，目标EMA稳定
            pred_audio_from_visual = self.visual_to_audio_head(vt_feat)
            with torch.no_grad():
                at_target = self.ema_audio_encoder(
                    self._audio_to_3d(batch["audio_t"]).to(self.device)
                )
            cross_v2a = F.mse_loss(pred_audio_from_visual, at_target)
            metrics["cross_visual_to_audio"] = cross_v2a.item()
            auxiliary_losses["cross_visual_to_audio"] = cross_v2a * 0.5
            # 音频 → 视觉（听到声音预测画面）：源可训练，目标EMA稳定
            pred_visual_from_audio = self.audio_to_visual_head(at_feat)
            with torch.no_grad():
                vt_target = self.ema_visual_encoder(
                    self._visual_to_4d(batch["visual_t"]).to(self.device)
                )
            cross_a2v = F.mse_loss(pred_visual_from_audio, vt_target)
            metrics["cross_audio_to_visual"] = cross_a2v.item()
            auxiliary_losses["cross_audio_to_visual"] = cross_a2v * 0.5

            # ── 4. 融合级自监督目标（P195d）：融合特征重建视觉/音频 ──
            # 梯度流经fusion（含modal_weights），让融合权重学会"重视信息量大的模态"
            fused, fw = self.fusion([vt_feat, at_feat])
            self._last_modal_weights = {
                m: w for m, w in zip(
                    ["visual", "audio", "motion", "device"], fw.tolist())}
            # 融合特征 → 重建视觉目标
            pred_vis_from_fused = self.fused_to_visual_head(fused)
            fus_v2v = F.mse_loss(pred_vis_from_fused, vt_target)
            metrics["fused_to_visual"] = fus_v2v.item()
            auxiliary_losses["fused_to_visual"] = fus_v2v * 0.3
            # 融合特征 → 重建音频目标
            pred_aud_from_fused = self.fused_to_audio_head(fused)
            fus_v2a = F.mse_loss(pred_aud_from_fused, at_target)
            metrics["fused_to_audio"] = fus_v2a.item()
            auxiliary_losses["fused_to_audio"] = fus_v2a * 0.3

            # ── 5. 未来预测目标（P195e）：融合特征 → 预测下一帧/下一段 ──
            # 未来预测比重建当前更难：要求融合提取"可预测未来"的信息，
            # 权重偏向信息量大且可预测的模态（学会区分模态重要性）
            if "visual_next" in batch and "audio_next" in batch:
                with torch.no_grad():
                    vn_target = self.ema_visual_encoder(
                        self._visual_to_4d(batch["visual_next"]).to(self.device))
                    an_target = self.ema_audio_encoder(
                        self._audio_to_3d(batch["audio_next"]).to(self.device))
                # 融合特征 → 预测下一视觉特征
                pred_vn_from_fused = self.fused_to_visual_head(fused)
                future_v = F.mse_loss(pred_vn_from_fused, vn_target)
                metrics["future_visual"] = future_v.item()
                auxiliary_losses["future_visual"] = future_v * 0.5
                # 融合特征 → 预测下一音频特征
                pred_an_from_fused = self.fused_to_audio_head(fused)
                future_a = F.mse_loss(pred_an_from_fused, an_target)
                metrics["future_audio"] = future_a.item()
                auxiliary_losses["future_audio"] = future_a * 0.5

            # ── 6. 融合权重熵正则（只对有效模态，P195e修复伪解） ──
            # 此前对全部4维计算，权重可转移到无数据模态（特征为0不影响重建）
            # 满足偏离均匀——伪解。现在只对有数据的前2个模态计算。
            import math
            active = fw[:2] / (fw[:2].sum() + 1e-8)  # 归一化到有效模态
            entropy = -(active * torch.log(active + 1e-8)).sum()
            max_entropy = math.log(2)  # 2个有效模态
            sparsity = (max_entropy - entropy) * 0.02
            metrics["fusion_sparsity"] = sparsity.item()
            auxiliary_losses["fusion_sparsity"] = sparsity

            # ── 7. 决策对齐目标（P195h任务2修复）：决策头学习STDP偏好 ──
            # 背景：自监督目标只过编码器+融合，决策头从未被训练（永远none）。
            # 修复：决策头输出对齐STDP从零学到的偏好分布（模仿学习），
            # 让NN学会"这个融合特征模式→倾向什么动作"，与STDP收敛到共同偏好。
            if self.stdp_planner.learn_count > 0:
                with torch.no_grad():
                    stdp_scores = self.stdp_planner.plan(
                        fused.detach().cpu().numpy().flatten().astype(np.float32))
                    stdp_target = F.softmax(
                        torch.from_numpy(stdp_scores).float(), dim=-1).to(self.device)
                dec_logits = self.decision_head.classifier(fused)
                decision_align = F.kl_div(
                    F.log_softmax(dec_logits, dim=-1),
                    stdp_target, reduction='batchmean')
                metrics["decision_align"] = decision_align.item()
                auxiliary_losses["decision_align"] = decision_align * 0.1

        # ── 主损失：所有自监督目标求和 ──
        if not auxiliary_losses:
            # 无任何输入，返回零损失
            return TrainStepResult(
                loss=torch.tensor(0.0, device=self.device, requires_grad=True),
                metrics={"loss": 0.0},
            )

        total = sum(auxiliary_losses.values())
        metrics["loss"] = total.item()
        return TrainStepResult(
            loss=total,
            metrics=metrics,
            auxiliary_losses=auxiliary_losses,
        )

    # ── EMA目标编码器更新 ──
    def is_trainable(self) -> bool:
        """[P368] TrainableComponent 接口：检查是否可训练"""
        config = self.get_train_config()
        return config.enabled and not config.freeze and len(self.get_trainable_params()) > 0


    def update_ema(self):
        """每步训练后调用：EMA目标编码器 = momentum*EMA + (1-momentum)*在线"""
        with torch.no_grad():
            for ema_p, online_p in zip(
                self.ema_visual_encoder.parameters(),
                self.visual_encoder.parameters(),
            ):
                ema_p.data.mul_(self.ema_momentum).add_(
                    online_p.data, alpha=1 - self.ema_momentum)
            for ema_p, online_p in zip(
                self.ema_audio_encoder.parameters(),
                self.audio_encoder.parameters(),
            ):
                ema_p.data.mul_(self.ema_momentum).add_(
                    online_p.data, alpha=1 - self.ema_momentum)

    # ── 世代权重落盘/加载（任务2） ───────────────────────────
    def save_generation(self, name: str = "embodied_cognitive",
                        version: int = 3, tag: str = "full") -> str:
        """引擎权重落盘为世代文件（data/training_cache/generations/）

        命名对齐P191-P194世代格式：gen_{version:03d}_{name}_v{version}_{tag}.pt
        从零训练的具身引擎权重，独立于语言模型世代文件。
        """
        import os
        gen_dir = os.path.join("data", "cache", "generations")
        os.makedirs(gen_dir, exist_ok=True)
        path = os.path.join(
            gen_dir, f"gen_{version:03d}_{name}_v{version}_{tag}.pt")
        payload = {
            "state_dict": {k: v.cpu() for k, v in self.state_dict().items()},
            "stdp": self.stdp_planner.state_dict(),
            "version": version,
            "d_model": self.d_model,
            "mode": self.mode,
            "component": "embodied_cognitive_engine",
            "trained_from_scratch": True,  # 从零训练，无第三方权重
        }
        torch.save(payload, path)
        return path

    def load_generation(self, path: str) -> bool:
        """加载世代权重文件（恢复引擎+STDP状态）"""
        import os
        if not os.path.exists(path):
            return False
        # weights_only=False：payload含numpy数组（STDP的W），信任来源（自身生成）
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if "state_dict" in payload:
            self.load_state_dict(payload["state_dict"])
        if "stdp" in payload:
            self.stdp_planner.load_state_dict(payload["stdp"])
        return True

    # ── 环境反馈奖励（P195i任务：给动作赋予语义） ───────────
    def compute_reward(self, world_state: WorldState, action: str) -> float:
        """基于传感器事件的规则奖励（最小语义集）

        给动作赋予语义：什么感知事件 → 什么动作是"正确"的。
        这是无监督自举的唯一解（自举无外部信号必然锁定）：
        奖励信号携带"什么模式→什么动作"的信息，打破锁定。

        最小语义集（可配置扩展）：
          - 音频能量高（声音事件）→ 正确动作 vibrate（被唤醒/响应）
          - 视觉变化大（画面事件）→ 正确动作 tap（探查/互动）
          - 低电量（设备事件）→ 正确动作 open_app（省电管理）
          - 静止（无事件）→ 正确动作 none（待机）
        """
        reward = 0.0
        ws = world_state

        # 事件检测
        audio_rms = 0.0
        if ws.sensor.microphone_audio is not None:
            try:
                import numpy as np
                audio_rms = float(np.sqrt(
                    np.mean(np.asarray(ws.sensor.microphone_audio) ** 2)))
            except Exception:
                audio_rms = 0.0
        audio_event = audio_rms > 0.05

        visual_event = False
        if getattr(ws.sensor, "camera_frame", None) is not None:
            try:
                import numpy as np
                frame = np.asarray(ws.sensor.camera_frame)
                # 与上一帧的差异（画面变化）
                prev = getattr(self, "_reward_prev_frame", None)
                if prev is not None and prev.shape == frame.shape:
                    diff = float(np.mean(np.abs(frame.astype(np.float32)
                                               - prev.astype(np.float32))))
                    visual_event = diff > 8.0
                self._reward_prev_frame = frame.copy()
            except Exception:
                visual_event = False

        battery_event = float(getattr(ws.device, "battery_level", 1.0)) < 0.25

        # 语义映射：正确动作 → +1，其他 → 惩罚/0
        if audio_event:
            reward += 1.0 if action == "vibrate" else -0.5
        if visual_event:
            reward += 1.0 if action == "tap" else -0.5
        if battery_event:
            reward += 1.0 if action == "open_app" else -0.5
        if not (audio_event or visual_event or battery_event):
            # 静止：观察是正确行为
            reward += 1.0 if action == "none" or action is None else -0.3
        return reward

    # ── 认知意识矩阵接入（P195f任务3） ─────────────────────────
    def _init_cognitive_bus(self):
        """初始化认知意识矩阵（CognitiveStateBus）

        融合特征 → 认知意识矩阵（state.cognitive_matrix）：
        让神经网络感知的融合特征进入项目认知内核的状态空间，
        为后续认知意识矩阵的STDP规划/RL学习提供输入。
        """
        if not self.cognitive_bus_enabled or self._cognitive_bus is not None:
            return
        try:
            import os
            from common.L4_0_engines.cognitive.context.cognitive.state.bus import (
                CognitiveStateBus)
            bus_path = os.path.join("data", "cache", "embodied_cognitive_bus")
            self._cognitive_bus = CognitiveStateBus(bus_path)
            self._cognitive_bus.initialize()
            _logger.info("认知意识矩阵接入: CognitiveStateBus initialized at %s", bus_path)
        except Exception as e:
            _logger.warning("认知意识矩阵初始化失败（降级为无矩阵）: %s", e)
            self._cognitive_bus = None

    def _update_cognitive_matrix(self, fused_feat: torch.Tensor):
        """把融合特征注入认知意识矩阵（0.9*old + 0.1*new 平滑）"""
        if self._cognitive_bus is None:
            return None
        try:
            vec = fused_feat.detach().cpu().numpy().flatten().astype(np.float32)
            if self._cognitive_bus.state.cognitive_matrix is None:
                self._cognitive_bus.state.cognitive_matrix = vec.copy()
            else:
                old = self._cognitive_bus.state.cognitive_matrix
                # 维度对齐
                if old.shape != vec.shape:
                    if old.size < vec.size:
                        self._cognitive_bus.state.cognitive_matrix = vec.copy()
                        return vec
                    else:
                        padded = np.zeros_like(old)
                        padded[:vec.size] = vec
                        vec = padded
                self._cognitive_bus.state.cognitive_matrix = (
                    0.9 * self._cognitive_bus.state.cognitive_matrix + 0.1 * vec)
            return self._cognitive_bus.state.cognitive_matrix
        except Exception as e:
            _logger.debug("认知意识矩阵更新失败: %s", e)
            return None

    def _get_consciousness_state(self) -> dict:
        """读取认知意识矩阵状态（意识层输出）"""
        if self._cognitive_bus is None or self._cognitive_bus.state.cognitive_matrix is None:
            return {"enabled": False}
        try:
            mat = self._cognitive_bus.state.cognitive_matrix
            norm = float(np.linalg.norm(mat))
            active = float((np.abs(mat) > 1e-6).mean())
            return {
                "enabled": True,
                "matrix_norm": norm,
                "matrix_active_ratio": active,
                "matrix_dim": list(mat.shape),
            }
        except Exception as e:
            _logger.debug("意识态读取失败: %s", e)
            return {"enabled": False}

    # ── 自监督训练辅助方法 ──
    def _visual_to_4d(self, x) -> torch.Tensor:
        """规范化视觉输入为 (B, 3, H, W)（兼容numpy）"""
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        if x.dim() == 2 and x.size(-1) == self.d_model:
            # 已编码特征，直接unsqueeze（EMA编码器会处理）
            return x.unsqueeze(1)
        if x.dim() == 3:
            return x.unsqueeze(0)
        return x

    def _audio_to_3d(self, x) -> torch.Tensor:
        """规范化音频输入为 (B, 1, L)（兼容numpy）"""
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        if x.dim() == 1:
            return x.unsqueeze(0).unsqueeze(0)
        if x.dim() == 2 and x.size(-1) != self.d_model:
            return x.unsqueeze(1)
        return x

    def _encode_visual(self, x) -> torch.Tensor:
        """编码视觉输入（支持原始帧或已编码特征，兼容numpy）"""
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        if x.dim() == 2 and x.size(-1) == self.d_model:
            return x.to(self.device)  # 已编码
        return self.visual_encoder(x.to(self.device))

    def _encode_audio(self, x) -> torch.Tensor:
        """编码音频输入（支持原始波形或已编码特征，兼容numpy）"""
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        if x.dim() == 2 and x.size(-1) == self.d_model:
            return x.to(self.device)  # 已编码
        return self.audio_encoder(x.to(self.device))

    def register_to_registry(self) -> str:
        """注册到ComponentRegistry（P145统一训练调度）"""
        ComponentRegistry.get_instance().register(self)
        _logger.info("EmbodiedCognitiveEngine 已注册到ComponentRegistry: %s",
                     self.get_component_name())
        return self.get_component_name()

    # ── 原接口保持兼容 ─────────────────────────────────────────
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameters(self):
        for m in [self.visual_encoder, self.audio_encoder, self.motion_encoder,
                  self.device_encoder, self.fusion, self.decision_head,
                  self.visual_pred_head, self.audio_pred_head,
                  self.visual_to_audio_head, self.audio_to_visual_head,
                  self.fused_to_visual_head, self.fused_to_audio_head]:
            yield from m.parameters()
    def perceive_and_decide(self, world_state: WorldState) -> dict:
        """感知世界状态，做出认知决策（真正的神经网络前向）

        Returns:
            decision dict（与SimpleCognitiveModel兼容）:
              - action_type: str or None
              - action_params: dict
              - reason: str
              - cognitive_energy: float
              - attention_focus: str
              - modal_weights: dict（各模态注意力权重）
              - confidence: float
        """
        ws = world_state
        modal_features = []
        available_modalities = []

        # 1. 视觉编码
        if ws.sensor.has_visual() and ws.sensor.camera_frame is not None:
            try:
                import numpy as np
                frame = ws.sensor.camera_frame
                if isinstance(frame, np.ndarray):
                    # (H, W, 3) -> (3, H, W) -> tensor
                    t = torch.from_numpy(frame).permute(2, 0, 1).float().unsqueeze(0) / 255.0
                    t = t.to(self.device)
                    with torch.no_grad():
                        feat = self.visual_encoder(t)
                    modal_features.append(feat.cpu())
                    available_modalities.append("visual")
            except Exception as e:
                _logger.debug("Visual encoding failed: %s", e)

        # 2. 音频编码
        if ws.sensor.has_audio() and ws.sensor.microphone_audio is not None:
            try:
                import numpy as np
                audio = ws.sensor.microphone_audio
                if isinstance(audio, np.ndarray):
                    t = torch.from_numpy(audio).float().unsqueeze(0).unsqueeze(0)
                    t = t.to(self.device)
                    with torch.no_grad():
                        feat = self.audio_encoder(t)
                    modal_features.append(feat.cpu())
                    available_modalities.append("audio")
                    # 音频能量
                    rms = float(np.sqrt(np.mean(audio ** 2)))
                else:
                    rms = 0.0
            except Exception as e:
                _logger.debug("Audio encoding failed: %s", e)
                rms = 0.0
        else:
            rms = 0.0

        # 3. 运动编码
        if ws.sensor.imu is not None:
            try:
                imu = ws.sensor.imu
                vec = torch.tensor([[
                    imu.acceleration[0], imu.acceleration[1], imu.acceleration[2],
                    imu.gyroscope[0], imu.gyroscope[1], imu.gyroscope[2],
                    imu.magnetometer[0], imu.magnetometer[1], imu.magnetometer[2],
                    imu.orientation[0], imu.orientation[1], imu.orientation[2],
                ]], dtype=torch.float32).to(self.device)
                with torch.no_grad():
                    feat = self.motion_encoder(vec)
                modal_features.append(feat.cpu())
                available_modalities.append("motion")
            except Exception as e:
                _logger.debug("Motion encoding failed: %s", e)

        # 4. 设备状态编码
        try:
            ds = ws.device
            # 网络类型one-hot简化为数值
            net_map = {"none": 0, "wifi": 1, "cellular": 2, "ethernet": 3}
            net_val = net_map.get(ds.network_type, 0)
            charging = 1.0 if ds.power_source != "battery" else 0.0
            vec = torch.tensor([[
                ds.battery_level, ds.temperature / 50.0,
                ds.cpu_load, ds.memory_used_mb / max(ds.memory_total_mb, 1),
                net_val / 3.0, ds.screen_brightness, ds.volume, charging,
            ]], dtype=torch.float32).to(self.device)
            with torch.no_grad():
                feat = self.device_encoder(vec)
            modal_features.append(feat.cpu())
            available_modalities.append("device")
        except Exception as e:
            _logger.debug("Device state encoding failed: %s", e)

        # 5. 多模态融合
        if not modal_features:
            # 没有任何模态数据，返回待机决策
            return {
                'action_type': None,
                'action_params': {},
                'reason': '无感知输入，待机中',
                'cognitive_energy': max(0.1, ws.cognitive_energy - 0.02),
                'attention_focus': 'idle',
                'modal_weights': {},
                'confidence': 0.0,
            }

        with torch.no_grad():
            fused, weights = self.fusion(modal_features)
            decision = self.decision_head(fused)

        self._last_modal_weights = {
            m: w for m, w in zip(
                ["visual", "audio", "motion", "device"],
                weights.tolist(),
            )
        }

        # 认知意识矩阵接入（P195f任务3）：融合特征 → 意识矩阵
        if self._cognitive_bus is None:
            self._init_cognitive_bus()
        self._update_cognitive_matrix(fused)

        # ── STDP规划器闭环（任务3）：融合特征 → STDP动作偏好 ──
        fused_np = fused.detach().cpu().numpy().flatten().astype(np.float32)
        stdp_scores = self.stdp_planner.plan(fused_np)  # (n_actions,)
        # 神经网络probs与STDP偏好融合（0.7*NN + 0.3*STDP）
        nn_probs = decision["action_probs"]  # {action_type: prob}
        nn_arr = np.array(
            [nn_probs.get(t, 0.0) for t in ActionDecisionHead.ACTION_TYPES],
            dtype=np.float32,
        )
        stdp_soft = np.exp(stdp_scores - stdp_scores.max())
        stdp_soft = stdp_soft / (stdp_soft.sum() + 1e-8)

        # ── STDP与NN分工（P195h任务2 + P195i奖励语义） ──
        # 探索期（NN置信度<0.30，NN还没学会）：STDP主导，
        #   STDP携带奖励语义探索正确动作，NN通过decision_align对齐学习
        # 成熟期（NN置信度≥0.30）：融合决策（NN精细主导）
        nn_top = ActionDecisionHead.ACTION_TYPES[int(np.argmax(nn_arr))]
        stdp_top = ActionDecisionHead.ACTION_TYPES[int(np.argmax(stdp_soft))]
        nn_conf = float(nn_arr.max())
        if nn_conf < 0.30:
            # 探索期：STDP主导（奖励驱动探索）+ epsilon随机探索
            self._explore_phase = True
            consensus_boost = 1.0
            if np.random.random() < self.explore_epsilon:
                # 随机探索：保证未选动作也有正反馈机会（打破覆盖不足）
                fused_action = str(np.random.choice(
                    ActionDecisionHead.ACTION_TYPES))
                stdp_scores_all = self.stdp_planner.plan(fused_np)
                stdp_soft_all = np.exp(stdp_scores_all - stdp_scores_all.max())
                stdp_soft_all = stdp_soft_all / (stdp_soft_all.sum() + 1e-8)
                fused_confidence = float(
                    stdp_soft_all[
                        ActionDecisionHead.ACTION_TYPES.index(fused_action)])
            else:
                fused_action = stdp_top
                fused_confidence = float(stdp_soft.max())
        else:
            # 成熟期：NN与STDP融合（共识增强/分歧NN主导）
            self._explore_phase = False
            if nn_top == stdp_top and nn_top != "none":
                fused_probs = (
                    self.stdp_fusion_alpha * nn_arr
                    + (1 - self.stdp_fusion_alpha) * stdp_soft
                )
                consensus_boost = 1.15  # 共识增强（习惯化确认）
            else:
                # 分歧：NN主导（精细判断），STDP仅微调
                fused_probs = 0.85 * nn_arr + 0.15 * stdp_soft
                consensus_boost = 1.0
            fused_probs = fused_probs / (fused_probs.sum() + 1e-8)
            fused_idx = int(np.argmax(fused_probs))
            fused_action = ActionDecisionHead.ACTION_TYPES[fused_idx]
            fused_confidence = float(fused_probs[fused_idx])
        # 记录分工统计
        self._consensus_count += int(nn_top == stdp_top and nn_top != "none")
        self._stdp_stable_action = stdp_top  # STDP当前稳定偏好
        # ── 环境反馈奖励（P195i）：给动作赋予语义 ──
        reward = self.compute_reward(ws, fused_action)
        self._last_reward = reward
        # 决策后STDP三因子学习：前突触×后突触×奖励调制
        # 关键：learn目标=实际执行的fused_action（reward是对它的评估），
        # 而非NN的原始输出（探索期NN未学会，会误导STDP）
        exec_idx = ActionDecisionHead.ACTION_TYPES.index(fused_action)
        self.stdp_planner.learn(fused_np, exec_idx, reward=reward)

        # 6. 注意力分配（基于模态权重）
        if "audio" in self._last_modal_weights and self._last_modal_weights["audio"] > 0.3:
            if rms > 0.05:
                self.attention_focus = "user_speech"
            else:
                self.attention_focus = "audio_environment"
        elif "visual" in self._last_modal_weights and self._last_modal_weights["visual"] > 0.3:
            self.attention_focus = "visual_environment"
        elif "motion" in self._last_modal_weights and self._last_modal_weights["motion"] > 0.3:
            self.attention_focus = "motion"
        else:
            self.attention_focus = "multimodal"

        # 7. 认知能量（基于融合特征的范数和模态丰富度）
        fused_norm = float(fused.norm().item())
        energy = min(1.0, 0.3 + fused_norm * 0.1 + len(available_modalities) * 0.1)

        # 8. 构建Action参数（STDP融合后的动作）
        action_type = fused_action
        action_params = {}
        if action_type == "vibrate":
            action_params = {"duration_ms": decision["params"]["duration_ms"]}
        elif action_type == "tap":
            action_params = {"x": decision["params"]["x"], "y": decision["params"]["y"]}
        elif action_type == "swipe":
            action_params = {
                "x1": decision["params"]["x"], "y1": 0.3,
                "x2": decision["params"]["x"], "y2": 0.7,
            }
        elif action_type == "input_text":
            action_params = {"text": f"认知输出_{self._total_decisions}"}
        elif action_type == "open_app":
            action_params = {"package_name": "com.tiandao.cognitive"}

        # 9. 意识调制置信度（任务1）：矩阵活跃（信息丰富）→ 提高置信度
        consciousness = self._get_consciousness_state()
        base_confidence = fused_confidence * consensus_boost  # 共识增强
        if consciousness.get('enabled'):
            # 意识活跃度 = 矩阵非零比例 × 归一化范数
            active = min(1.0, consciousness.get('matrix_active_ratio', 0.0)
                         * min(1.0, consciousness.get('matrix_norm', 0.0) / 1.0))
            confidence = base_confidence * (0.6 + 0.4 * active)
        else:
            confidence = base_confidence
        # 动作阈值判断（探索期低阈值允许试动作，成熟期0.30）
        explore_threshold = 0.10 if self._explore_phase else 0.30
        if confidence < explore_threshold:
            action_type = "none"
            action_params = {}

        # 10. 生成原因（基于模态和注意力，不是硬编码规则）
        reason_parts = []
        if "visual" in available_modalities:
            reason_parts.append("视觉感知")
        if "audio" in available_modalities:
            reason_parts.append(f"音频(能量={rms:.4f})")
        if "motion" in available_modalities:
            reason_parts.append("运动感知")
        if "device" in available_modalities:
            reason_parts.append(f"设备(电量={ws.device.battery_level:.2f})")
        stdp_info = f"STDP#{self.stdp_planner.learn_count}" if self.stdp_planner.learn_count else "STDP初始"
        cons_info = f"意识调制={confidence:.3f}" if consciousness.get('enabled') else "意识未启用"
        reason = (f"多模态融合[{'+'.join(reason_parts)}]→注意力={self.attention_focus}"
                  f"→决策={action_type} [{stdp_info}|{cons_info}]")

        # 统计
        self._total_decisions += 1
        self._action_counts[action_type] = self._action_counts.get(action_type, 0) + 1
        self._reward_history.append(reward)
        self._decision_history.append({
            "step": self._total_decisions,
            "action": action_type,
            "confidence": confidence,
            "modalities": available_modalities,
            "attention": self.attention_focus,
            "consensus": consensus_boost > 1.0,
            "stdp_top": stdp_top,
            "nn_top": nn_top,
            "reward": reward,
        })

        # 意识层输出（认知意识矩阵状态）
        return {
            'action_type': action_type if action_type != "none" else None,
            'action_params': action_params,
            'reason': reason,
            'cognitive_energy': energy,
            'attention_focus': self.attention_focus,
            'modal_weights': self._last_modal_weights,
            'confidence': confidence,
            'consciousness': consciousness,
            'stdp_learn_count': self.stdp_planner.learn_count,
            'consensus': consensus_boost > 1.0,
            'nn_top': nn_top,
            'stdp_top': stdp_top,
            'reward': reward,
        }

    def update_world_state(self, world_state: WorldState, decision: dict):
        """根据决策更新WorldState的认知指标"""
        world_state.cognitive_energy = decision.get('cognitive_energy', world_state.cognitive_energy)
        # 注意力映射到0-1（idle=0.2, 其他=0.6-0.9）
        attention_map = {
            "idle": 0.2, "motion": 0.5, "audio_environment": 0.6,
            "visual_environment": 0.7, "user_speech": 0.9, "multimodal": 0.8,
        }
        world_state.attention_focus = attention_map.get(
            decision.get('attention_focus', 'idle'), 0.5
        )
        # 清晰度随注意力和置信度提升
        confidence = decision.get('confidence', 0.0)
        if decision.get('attention_focus') != "idle":
            world_state.clarity = min(1.0, world_state.clarity + 0.01 + confidence * 0.02)
        else:
            world_state.clarity = max(0.3, world_state.clarity - 0.01)
        # 保存模态权重到Self Model
        if decision.get('modal_weights'):
            world_state.self_model = {
                "attention_modalities": decision['modal_weights'],
                "current_focus": decision.get('attention_focus'),
                "decision_confidence": confidence,
                "total_decisions": self._total_decisions,
            }

    def get_status(self) -> dict:
        """获取引擎状态"""
        return {
            "d_model": self.d_model,
            "mode": self.mode,
            "device": self.device,
            "total_params": self.count_parameters(),
            "total_decisions": self._total_decisions,
            "action_counts": self._action_counts,
            "last_modal_weights": self._last_modal_weights,
            "attention_focus": self.attention_focus,
        }
