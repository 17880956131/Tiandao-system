# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
motor_cortex.py
=======================================
运动皮层 (Motor Cortex) + 运动输出执行器 — 让系统从"被动感知"升级为"主动行动"。

背景:
  人类大脑有明确的运动输出通路:
    感觉皮层 ← 顶叶 ← 丘脑 ← 基底节 ← 皮层感觉区
    运动皮层 → 脊髓 → 肌肉

  现有系统只有输入 (摄像头/麦克风/文本 → 感知处理),
  完全缺失运动输出 — 无法与外部世界互动。

本模块实现:

  1. MotorCortex (运动皮层)
       - 接收"运动命令" (来自 BG 选中的动作)
       - 映射为具体执行计划
       - 输出 4 种运动模式: 语言/桌面/API/内部

  2. ActionExecutor (运动执行器)
       - 实际执行 MotorCortex 输出的命令
       - 返回执行结果作为"外部奖励"反馈给 BG 的 RPE

生物学依据:
  - 初级运动皮层 M1: 精细运动控制
  - 前运动皮层 PMd: 运动规划
  - 辅助运动区 SMA: 双侧运动序列
  - 小脑-丘脑-运动皮层闭环

>>> mc = MotorCortex(output_dim=64)
>>> plan = mc.plan(action='explore', state_context={'熵': 0.5})
>>> print(plan['motor_command'])
"""

from __future__ import annotations
from common.L4_1_models.neural.special.motor_cortex_trainable_mixin import MotorCortexTrainableMixin
from common.L3_0_base import BaseModule
from common.L3_0_base.models_neural.module_builder import ModuleBuilder

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

from ._types import MotorMode, MotorCommand

logger = logging.getLogger("ActionExecutor")


# ===========================================================================
# 运动皮层 (Motor Cortex) — 运动规划
# ===========================================================================
class MotorCortex(MotorCortexTrainableMixin, nn.Module):
    """
    运动皮层: 基底节输出的动作 → 具体的运动命令。

    工作原理:
      1. 接收 BG 选中的动作 + 当前状态上下文
      2. 用"运动规划网络"生成具体命令
      3. 输出 MotorCommand 给 ActionExecutor

    运动模式映射 (动作 → 模式):
      explore     → API_CALL (联网探索外部知识)
      exploit     → SPEAK (用已知知识回答问题)
      reflect     → INTERNAL (元认知反思)
      query       → SPEAK + API_CALL (主动提问 + 联网验证)
      associate   → INTERNAL (联想生成)
      consolidate → MEMORY_WRITE (巩固记忆)
      abstract    → INTERNAL (抽象化推理)
      rest        → INTERNAL (静息态整合)
    """

    _tiandao_meta = {
        "name": "motor_cortex",
        "brain_region": "motor_cortex",
        "brain_function": "运动皮层 — 运动规划与执行",
        "capabilities": ["motor_planning", "action_execution"],
        "call_site": "aux_post",
        "call_method": "plan",
        "call_interval": 5,
        "priority": 55,
        "pyramid_direction": "up",
        "target_system": "motor_system",
    }

    ACTION_MODE_MAP = {
        "explore":     MotorMode.API_CALL,
        "exploit":     MotorMode.SPEAK,
        "reflect":      MotorMode.INTERNAL,
        "query":        MotorMode.SPEAK,
        "associate":    MotorMode.INTERNAL,
        "consolidate":  MotorMode.MEMORY_WRITE,
        "abstract":     MotorMode.INTERNAL,
        "rest":         MotorMode.INTERNAL,
        # [P898-续 2026-10-27] 视觉云台动作（模型决策 → 物理电机）：
        #   camera_look_* trigger 与 HardwareActionBridge.map 条目一一对应（action_bridge.yaml），
        #   plan() 产出 MOTOR 模式命令 → ActionExecutor.execute → bridge → gateway → ONVIF。
        "camera_look_left":   MotorMode.MOTOR,
        "camera_look_right":  MotorMode.MOTOR,
        "camera_look_up":     MotorMode.MOTOR,
        "camera_look_down":   MotorMode.MOTOR,
        "camera_look_stop":   MotorMode.MOTOR,
        "camera_look_home":   MotorMode.MOTOR,
    }

    def __init__(self, state_dim: int = 64, output_dim: int = 64,
                 vocal_param_dim: int = 16, hidden_dim: int = 128):
        super().__init__()
        self.state_dim = state_dim
        self.output_dim = output_dim
        self.vocal_param_dim = vocal_param_dim
        self.hidden_dim = hidden_dim  # [P374] 新增

        # --- 运动规划网络 (状态 → 命令参数) ---
        # [P374] 硬编码改成 hidden_dim
        self.planner = nn.Sequential(
            nn.Linear(state_dim + 8, hidden_dim),   # 状态 + one-hot 动作
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, output_dim),
        )

        # --- 命令置信度网络 ---
        # [P374] 硬编码改成 hidden_dim // 4
        self.confidence_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim // 4),
            nn.Sigmoid(),
            nn.Linear(hidden_dim // 4, 1),
        )

        # --- 语音运动规划网络 (认知状态+情绪 → 发音参数) ---
        # 发音参数: pitch, volume, speed, vocal_tension, tongue_x, tongue_y,
        #           lip_rounding, lip_protrusion, airflow, breathiness, brightness,
        #           roughness, vibrato_rate, vibrato_depth, articulation_rate, stress
        self.vocal_planner = nn.Sequential(
            nn.Linear(state_dim + 8, hidden_dim),   # 状态 + 情绪特征
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, vocal_param_dim),
            nn.Sigmoid(),  # 发音参数归一化到[0,1]
        )

        # --- 已执行命令历史 ---
        self.executed_commands: List[MotorCommand] = []
        self.max_history = 30

        self._t = 0

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """标准训练接口: 接受 Tensor 输入, 经过 planner 网络, 返回可微输出

        P32-1 修复：返回 (batch_size, output_dim) 的张量而非标量
        之前 command_emb.mean() 把输出压缩成 0 维标量，导致 motor_output 维度塌陷。
        现在直接返回 command_emb，保留 output_dim 维度。
        """
        x = x.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        # 如果输入维度不匹配 planner，进行适配
        expected_input = self.state_dim + 8
        if x.size(-1) < expected_input:
            x = torch.nn.functional.pad(x, (0, expected_input - x.size(-1)))
        elif x.size(-1) > expected_input:
            x = x[:, :expected_input]
        command_emb = self.planner(x)
        # P32-1: 返回 (batch_size, output_dim) 张量，保留运动指令维度
        return command_emb

    def plan(
        self,
        action: str,
        state_context: Dict[str, float],
        bg_value: float = 0.0,
    ) -> MotorCommand:
        """
        根据动作 + 状态上下文生成运动命令。

        参数:
          action:        BG 选中的动作名
          state_context: 当前状态 (概念权重字典)
          bg_value:      BG 价值网络的 V(s) 估计

        返回: MotorCommand
        """
        self._t += 1

        # [P898-续 2026-10-27] 视觉云台语义动作专用分支：camera_look_* 是离散语义
        # 动作（左/右/上/下/停/回中），不需运动规划网络连续参数（one-hot 8 槽与
        # planner 权重保持不动，零兼容破坏）；置信度固定 0.8（语义动作确定性高，
        # bridge map scale 0.6 → step 0.48s）。
        if action in ("camera_look_left", "camera_look_right", "camera_look_up",
                      "camera_look_down", "camera_look_stop", "camera_look_home"):
            cmd = MotorCommand(
                mode=MotorMode.MOTOR,
                content=self._generate_content(
                    action, state_context, np.zeros(self.output_dim)),
                confidence=0.8,
                action_trigger=action,
                expected_reward=bg_value,
            )
            self.executed_commands.append(cmd)
            if len(self.executed_commands) > self.max_history:
                self.executed_commands.pop(0)
            return cmd

        # --- 1) 状态编码 ---
        top = sorted(state_context.items(), key=lambda x: -x[1])[:self.state_dim]
        feat = np.zeros(self.state_dim, dtype=np.float32)
        for idx, (_, w) in enumerate(top):
            feat[idx] = float(w)

        # --- 2) 动作 one-hot ---
        action_names = list(self.ACTION_MODE_MAP.keys())
        if action not in action_names:
            action = "internal"
        action_idx = action_names.index(action)
        action_onehot = np.zeros(8, dtype=np.float32)
        action_onehot[action_idx] = 1.0

        # --- 3) 运动规划 ---
        inp = np.concatenate([feat, action_onehot])
        inp_t = torch.from_numpy(inp).unsqueeze(0)
        command_emb = self.planner(inp_t).squeeze().detach().cpu().numpy()

        # --- 4) 置信度 ---
        state_t = torch.from_numpy(feat).unsqueeze(0)
        conf = float(torch.sigmoid(self.confidence_net(state_t)).squeeze())
        conf = np.clip(conf, 0.1, 0.95)

        # --- 5) 生成命令内容 ---
        mode = self.ACTION_MODE_MAP.get(action, MotorMode.INTERNAL)
        content = self._generate_content(action, state_context, command_emb)

        # --- 6) 构造 MotorCommand ---
        cmd = MotorCommand(
            mode=mode,
            content=content,
            confidence=conf,
            action_trigger=action,
            expected_reward=bg_value,
        )

        self.executed_commands.append(cmd)
        if len(self.executed_commands) > self.max_history:
            self.executed_commands.pop(0)

        return cmd

    # ------------------------------------------------------------------
    def _generate_content(
        self, action: str, state_context: Dict[str, float], emb: np.ndarray
    ) -> str:
        """根据动作生成具体的命令内容"""
        top_concepts = sorted(state_context.items(), key=lambda x: -x[1])[:5]
        top_names = "、".join(k for k, _ in top_concepts)

        if action == "explore":
            return "联网探索新概念，关键词: %s" % top_names
        elif action == "exploit":
            return "基于已知知识回答，核心概念: %s" % top_names
        elif action == "reflect":
            return "元认知反思: 当前核心概念 %s 的关联是什么？" % top_names
        elif action == "query":
            return "主动提问: %s 背后的深层原因是什么？" % top_names
        elif action == "associate":
            return "联想生成: %s 与什么有关联？" % top_names
        elif action == "consolidate":
            return "巩固记忆: 将 %s 存入长期记忆" % top_names
        elif action == "abstract":
            return "抽象化推理: %s 的通用模式是什么？" % top_names
        elif action == "rest":
            return "静息整合: 当前思维 %s 的总结" % top_names
        elif action.startswith("camera_look_"):
            _dir = action.replace("camera_look_", "")
            return "云台动作: 摄像头%s" % {
                "left": "左转", "right": "右转", "up": "上仰",
                "down": "下俯", "stop": "停止", "home": "回中",
            }.get(_dir, _dir)
        else:
            return "内部运算: %s" % top_names

    # ------------------------------------------------------------------
    def get_recent_commands(self, k: int = 5) -> List[MotorCommand]:
        return self.executed_commands[-k:]

    # ------------------------------------------------------------------
    # 全脑训练接口: 运动规划 + 置信度 → 自监督重建损失
    # ------------------------------------------------------------------
    def train_sensory_step(self, sensory_tensor: torch.Tensor) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        x = sensory_tensor.float()
        # planner 需要 (state_dim + 8) 维, confidence_net 需要 state_dim 维
        state_part = x[:, :self.state_dim] if x.size(-1) >= self.state_dim else \
            nn.functional.pad(x, (0, self.state_dim - x.size(-1)))
        plan_in = nn.functional.pad(state_part, (0, 8))
        out = self.planner(plan_in)
        conf = self.confidence_net(state_part)
        # 自监督: 输出应接近状态, 置信度应接近1
        recon_loss = nn.functional.mse_loss(out, state_part)
        conf_loss = nn.functional.mse_loss(conf, torch.ones_like(conf))
        loss = recon_loss + conf_loss * 0.1
        loss.backward()
        return {'recon_loss': float(loss.item()), 'name': 'motor_cortex'}

    # ------------------------------------------------------------------
    # 语音运动控制: 认知状态+情绪 → 发音参数向量
    # ------------------------------------------------------------------
    def vocal_control(self, state: torch.Tensor,
                      emotion: Optional[torch.Tensor] = None) -> torch.Tensor:
        """生成语音发音参数

        Args:
            state: 认知状态向量 (batch, state_dim)
            emotion: 情绪特征向量 (batch, 8)，None则用零向量

        Returns:
            vocal_params: 发音参数 (batch, vocal_param_dim)，范围[0,1]
            参数顺序: pitch, volume, speed, vocal_tension, tongue_x, tongue_y,
                     lip_rounding, lip_protrusion, airflow, breathiness, brightness,
                     roughness, vibrato_rate, vibrato_depth, articulation_rate, stress
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if emotion is None:
            emotion = torch.zeros(state.size(0), 8, device=state.device)
        if emotion.dim() == 1:
            emotion = emotion.unsqueeze(0)
        vocal_input = torch.cat([state, emotion], dim=-1)
        vocal_params = self.vocal_planner(vocal_input)
        return vocal_params

    # ------------------------------------------------------------------
    # P179 标准TrainableComponent接口
    # ------------------------------------------------------------------
    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def get_component_name(self) -> str:
        return "motor_cortex"

    def get_train_config(self):
        """[P368] TrainableComponent 接口：返回当前训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        if not hasattr(self, '_train_config') or self._train_config is None:
            try:
                self._train_config = self.get_default_train_config()
            except Exception as e:
                logger.warning("get_train_config 执行失败: %s", e)
                self._train_config = ComponentTrainConfig(name=getattr(self, 'get_component_name', lambda: 'unknown')())
        return self._train_config


    def is_trainable(self) -> bool:
        return True

    def train_step(self, batch: dict, global_step: int):
        """[P254] 统一图契约训练步（转发 Mixin train_step_unified；
        旧实现返回元组被 L8 静默跳过，已对齐为 TrainStepResult）"""
        return self.train_step_unified(batch, global_step)
        if x is None:
            x = batch.get("sensory_input")
        if x is None:
            return torch.tensor(0.0, requires_grad=True), {"status": "no_input"}
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = x.float()
        # 设备同步：确保输入与模型在同一设备
        target_device = next(self.parameters()).device
        if x.device != target_device:
            x = x.to(target_device)
        batch_size = x.size(0)

        # 运动规划部分
        state_part = x[:, :self.state_dim] if x.size(-1) >= self.state_dim else \
            nn.functional.pad(x, (0, self.state_dim - x.size(-1)))
        plan_in = nn.functional.pad(state_part, (0, 8))
        out = self.planner(plan_in)
        conf = self.confidence_net(state_part)
        recon_loss = nn.functional.mse_loss(out, state_part)
        conf_loss = nn.functional.mse_loss(conf, torch.ones_like(conf))

        # 生成情绪one-hot
        if "emotion_labels" in batch:
            emotion_labels = batch["emotion_labels"]
        else:
            emotion_labels = torch.randint(0, 8, (batch_size,), device=x.device)
        emotion = torch.zeros(batch_size, 8, device=x.device)
        emotion.scatter_(1, emotion_labels.unsqueeze(1), 1.0)

        # 语音运动控制: 生成发音参数
        vocal_params = self.vocal_control(state_part, emotion)

        # 损失1: 发音参数平滑性（降低权重）
        if batch_size > 1:
            vocal_smooth = nn.functional.mse_loss(
                vocal_params[1:], vocal_params[:-1].detach())
        else:
            vocal_smooth = torch.tensor(0.0, device=x.device)

        # 损失2: 发音参数范围约束
        vocal_range = torch.mean(torch.relu(0.1 - vocal_params) + torch.relu(vocal_params - 0.9))
        # 损失2b: 参数中心化（鼓励均值接近0.5，避免极端化）
        vocal_center = torch.abs(vocal_params.mean() - 0.5)

        # 损失3: 情绪区分度（不同情绪的发音参数应尽可能不同）
        if batch_size > 1:
            vocal_dist = torch.cdist(vocal_params, vocal_params)
            emo_dist = torch.cdist(emotion, emotion)
            mask = emo_dist > 0.5
            if mask.sum() > 0:
                emotion_diversity = -vocal_dist[mask].mean()
            else:
                emotion_diversity = torch.tensor(0.0, device=x.device)
        else:
            emotion_diversity = torch.tensor(0.0, device=x.device)

        # 损失4: 语义先验（关键参数应符合情绪常识）
        semantic_targets = torch.tensor([
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],   # neutral
            [0.7, 0.65, 0.7, 0.55, 0.75, 0.3], # happy
            [0.3, 0.35, 0.35, 0.4, 0.3, 0.4],  # sad
            [0.55, 0.75, 0.6, 0.8, 0.7, 0.7],  # angry
            [0.75, 0.6, 0.8, 0.6, 0.6, 0.4],   # surprised
            [0.55, 0.5, 0.55, 0.5, 0.55, 0.3], # curious
            [0.35, 0.3, 0.3, 0.35, 0.25, 0.4], # fatigued
            [0.75, 0.7, 0.8, 0.65, 0.75, 0.4], # excited
        ], device=x.device)
        key_indices = [0, 1, 2, 3, 10, 11]  # pitch,volume,speed,vocal_tension,brightness,roughness
        vocal_key_params = vocal_params[:, key_indices]
        target_key_params = semantic_targets[emotion_labels]
        semantic_prior = nn.functional.mse_loss(vocal_key_params, target_key_params)

        # 总损失
        total_loss = (recon_loss
                      + conf_loss * 0.1
                      + vocal_smooth * 0.1
                      + vocal_range * 0.2
                      + emotion_diversity * 0.15
                      + semantic_prior * 0.2 + vocal_center * 0.4)

        metrics = {
            "recon_loss": float(recon_loss.item()),
            "conf_loss": float(conf_loss.item()),
            "vocal_smooth": float(vocal_smooth.item()),
            "vocal_range": float(vocal_range.item()),
            "emotion_diversity": float(-emotion_diversity.item()) if emotion_diversity.item() != 0 else 0.0,
            "semantic_prior": float(semantic_prior.item()),
            "vocal_center": float(vocal_center.item()),
            "vocal_param_dim": float(self.vocal_param_dim),
        }
        return total_loss, metrics

# ===========================================================================
# 运动执行器 (Action Executor) — 实际运行命令
# ===========================================================================

    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())

class ActionExecutor(nn.Module, BaseModule):
    """
    运动执行器: 执行 MotorCortex 输出的命令并返回结果。

    执行器本身不需要梯度, 但会:
      1. 实际执行命令
      2. 评估执行效果 (外部奖励)
      3. 把奖励反馈给 BG 的价值网络

    4 种执行模式:
      SPEAK       → 返回文本 (模拟 TTS 输出, 用于内部对话)
      DESKTOP    → 执行桌面操作 (pyautogui 控制鼠标键盘)
      API_CALL   → 联网查询 (调用 web_fetcher 或 HTTP 请求)
      INTERNAL   → 内部运算 (直接返回结果)
      MEMORY_WRITE → 写入记忆
      DREAM      → 梦境探索 (调用 dream_time_model)
    """

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        return [
            {
                'name': 'input_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${input_dim}',
                    'out_features': '${hidden_dim}',
                }
            },
            {
                'name': 'activation',
                'type': 'ReLU',
                'args': {}
            },
            {
                'name': 'output_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${hidden_dim}',
                    'out_features': '${output_dim}',
                }
            },
        ]

    def __init__(self, web_fetcher=None, dream_model=None,
                 hardware_bridge=None,
                 layer_config: Optional[List[Dict[str, Any]]] = None):
        nn.Module.__init__(self)
        BaseModule.__init__(self, name='ActionExecutor')

        # [P898-续 2026-10-27] 硬件行动桥注入（M2）：MOTOR 模式命令 →
        #   HardwareActionBridge.forward → HardwareGateway.control（全部门控）。
        #   默认 None → MOTOR 分支诚实降级（L8 零回归）；bootstrap 注入实例。
        self.hardware_bridge = hardware_bridge

        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入")

        input_dim = 64
        hidden_dim = 128
        output_dim = 64
        context = {
            'input_dim': input_dim,
            'hidden_dim': hidden_dim,
            'output_dim': output_dim,
        }
        self._layer_config = layer_config
        self._built_layers = ModuleBuilder.build_layers(self, layer_config, context)

        self.web_fetcher = web_fetcher
        self.dream_model = dream_model
        self._executed_count = 0
        self._last_reward = 0.0

    # ------------------------------------------------------------------
    def execute(self, cmd: MotorCommand) -> Dict[str, Any]:
        """
        执行运动命令。

        返回:
          {'success': bool, 'reward': float (0~1),
           'result': 执行结果摘要, 'new_info': 获得的新信息}
        """
        self._executed_count += 1
        reward = 0.0
        result = ""
        new_info = {}

        try:
            if cmd.mode == MotorMode.SPEAK:
                # 语言输出: 模拟生成回复 (实际 TTS 走 TiandaoSystem)
                reward = 0.3 + cmd.confidence * 0.3
                result = "[SPEAK] 生成语言回复: %s" % cmd.content[:60]
                new_info = {"type": "language_output", "content": cmd.content}

            elif cmd.mode == MotorMode.API_CALL:
                # 联网探索: 调用 web_fetcher
                if self.web_fetcher is not None:
                    try:
                        query = cmd.content.replace("联网探索新概念，关键词: ", "")
                        web_results = self.web_fetcher.fetch(query)
                        if web_results and len(web_results) > 0:
                            reward = 0.5 + 0.2 * min(1.0, len(web_results) / 3.0)
                            result = "[API_CALL] 获取 %d 条网页结果" % len(web_results)
                            new_info = {"type": "web_data", "count": len(web_results),
                                        "preview": str(web_results[0])[:80]}
                        else:
                            reward = 0.1
                            result = "[API_CALL] 无结果"
                    except Exception as e:
                        logger.warning("execute 执行失败: %s", e)
                        reward = 0.1
                        result = "[API_CALL] 联网失败"
                else:
                    reward = 0.2
                    result = "[API_CALL] web_fetcher 未连接"
                new_info = new_info or {"type": "api_call", "mode": "skipped"}

            elif cmd.mode == MotorMode.INTERNAL:
                # 内部运算: 直接返回执行成功
                reward = 0.4 + cmd.confidence * 0.2
                result = "[INTERNAL] 内部运算完成"
                new_info = {"type": "internal_computation"}

            elif cmd.mode == MotorMode.MEMORY_WRITE:
                # 记忆写入: 确认写入成功
                reward = 0.35
                result = "[MEMORY] 记忆巩固请求已登记"
                new_info = {"type": "memory_consolidation"}

            elif cmd.mode == MotorMode.DREAM:
                # 梦境探索: 调用 dream_time_model
                if self.dream_model is not None:
                    try:
                        ds = self.dream_model.explore(
                            curiosity_signal=cmd.expected_reward,
                            hilbert=None,
                            real_seconds=1.0,
                        )
                        reward = 0.6
                        result = "[DREAM] 梦境探索完成: %s" % str(ds)[:80]
                        new_info = {"type": "dream_output", "content": str(ds)[:100]}
                    except Exception as e:
                        logger.warning("execute 执行失败: %s", e)
                        reward = 0.2
                        result = "[DREAM] 梦境探索失败"
                else:
                    reward = 0.2
                    result = "[DREAM] dream_model 未连接"

            elif cmd.mode == MotorMode.DESKTOP:
                # 桌面操作: 记录意图 (实际执行需要 GUI 环境)
                reward = 0.25
                result = "[DESKTOP] 桌面操作: %s" % cmd.content[:60]
                new_info = {"type": "desktop_intent", "content": cmd.content}

            elif cmd.mode == MotorMode.MOTOR:
                # [P898-续 2026-10-27] 硬件动作（云台/电机）：经 HardwareActionBridge
                #   → HardwareGateway.control 全部门控链（能量域→痛觉→白名单→参数→
                #   世界模型→审计）。bridge 未注入/未启用/未映射 → 诚实降级不冒充执行。
                _b = getattr(self, "hardware_bridge", None)
                if _b is None:
                    reward = 0.0
                    result = "[MOTOR] 硬件行动桥未注入，云台动作未下发（L8 降级）"
                    new_info = {"type": "motor_skipped", "reason": "no_bridge"}
                else:
                    try:
                        _r = _b.forward(cmd)
                        if isinstance(_r, dict) and _r.get("ok"):
                            reward = 0.7 + cmd.confidence * 0.2
                            result = "[MOTOR] 云台动作已下发: %s" % cmd.content[:60]
                            new_info = {"type": "motor_executed",
                                        "result": _r.get("message", "")}
                        elif isinstance(_r, dict):
                            reward = 0.1
                            result = "[MOTOR] 云台动作被门控拒绝: %s" % \
                                _r.get("error", "unknown")[:80]
                            new_info = {"type": "motor_blocked", "error": _r.get("error", "")}
                        else:
                            reward = 0.0
                            result = "[MOTOR] 云台动作未下发（桥未启用/未映射）"
                            new_info = {"type": "motor_skipped", "reason": "bridge_off"}
                    except Exception as _e:  # noqa: BLE001 — L8
                        reward = 0.0
                        result = "[MOTOR] 云台执行异常: %s" % str(_e)[:80]
                        new_info = {"type": "motor_error", "message": str(_e)[:100]}

            else:
                reward = 0.1
                result = "[UNKNOWN] 未知运动模式"

        except Exception as e:
            reward = 0.0
            result = "[ERROR] 执行失败: %s" % str(e)[:80]
            new_info = {"type": "error", "message": str(e)[:100]}

        self._last_reward = reward

        return {
            "success": reward > 0.1,
            "reward": reward,
            "result": result,
            "new_info": new_info,
            "command": cmd,
        }

    # ------------------------------------------------------------------
    def get_execution_stats(self) -> Dict[str, Any]:
        return {
            "executed_count": self._executed_count,
            "last_reward": self._last_reward,
        }

    # ------------------------------------------------------------------
    def get_last_reward_and_clear(self) -> float:
        """[P899] 取最近一次 execute() 奖励并清零（防跨步重复计奖）。

        语义：每个 pipeline 步由装配层 compute_rl_reward wrapper 消费一次；
        执行与消费之间只保留最后一次 execute() 的结果，消费后归零。
        未消费前再次 execute() 会覆盖（保留最新一次），不做累加。
        """
        r = float(self._last_reward)
        self._last_reward = 0.0
        return r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播：使用动态构建的层进行简单的前向传播

        Args:
            x: 输入张量 [batch_size, input_dim]

        Returns:
            输出张量 [batch_size, output_dim]
        """
        for name, layer in self._built_layers.items():
            x = layer(x)
        return x


# ===========================================================================
# 便捷函数
# ===========================================================================
def create_motor_system(
    state_dim: int = 64,
    web_fetcher=None,
    dream_model=None,
) -> Tuple[MotorCortex, ActionExecutor]:
    """
    创建完整的运动系统。
    返回: (MotorCortex, ActionExecutor)
    """
    mc = MotorCortex(state_dim=state_dim, output_dim=64)
    ae = ActionExecutor(web_fetcher=web_fetcher, dream_model=dream_model)
    return mc, ae