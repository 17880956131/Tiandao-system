# -*- coding: utf-8 -*-
"""P196 EngineSystemMixin — 引擎系统接口扩展

按P168 Mixin扩展模式，为EmbodiedCognitiveEngine补充三个系统接口：

  1. consume_world_state(ws) — 消费世界状态（感知→决策→学习闭环）
     从WorldState提取视觉/音频 → 编码 → 融合 → STDP+NN融合决策
     → 执行动作 → 环境反馈奖励 → 三因子STDP学习（P195i闭环）
  2. get_param_count()        — 可训练参数总数（系统状态报告用）
  3. set_inference_precision(bits) — 推理精度设置（低功耗int8省电）

依赖引擎已有组件：visual_encoder/audio_encoder/fusion/decision_head/
stdp_planner/explore_epsilon/compute_reward/execute_action委托。
创建：2026-09-07
"""
from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np

from .body_states import WorldState

_logger = logging.getLogger(__name__)


class EngineSystemMixin:
    """引擎系统接口Mixin（接入EmbodiedCognitiveEngine）"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._inference_bits: int = 8   # 默认低功耗int8
        self._world_consume_count: int = 0

    # ── 世界状态消费（感知→决策→学习） ──

    def consume_world_state(self, ws: WorldState) -> Dict:
        """消费一个世界状态，完成感知→决策→学习闭环

        Args:
            ws: 身体采集的世界状态（五层状态容器）

        Returns:
            决策结果：{action, confidence, reward, consumed}
        """
        result = {"consumed": False}
        # 1. 提取感知数据（门控过滤后可能为空）
        visual = self._extract_visual(ws)
        audio = self._extract_audio(ws)
        if visual is None and audio is None:
            return result
        # 2. 编码+融合（在线编码器）
        feats = []
        if visual is not None:
            feats.append(self._encode_visual(visual))
        if audio is not None:
            feats.append(self._encode_audio(audio))
        with np.errstate(all="ignore"):
            fused, _ = self.fusion(feats)
        fused_np = fused.detach().cpu().numpy().flatten()
        # 3. 决策：探索/利用
        action = self._decide(fused_np)
        # 4. 执行动作（委托系统层执行器）
        ok, _ = self._execute_action(action)
        # 5. 环境反馈奖励（P195i）
        reward = self.compute_reward(ws, action)
        # 6. 三因子STDP学习（以实际执行动作+奖励为学习目标）
        action_idx = self._action_index(action)
        self.stdp_planner.learn(fused_np, action_idx, reward)
        # 7. 记录
        self._last_reward = reward
        self._reward_history.append(reward)
        self._world_consume_count += 1
        result.update({
            "action": action,
            "reward": float(reward),
            "executed": ok,
            "confidence": float(self._nn_confidence(fused_np)),
            "consumed": True,
        })
        return result

    @staticmethod
    def _extract_visual(ws: WorldState):
        """从WorldState提取视觉帧（无数据返回None）"""
        try:
            frame = ws.sensor.camera_frame
            if frame is None:
                return None
            if hasattr(frame, "shape") and frame.shape and frame.size > 0:
                return frame
            if hasattr(frame, "__len__") and len(frame) > 0:
                return frame
            return None
        except Exception:
            return None

    @staticmethod
    def _extract_audio(ws: WorldState):
        """从WorldState提取音频（无数据返回None）"""
        try:
            audio = ws.sensor.microphone_audio
            if audio is None:
                return None
            if hasattr(audio, "__len__") and len(audio) > 0:
                return audio
            return None
        except Exception:
            return None

    def _decide(self, fused_np: np.ndarray) -> str:
        """融合决策：STDP偏好 + NN置信度，探索期随机"""
        # 探索（epsilon随机，保证未选动作有正反馈机会）
        rng = np.random.default_rng()
        if rng.random() < self.explore_epsilon:
            candidates = list(self.decision_head.ACTION_TYPES)
            return str(rng.choice(candidates))
        # STDP偏好（在线学习）
        stdp_scores = self.stdp_planner.plan(fused_np)
        stdp_action_idx = int(np.argmax(stdp_scores))
        stdp_action = self.decision_head.ACTION_TYPES[stdp_action_idx]
        # NN置信度（利用期融合）
        nn_conf = self._nn_confidence(fused_np)
        if nn_conf >= 0.30:
            nn_scores = self._nn_scores(fused_np)
            nn_action_idx = int(np.argmax(nn_scores))
            # 融合：NN为主（alpha=0.7），STDP为辅
            merged = (self.stdp_fusion_alpha * nn_scores
                      + (1 - self.stdp_fusion_alpha) * stdp_scores)
            return self.decision_head.ACTION_TYPES[int(np.argmax(merged))]
        return stdp_action

    def _nn_scores(self, fused_np: np.ndarray) -> np.ndarray:
        """NN决策头分数（fused→logits）"""
        import torch
        fused_t = torch.from_numpy(fused_np).float().unsqueeze(0)
        with torch.no_grad():
            logits = self.decision_head.classifier(fused_t)
        return logits.squeeze(0).cpu().numpy().astype(np.float64)

    def _nn_confidence(self, fused_np: np.ndarray) -> float:
        """NN决策置信度（softmax最大概率）"""
        import torch
        try:
            fused_t = torch.from_numpy(fused_np).float().unsqueeze(0)
            with torch.no_grad():
                logits = self.decision_head.classifier(fused_t)
            probs = torch.softmax(logits, dim=-1)
            return float(probs.max().item())
        except Exception:
            return 0.0

    def _action_index(self, action: str) -> int:
        """动作名→索引"""
        types = self.decision_head.ACTION_TYPES
        try:
            return types.index(action)
        except ValueError:
            return types.index("none")

    def _execute_action(self, action: str):
        """执行动作（委托系统层，P196由MobileSystemOrchestrator接线）"""
        executor = getattr(self, "_action_executor", None)
        if executor is None:
            return True, "no executor (mock)"
        try:
            return executor.execute_action(action)
        except Exception as exc:
            _logger.debug("动作执行失败: %s", exc)
            return False, str(exc)

    # ── 参数统计 ──

    def get_param_count(self) -> int:
        """可训练参数总数（含STDP的numpy权重估算）"""
        total = sum(p.numel() for p in self.parameters()
                    if p.requires_grad)
        total += self.stdp_planner.W.size
        return total

    # ── 推理精度（省电） ──

    def set_inference_precision(self, bits: int) -> None:
        """设置推理精度（低功耗int8 / 正常fp16/fp32）

        实际量化执行由推理引擎负责（引擎记录策略，供系统层查询）。
        """
        if bits not in (4, 8, 16, 32):
            _logger.warning("不支持的推理精度: %d bits，忽略", bits)
            return
        self._inference_bits = bits
        _logger.info("推理精度设为 %d bits", bits)

    def get_inference_precision(self) -> int:
        """当前推理精度（bits）"""
        return self._inference_bits
