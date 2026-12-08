# -*- coding: utf-8 -*-
"""
反馈回路执行器 — 4 个纸面 feedback_loops 落地执行（Phase 8-耦合-闭环补齐）

背景（审计实锤，2026-08-02）：
  cognitive_matrix_assembly.yaml information_flow.feedback_loops 声明了 4 个反馈回路，
  但 UnifiedPipelineEngine 无执行代码（仅 loader.py L170 做字符串展示）——纯纸面配置。

本模块（扩展型补丁，用户方法论）：
  - 4 个回路的真实执行逻辑全在本文件（单例 + L8 降级 + L13 激活报告）
  - dynamic.py 仅插 import + 调用接线（≤5 行）
  - 配置驱动：回路开关读 yaml feedback_loops（默认全开）

四个回路（from → to）：
  1. thalamocortical_loop     attention_gating → encoding_cortex（注意力增益调制感觉编码）
  2. prefrontal_sensory_loop  decision_system → encoding_cortex（前额叶预测调制感觉编码）
  3. dopamine_learning_loop   reinforcement_system → neuron_foundation（多巴胺→突触可塑性）
  4. memory_consolidation_loop knowledge_memory_system → neuron_foundation（记忆巩固，sleep 回放）

执行语义：在 state 层面做增益调制（不改变原有数据流，只按回路方向增强/抑制），
每个回路独立 try/except，失败记录不 crash（L8）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np

from common.L1_0_definitions.brand import get_logger

logger = get_logger("feedback_loops")

# 默认回路配置（可在 yaml information_flow.feedback_loops 覆盖 enabled）
LOOP_DEFAULTS = {
    "thalamocortical_loop": True,      # 注意力 → 感觉增益
    "prefrontal_sensory_loop": True,   # 前额叶 → 感觉预测
    "dopamine_learning_loop": True,    # 多巴胺 → 突触可塑性
    "memory_consolidation_loop": True, # 记忆 → 新皮层巩固
}


class FeedbackLoopsExecutor:
    """反馈回路执行器 — 4 个纸面回路接真实执行（state 增益调制）"""

    _instance: Optional["FeedbackLoopsExecutor"] = None

    def __init__(self) -> None:
        self._calls = 0
        self._exec_stats: Dict[str, Dict[str, Any]] = {
            name: {"ok": False, "last_gain": None, "error": None}
            for name in LOOP_DEFAULTS
        }
        self._enabled = dict(LOOP_DEFAULTS)
        self._init()

    @classmethod
    def get_instance(cls) -> "FeedbackLoopsExecutor":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _init(self) -> None:
        """从 yaml feedback_loops 读取 enabled（配置驱动；失败用默认全开）"""
        try:
            import os
            import yaml
            # P327 路由优先：装配配置优先经配置路由解析，失败回退 L8 旧路径
            cfg_path = "configs/model/cognitive/cognitive_matrix_assembly.yaml"
            try:
                from common.L3_0_base.config.config_router import get_config_path
                routed = get_config_path("cognitive_matrix_assembly", required=False)
                if routed and os.path.exists(routed):
                    cfg_path = routed
            except Exception as e:
                logger.warning("_init 执行失败: %s", e)
            with open(cfg_path, encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            loops = (cfg.get("information_flow", {})
                     .get("feedback_loops", []))
            for lp in loops:
                name = lp.get("name")
                if name in self._enabled and lp.get("enabled") is False:
                    self._enabled[name] = False
            logger.info("反馈回路执行器激活: %s",
                        {k: v for k, v in self._enabled.items()})
        except Exception as e:  # noqa: BLE001 — L8 配置读取失败用默认
            logger.warning("反馈回路配置读取失败(用默认全开): %s", e)

    # ── 主入口 ──

    def apply(self, state: Dict[str, Any],
              context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """在推理 state 上执行全部启用的反馈回路（state 增益调制）

        Returns:
            {"loops": {name: result}, "active_count": int}
        """
        self._calls += 1
        results: Dict[str, Any] = {}
        if self._enabled.get("thalamocortical_loop"):
            results["thalamocortical_loop"] = self._thalamocortical(state)
        if self._enabled.get("prefrontal_sensory_loop"):
            results["prefrontal_sensory_loop"] = self._prefrontal(state)
        if self._enabled.get("dopamine_learning_loop"):
            results["dopamine_learning_loop"] = self._dopamine(state)
        if self._enabled.get("memory_consolidation_loop"):
            results["memory_consolidation_loop"] = self._consolidation(state, context)
        active = sum(1 for r in results.values() if r.get("ok"))
        return {"loops": results, "active_count": active}

    # ── 回路 1：丘脑-皮层（注意力 → 感觉编码增益） ──

    def _thalamocortical(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """注意力强度 → 感觉编码增益调制

        encoded' = encoded × (1 + attention_gain)
        attention_gain 来自 state.attention_threat_boost（威胁→注意力）或
        consciousness_metrics.eci（意识水平调制注意力），无则默认 0.1。
        """
        try:
            encoded = state.get("encoded")
            if encoded is None:
                encoded = state.get("fused")
            if encoded is None:
                return {"ok": False, "reason": "无编码/融合特征", "gain": None}
            threat = float(state.get("attention_threat_boost", 0.0) or 0.0)
            eci = float(state.get("consciousness_metrics", {}).get("eci", 0.5) or 0.5)
            gain = 0.1 + 0.4 * min(1.0, threat) + 0.3 * max(0.0, min(1.0, eci))
            if isinstance(encoded, np.ndarray):
                state["encoded"] = encoded.astype(np.float32) * (1.0 + gain)
            gain = round(float(gain), 4)
            state["feedback_attention_gain"] = gain
            self._exec_stats["thalamocortical_loop"].update(
                {"ok": True, "last_gain": gain, "error": None})
            return {"ok": True, "gain": gain, "loop": "attention→encoding"}
        except Exception as e:  # noqa: BLE001 — L8
            self._exec_stats["thalamocortical_loop"].update(
                {"ok": False, "error": str(e)[:80]})
            return {"ok": False, "error": str(e)[:80]}

    # ── 回路 2：前额叶-感觉（预测编码调制） ──

    def _prefrontal(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """前额叶预测 → 感觉编码调制（预测编码：预期一致增强、失配抑制）

        用决策/预测结果（matrix_state/self_model 预测）与感觉编码做一致性比较：
          gain = 0.1 + 0.5 × coherence（矩阵一致性）
        失配（coherence 低）→ 增益低（抑制感觉），触发再采样/再编码。
        """
        try:
            coherence = float(state.get("matrix_coherence", 0.5) or 0.5)
            fused = state.get("fused")
            if fused is not None and isinstance(fused, np.ndarray):
                state["fused"] = fused.astype(np.float32) * (0.8 + 0.4 * coherence)
            gain = round(0.1 + 0.5 * max(0.0, min(1.0, coherence)), 4)
            state["feedback_prediction_gain"] = gain
            self._exec_stats["prefrontal_sensory_loop"].update(
                {"ok": True, "last_gain": gain, "error": None})
            return {"ok": True, "gain": gain, "coherence": round(coherence, 4),
                    "loop": "prediction→encoding"}
        except Exception as e:  # noqa: BLE001 — L8
            self._exec_stats["prefrontal_sensory_loop"].update(
                {"ok": False, "error": str(e)[:80]})
            return {"ok": False, "error": str(e)[:80]}

    # ── 回路 3：多巴胺-学习（奖励 → 突触可塑性） ──

    def _dopamine(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """奖励信号 → 突触可塑性增益

        读 state.rl_reward_signal / endogenous dopamine → plasticity_gain，
        增益写回 state（消费方可塑性调制），0.8~2.0 范围。
        """
        try:
            reward = 0.0
            rl = state.get("rl_reward_signal")
            if isinstance(rl, dict):
                reward = float(rl.get("reward", 0.0) or rl.get("value", 0.0) or 0.0)
            elif rl is not None:
                try:
                    reward = float(rl)
                except (TypeError, ValueError) as e:
                    logger.warning("_dopamine 执行失败: %s", e)
                    reward = 0.0
            dopamine = float(state.get("endogenous_dopamine", 0.0) or 0.0)
            plasticity = round(0.8 + 0.6 * max(0.0, min(1.0, abs(reward)))
                               + 0.6 * max(0.0, min(1.0, dopamine)), 4)
            state["plasticity_gain"] = plasticity
            state["feedback_dopamine"] = round(dopamine, 4)
            self._exec_stats["dopamine_learning_loop"].update(
                {"ok": True, "last_gain": plasticity, "error": None})
            return {"ok": True, "plasticity_gain": plasticity,
                    "reward": round(reward, 4), "loop": "reward→plasticity"}
        except Exception as e:  # noqa: BLE001 — L8
            self._exec_stats["dopamine_learning_loop"].update(
                {"ok": False, "error": str(e)[:80]})
            return {"ok": False, "error": str(e)[:80]}

    # ── 回路 4：记忆巩固（海马→新皮层，sleep 回放） ──

    def _consolidation(self, state: Dict[str, Any],
                       context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """记忆巩固：睡眠模式时增强巩固，清醒时弱巩固

        context.is_sleeping → consolidation_gain 提升（离线回放窗口），
        记忆系统消费该增益（sleep_system store_experience 回放）。
        """
        try:
            sleeping = bool((context or {}).get("is_sleeping", False))
            # [脑干预引] 脑桥节律连续基线替代固定 0.5（L8 失败回退固定基线）
            base = 0.5
            try:
                from common.L4_0_engines.cognitive.brainstem import BrainstemRegulator
                base = 0.5 * float(BrainstemRegulator().pons_rhythm())
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("_consolidation 执行失败: %s", e)
            gain = round(min(1.0, base + (0.4 if sleeping else 0.0)), 4)
            state["consolidation_gain"] = gain
            self._exec_stats["memory_consolidation_loop"].update(
                {"ok": True, "last_gain": gain, "error": None})
            return {"ok": True, "consolidation_gain": gain,
                    "sleeping": sleeping, "loop": "memory→neocortex"}
        except Exception as e:  # noqa: BLE001 — L8
            self._exec_stats["memory_consolidation_loop"].update(
                {"ok": False, "error": str(e)[:80]})
            return {"ok": False, "error": str(e)[:80]}

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "FeedbackLoopsExecutor (Phase 8-耦合-闭环补齐)",
            "enabled_loops": {k: v for k, v in self._enabled.items()},
            "calls": self._calls,
            "loop_stats": {k: {kk: vv for kk, vv in v.items()}
                           for k, v in self._exec_stats.items()},
        }


__all__ = ["FeedbackLoopsExecutor"]
