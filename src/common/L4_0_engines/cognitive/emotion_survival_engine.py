# -*- coding: utf-8 -*-
"""
EmotionSurvivalEngine — 情绪调制 + 内生多巴胺 + 生存策略选择引擎

从 ConsciousnessSyncMixin（_consciousness_mixin.py）中提取的独立类，负责三层生存相关计算：

  1. _apply_emotion_modulation  — VAD 情绪判定（杏仁核 AmygdalaEmotionModule）
     基于环境刺激特征构造 64 维情绪输入向量，调用 amygdala 模块评估
     valence/arousal/dominance 三维情绪状态，缓存结果供下一 tick 使用。

  2. _update_endogenous_dopamine  — RPE 多巴胺内生化
     基于 Schultz 多巴胺神经元实验模型：实际能量增益 vs 预期价值 →
     奖励预测误差（RPE）→ 内生多巴胺信号。多巴胺不再来自外部 reward，
     而是源自代谢生存的内在驱动。

  3. _select_survival_action  — 生存策略选择
     基于代谢能量状态和危机感选择行为模式：
       - 能量充足（normal）  → 维持当前行为，专注感知
       - 能量低（low）      → 增加探索频率，主动觅食
       - 临界（critical）   → 全力探索 + 降低意识活动以节能

依赖注入（构造函数）：
  - auto_trainables: 组件注册表，查找 amygdala_emotion_module / dopamine_reward_system
  - registry: ComponentRegistry 实例，fallback 查找
  - learnable_defaults: 可训练默认值（构造情绪输入向量、连接矩阵等）
  - metabolism: MetabolismCoupler 实例，提供 energy_budget / energy_sense_of_crisis /
                 energy_max / energy_critical_threshold / energy_low_threshold
"""

import logging
import numpy as np
from typing import Dict, Any, Optional

_logger = logging.getLogger("dynamic_brain_assembly")


class EmotionSurvivalEngine:
    """(P37 审计：项目共约100个Engine类。EmotionSurvivalEngine是情绪-生存引擎，情绪调制+内生多巴胺+生存策略，驱动系统生存导向的决策。)
    情绪-生存引擎：情绪调制 + 内生多巴胺 + 生存策略"""

    def __init__(
        self,
        auto_trainables=None,
        registry=None,
        learnable_defaults=None,
        metabolism=None,
    ):
        self._auto_trainables = auto_trainables or {}
        self._reg = registry
        self._learnable_defaults = learnable_defaults
        self._metabolism = metabolism  # MetabolismCoupler 实例，提供 energy_budget, energy_sense_of_crisis, energy_max 等
        self._last_emotion_state = None

    # ------------------------------------------------------------------
    # P31-2: 杏仁核情绪调制
    # ------------------------------------------------------------------
    def _apply_emotion_modulation(self, state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """P31-2: 杏仁核情绪调制 — 基于环境刺激产生情绪反应

        机制：
          1. 从 state 提取刺激特征（强度/激活脑区数/模态分布）
          2. 构造 64 维情绪输入向量
          3. 调用 AmygdalaEmotionModule.evaluate() 获取 VAD 情绪向量
          4. 返回结构化情绪状态（含 valence/arousal/dominance/label）

        情绪反应会反馈到 RL reward 信号（通过 state["emotion_state"]），
        影响下一 tick 的多巴胺系统和决策皮层。

        Returns:
            {
                "valence": float,       # 效价 [-1, 1]（负=不快，正=愉悦）
                "arousal": float,       # 唤醒度 [0, 1]（0=平静，1=激动）
                "dominance": float,     # 支配感 [0, 1]（0=失控，1=掌控）
                "label": str,           # 离散标签（如 "fear"/"joy"/"neutral"）
                "confidence": float,    # 评估置信度
            } 或 None
        """
        import numpy as np

        # 定位 amygdala 实例（可能在 _auto_trainables 或 _reg 中）
        amygdala = None
        # 尝试多种命名约定
        for key in ("reg_amygdala", "reg_amygdala_emotion_module",
                    "reg_emotion_modulator", "reg_amygdala_emotion"):
            entry = self._auto_trainables.get(key)
            if entry:
                inst = entry.get("instance")
                if inst is not None:
                    amygdala = inst
                    break

        if amygdala is None and self._reg is not None:
            # 从注册表查找
            try:
                for name in ("amygdala", "amygdala_emotion_module",
                             "emotion_modulator", "amygdala_emotion"):
                    inst = self._reg.get_preloaded(name)
                    if inst is not None:
                        amygdala = inst
                        break
            except Exception as e:
                _logger.warning("_apply_emotion_modulation 执行失败: %s", e)

        if amygdala is None:
            return None

        try:
            # 构造 64 维情绪输入向量
            # P34-6: 使用可训练默认值替代 np.zeros(64)
            ld_s = self._learnable_defaults.sensory.detach().cpu().numpy().astype(np.float32)
            emotion_input = ld_s.copy()

            # 维度 0-3: 刺激特征
            stimulus = float(state.get("stimulus_intensity", 0.0))
            emotion_input[0] = stimulus
            emotion_input[1] = stimulus * 0.8  # 刺激平方（强调强刺激）

            # 维度 4-7: 激活脑区统计
            if hasattr(self, "_regions") and self._regions:
                active_count = sum(1 for act in self._regions.values() if act and act.is_active())
                total = len(self._regions)
                emotion_input[4] = active_count / max(1, total)
                emotion_input[5] = min(1.0, active_count / 30.0)

            # 维度 8-15: 模态强度分布
            mod_intensities = state.get("modality_intensities", {})
            if isinstance(mod_intensities, dict):
                mod_map = {"text": 8, "vision": 9, "audio": 10, "touch": 11}
                for mod, idx in mod_map.items():
                    val = mod_intensities.get(mod, 0.0)
                    if isinstance(val, (int, float)):
                        emotion_input[idx] = float(val)

            # 维度 16-23: GWT 状态
            gwt = state.get("gwt", {})
            if isinstance(gwt, dict):
                emotion_input[16] = float(gwt.get("gwt_ignition", 0.0))

            # 维度 24-31: 意识指标
            cons = state.get("consciousness_metrics", {})
            if isinstance(cons, dict):
                emotion_input[24] = float(cons.get("eci", 0.0))
                emotion_input[25] = float(cons.get("activation_ratio", 0.0))

            # 维度 32-63: 上一 tick 情绪记忆（如有）
            prev_emotion = self._last_emotion_state
            if isinstance(prev_emotion, dict):
                emotion_input[32] = float(prev_emotion.get("valence", 0.0))
                emotion_input[33] = float(prev_emotion.get("arousal", 0.3))
                emotion_input[34] = float(prev_emotion.get("dominance", 0.5))

            # 归一化
            norm = float(np.linalg.norm(emotion_input))
            if norm > 1e-8:
                emotion_input = emotion_input / norm

            # 调用杏仁核评估
            emotion_vector = None
            if hasattr(amygdala, "evaluate"):
                emotion_vector = amygdala.evaluate(emotion_input)
            elif hasattr(amygdala, "forward"):
                import torch
                with torch.no_grad():
                    x = torch.from_numpy(emotion_input).float().unsqueeze(0)
                    vad = amygdala(x)
                    if hasattr(vad, "detach"):
                        vad = vad.detach().cpu().numpy().flatten()
                    emotion_vector = type("EV", (), {
                        "valence": float(np.clip(vad[0], -1, 1)),
                        "arousal": float(np.clip((vad[1] + 1) / 2, 0, 1)),
                        "dominance": float(np.clip((vad[2] + 1) / 2, 0, 1)),
                        "label": "neutral",
                        "confidence": 0.7,
                    })()

            if emotion_vector is None:
                return None

            result = {
                "valence": float(getattr(emotion_vector, "valence", 0.0)),
                "arousal": float(getattr(emotion_vector, "arousal", 0.0)),
                "dominance": float(getattr(emotion_vector, "dominance", 0.5)),
                "label": str(getattr(emotion_vector, "label", "neutral")),
                "confidence": float(getattr(emotion_vector, "confidence", 0.5)),
                "stimulus": stimulus,
            }

            # 缓存供下一 tick 使用
            self._last_emotion_state = result

            _logger.debug("P31 情绪反应: V=%.2f A=%.2f D=%.2f label=%s",
                         result["valence"], result["arousal"],
                         result["dominance"], result["label"])
            return result

        except Exception as e:
            _logger.debug("P31 杏仁核情绪调制失败: %s", e)
            return None

    # ------------------------------------------------------------------
    # P32-4 L4: 多巴胺内生化
    # ------------------------------------------------------------------
    def _update_endogenous_dopamine(self, state: Dict[str, Any], energy_gain: float) -> Dict[str, Any]:
        """P32-4 L4: 多巴胺内生化

        生物学依据：Schultz 的多巴胺神经元实验
            - 实际奖励 > 预期 → 多巴胺正发放（兴奋）
            - 实际奖励 = 预期 → 多巴胺基线（维持）
            - 实际奖励 < 预期 → 多巴胺抑制（失望）

        在 L4 中：
            - "实际奖励" = 能量增益（觅食成功）
            - "预期奖励" = 基于价值网络 V(s) 的预期能量增益
            - RPE = 实际 - 预期
            - 正 RPE → 多巴胺正发放 → 强化当前行为
            - 负 RPE → 多巴胺抑制 → 改变行为策略

        这样多巴胺不再来自外部 reward，而是源自代谢生存的内在驱动。
        """
        import numpy as np

        # 构造状态特征：能量、危机感、ECI、刺激强度、行为有效性
        energy = self._metabolism.energy_budget / self._metabolism.energy_max  # 归一化 [0, 1]
        crisis = self._metabolism.energy_sense_of_crisis
        eci = float(state.get("consciousness_metrics", {}).get("eci", 0.5))
        stimulus = float(state.get("stimulus_intensity", 0.0))
        tml = state.get("touch_motor_loop")
        behavior_eff = 0.0
        if tml and isinstance(tml, dict):
            loop_strength = float(tml.get("loop_strength", 0.0))
            behavior_eff = min(1.0, loop_strength / max(0.01, stimulus))

        state_features = np.array([
            energy, crisis, eci, stimulus, behavior_eff,
            # 补齐 32 维
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ], dtype=np.float32)

        # 实际奖励 = 能量增益（觅食回报）
        actual_reward = float(energy_gain)

        # 危机感作为"新颖度/探索驱动"：危机感越强，越需要探索
        novelty = crisis * 0.5

        # 调用 dopamine_reward_system 计算 RPE
        dopamine_inst = None
        for key in ("reg_dopamine_reward_system", "dopamine_reward_system"):
            entry = self._auto_trainables.get(key)
            if entry:
                dopamine_inst = entry.get("instance")
                break
        if dopamine_inst is None and self._reg is not None:
            dopamine_inst = self._reg.get_preloaded("dopamine_reward_system")

        rpe = 0.0
        dopamine_level = 0.5
        expected_value = 0.0

        if dopamine_inst is not None:
            try:
                rpe_result = dopamine_inst.compute_rpe(
                    current_state_features=state_features,
                    actual_reward=actual_reward,
                    novelty=novelty,
                )
                rpe = float(rpe_result.get("rpe", 0.0))
                dopamine_level = float(rpe_result.get("dopamine", 0.5))
                expected_value = float(rpe_result.get("expected_value", 0.0))

                # 把内生多巴胺写回 state，供 RL reward 信号使用
                state["endogenous_dopamine"] = {
                    "rpe": rpe,
                    "dopamine_level": dopamine_level,
                    "expected_value": expected_value,
                    "actual_reward": actual_reward,
                    "energy_gain": energy_gain,
                }
            except Exception as e:
                _logger.debug("P32-4 内生多巴胺计算失败: %s", e)

        return {
            "rpe": rpe,
            "dopamine_level": dopamine_level,
            "expected_value": expected_value,
            "actual_reward": actual_reward,
            "energy_gain": energy_gain,
            "endogenous": True,
        }

    # ------------------------------------------------------------------
    # P32-4 L4: 生存策略选择
    # ------------------------------------------------------------------
    def _select_survival_action(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """P32-4 L4: 生存策略选择

        基于代谢状态和危机感选择行为模式：
            - 能量充足（normal）：维持当前行为，专注感知
            - 能量低（low）：增加探索频率，寻找"食物"
            - 临界（critical）：全力探索，降低意识活动以节能

        这是意识作为"生存指挥官"的体现——意识决定行为方向。
        """
        energy = self._metabolism.energy_budget
        metabolism_crisis = self._metabolism.energy_sense_of_crisis
        # [P986 6.2] 跳3：意识态危机调制（nociception pain 经 ConsciousnessDecisionGateway
        # 意识态通道汇入）。L8：网关不可用/未启用 → 0.0，行为与改动前逐位一致。
        consciousness_crisis = 0.0
        try:
            from common.L4_0_engines.cognitive.consciousness_decision import (
                ConsciousnessDecisionGateway,
            )
            _gw = ConsciousnessDecisionGateway.get_instance()
            if _gw is not None and hasattr(_gw, "get_crisis_modulation"):
                consciousness_crisis = float(_gw.get_crisis_modulation())
        except Exception as e:  # noqa: BLE001 — L8 网关不可用 → 0
            _logger.warning("_select_survival_action 执行失败: %s", e)
            consciousness_crisis = 0.0
        # 有效危机 = 代谢危机 + 意识态危机（钳制 [0,1]）
        crisis = max(0.0, min(1.0, metabolism_crisis + consciousness_crisis))
        eci = float(state.get("consciousness_metrics", {}).get("eci", 0.5))
        stimulus = float(state.get("stimulus_intensity", 0.0))

        # [P986 6.2] 危机阈值（意识态危机驱动避险；energy normal 时也能触发）
        _crisis_urgent = 0.85   # 高危机 → 紧急避险（explore_urgent）
        _crisis_explore = 0.5   # 中危机 → 主动避险（explore）

        if energy <= self._metabolism.energy_critical_threshold \
                or crisis >= _crisis_urgent:
            # 临界状态：全力探索 + 意识节能
            action = "explore_urgent"
            explore_boost = 1.0
            eci_target = 0.3  # 降低意识以节能
            strategy = "critical_survival"
            if energy <= self._metabolism.energy_critical_threshold:
                reason = f"能量临界({energy:.1f})，全力探索+节能"
            else:
                reason = f"意识态危机({crisis:.2f})触发紧急避险"
        elif energy <= self._metabolism.energy_low_threshold \
                or crisis >= _crisis_explore:
            # 低能量：增加探索频率
            action = "explore"
            explore_boost = 0.5 + crisis * 0.5
            eci_target = 0.5 + crisis * 0.3
            strategy = "active_foraging"
            if energy <= self._metabolism.energy_low_threshold:
                reason = f"能量低({energy:.1f})，主动觅食"
            else:
                reason = f"意识态危机({crisis:.2f})触发主动避险"
        else:
            # 能量充足：维持当前行为，专注感知
            action = "exploit"
            explore_boost = 0.0
            eci_target = eci  # 维持当前 ECI
            strategy = "normal_operation"
            reason = f"能量充足({energy:.1f})，正常运作"

        # 危机感调制刺激增益：危机时对刺激更敏感
        stimulus_boost = 1.0 + crisis * 0.5

        return {
            "action": action,
            "strategy": strategy,
            "explore_boost": explore_boost,
            "eci_target": eci_target,
            "stimulus_boost": stimulus_boost,
            "reason": reason,
            "energy_level": "critical" if energy <= self._metabolism.energy_critical_threshold
                          else "low" if energy <= self._metabolism.energy_low_threshold
                          else "normal",
            "crisis": crisis,
            "metabolism_crisis": metabolism_crisis,
            "consciousness_crisis": consciousness_crisis,
        }
