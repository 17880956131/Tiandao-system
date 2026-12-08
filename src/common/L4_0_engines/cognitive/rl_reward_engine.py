# -*- coding: utf-8 -*-
"""
RLRewardEngine — RL奖励信号引擎（从 whole_brain/assembler/dynamic.py 下沉）

RL 奖励权威计算入口（P37）
全脑认知管道中的 RL 奖励信号应由本引擎统一计算。
领域特定的内在奖励（world_model/intrinsic_motivation/SNN）属于各自领域，
不在本引擎统一范围内。

系统身份: 参见 configs/common/registries/alias_registry.yaml §system_identity
  本组件从 dynamic.py 的 _build_rl_reward_signal 方法提取，
  实现内部奖励信号（ECI + GWT + 刺激 + 多巴胺）和外部任务奖励的混合计算。

  职责:
    1. 基于 ECI/GWT/刺激/多巴胺 计算内部奖励
    2. 计算外部任务奖励（当有 external_target 时）
    3. 混合内部和外部奖励

  用法:
    engine = RLRewardEngine()
    reward = engine.compute(state, last_eci, last_gwt, stimulus_intensity, auto_trainables, reg, external_target)
"""


from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
from typing import Any, Dict, Optional

_logger = get_logger("rl_reward")


class RLRewardEngine:
    """(P37 审计：项目共约100个Engine类。RLRewardEngine是RL奖励信号引擎，统一计算内部奖励(ECI+GWT+刺激+多巴胺)和外部奖励，是项目RL奖励的唯一权威计算入口。)
    RL 奖励信号引擎"""
    
    def compute(
        self,
        state: Dict[str, Any],
        last_eci: float = 0.5,
        last_gwt_ignition: float = 0.5,
        stimulus_intensity: float = 0.0,
        auto_trainables: Optional[Dict[str, Any]] = None,
        reg: Any = None,
        external_target: Any = None,
    ) -> Dict[str, Any]:
        """计算 RL 奖励信号
        
        Returns:
            {
                "reward": float,
                "internal_reward": float,
                "external_reward": float,
                "has_external_task": bool,
                "eci_component": float,
                "gwt_component": float,
                "stimulus_component": float,
                "dopamine_component": float,
            }
        """
        # 1. ECI 分量
        eci_component = max(0.0, min(1.0, float(last_eci)))
        
        # 2. GWT 点火分量
        gwt_component = max(0.0, min(1.0, float(last_gwt_ignition)))
        
        # 3. 刺激强度分量
        stimulus_component = max(0.0, min(1.0, float(stimulus_intensity)))
        
        # 4. dopamine 分量
        dopamine_component = 0.5
        try:
            dopamine_inst = None
            if auto_trainables:
                for key in ("reg_dopamine_reward_system", "dopamine_reward_system"):
                    entry = auto_trainables.get(key)
                    if entry is not None:
                        dopamine_inst = entry.get("instance")
                        break
            if dopamine_inst is None and reg is not None:
                dopamine_inst = reg.get_preloaded("dopamine_reward_system") if hasattr(reg, 'get_preloaded') else None
            if dopamine_inst is not None:
                dop_state = state.get("auto_reg_dopamine_reward_system")
                if isinstance(dop_state, dict):
                    dop_val = dop_state.get("dopamine_level")
                    if isinstance(dop_val, (int, float)):
                        dopamine_component = max(0.0, min(1.0, float(dop_val)))
        except Exception as e:
            _logger.warning("compute 执行失败: %s", e)
        
        # 加权合成总 reward
        internal_reward = (
            0.4 * eci_component
            + 0.2 * gwt_component
            + 0.2 * stimulus_component
            + 0.2 * dopamine_component
        )
        
        # 外部任务驱动
        has_external = False
        external_reward = 0.0
        if external_target is not None:
            has_external = True
            external_reward = self._compute_external_reward(state, external_target)
        
        if has_external and abs(external_reward) > 0.01:
            total_reward = 0.5 * internal_reward + 0.5 * max(0.0, external_reward)
        else:
            total_reward = internal_reward
        
        return {
            "reward": float(total_reward),
            "internal_reward": float(internal_reward),
            "external_reward": float(external_reward),
            "has_external_task": has_external,
            "eci_component": float(eci_component),
            "gwt_component": float(gwt_component),
            "stimulus_component": float(stimulus_component),
            "dopamine_component": float(dopamine_component),
        }
    
    def _compute_external_reward(self, state: Dict[str, Any], external_target: Any) -> float:
        """计算外部任务奖励"""
        import numpy as np
        try:
            if isinstance(external_target, (int, float)):
                # 从 state 中找到最接近的 scalar
                target_val = float(external_target)
                # 尝试多种输出来源
                output_candidates = []
                for key in ("motor_output", "fused", "decision_output", "matrix_state"):
                    val = state.get(key)
                    if val is not None:
                        if isinstance(val, np.ndarray):
                            output_candidates.append(float(np.mean(val)))
                        elif isinstance(val, (int, float)):
                            output_candidates.append(float(val))
                
                if output_candidates:
                    actual = output_candidates[0]
                    # 使用 smooth L1 风格的负误差作为 reward
                    error = abs(actual - target_val)
                    reward = 1.0 / (1.0 + error)
                    return float(reward)
            elif isinstance(external_target, (list, np.ndarray)):
                # 向量目标
                target_vec = np.array(external_target, dtype=np.float32)
                for key in ("motor_output", "fused", "decision_output"):
                    val = state.get(key)
                    if isinstance(val, np.ndarray):
                        actual = val.flatten()[:len(target_vec)]
                        if len(actual) == len(target_vec):
                            error = float(np.linalg.norm(actual - target_vec))
                            return 1.0 / (1.0 + error)
            return 0.0
        except Exception as e:
            _logger.warning("_compute_external_reward 执行失败: %s", e)
            return 0.0
