# -*- coding: utf-8 -*-
"""
NeurotransmitterTickEngine — 神经递质 tick 编排器（从 whole_brain/assembler/dynamic.py 下沉）

系统身份: 参见 configs/common/registries/alias_registry.yaml §system_identity
  本组件从 dynamic.py 的 _tick_neurotransmitters + _apply_neurotransmitter_modulation 提取。
  注意：不是重新实现神经递质系统，而是编排调用已注入的 SerotoninStabilizer/
  GlutamateExcitatoryNetwork/AcetylcholineArousal/NoradrenalineAlertness 实例。

  职责:
    1. 编排四大神经递质系统的 tick 调用
    2. 将递质输出调制成动态激活参数

  用法:
    engine = NeurotransmitterTickEngine(neurotransmitter_dict, learnable_defaults)
    results = engine.tick(stimulus_intensity, dyn_act, state)
    modulation = engine.apply_modulation(results, dyn_act_params)
"""

from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
from typing import Any, Dict, Optional

import numpy as np
import torch

_logger = get_logger("neurotransmitter")


class NeurotransmitterTickEngine:
    """(P37 审计：项目共约100个Engine类。NeurotransmitterTickEngine是神经递质tick编排器，调度血清素+谷氨酸等神经递质系统的每时间步更新。)
    神经递质 tick 编排器"""
    
    def __init__(
        self,
        neurotransmitter: Dict[str, Any],
        learnable_defaults: Any = None,
    ):
        self._nt = neurotransmitter
        self._ld = learnable_defaults
    
    def tick(
        self,
        stimulus_intensity: float,
        dyn_act: Dict[str, Any],
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        """四大神经递质系统 tick"""
        nt = self._nt
        results = {}
        
        # --- 准备输入信号 ---
        dyn_values = list(dyn_act.values()) if dyn_act else []
        if dyn_values:
            dyn_arr = np.array([float(v) if isinstance(v, (int, float)) else 0.0
                                for v in dyn_values], dtype=np.float32)
        else:
            ld_em = self._ld.emotion if self._ld else torch.zeros(8)
            dyn_arr = ld_em.detach().cpu().numpy().astype(np.float32) if hasattr(ld_em, 'detach') else np.zeros(8, dtype=np.float32)
        
        emotion_vec = state.get("emotion_vector")
        if emotion_vec is None:
            emotion_vec = dyn_arr[:8]
            if len(emotion_vec) < 8:
                emotion_vec = np.pad(emotion_vec, (0, 8 - len(emotion_vec)))
        
        ld_sensory = self._ld.sensory if self._ld else torch.zeros(64)
        sensory_vec = ld_sensory.detach().cpu().numpy().astype(np.float32).copy() if hasattr(ld_sensory, 'detach') else np.zeros(64, dtype=np.float32)
        for k, v in state.items():
            if isinstance(v, np.ndarray) and v.size > 0:
                flat = v.flatten()[:64]
                sensory_vec[:len(flat)] = flat
                break
        
        sensory_tensor = torch.from_numpy(sensory_vec).unsqueeze(0)
        
        # --- 1. 血清素 ---
        if nt.get("serotonin") is not None:
            try:
                sero_result = nt["serotonin"].forward(emotion_vec)
                results["serotonin"] = {
                    "serotonin_level": float(sero_result.get("serotonin_level", 0.4)),
                    "deviation": float(sero_result.get("deviation", 0.0)),
                    "impulse_inhibition": float(sero_result.get("impulse_inhibition", 0.0)),
                }
            except Exception as e:
                _logger.debug("血清素系统 tick 失败: %s", e)
        
        # --- 2. 谷氨酸 ---
        if nt.get("glutamate") is not None:
            try:
                glu_result = nt["glutamate"].forward(
                    x=sensory_tensor,
                    pre_spike=sensory_tensor > 0.5,
                    post_spike=sensory_tensor * (1.0 + stimulus_intensity * 0.5) > 0.5,
                )
                results["glutamate"] = {
                    "glutamate_level": float(glu_result.get("excitability", 0.5)),
                    "plasticity": float(glu_result.get("plasticity", 0.0)) if "plasticity" in glu_result else 0.0,
                    "ampa_signal": float(torch.mean(glu_result.get("ampa_signal", torch.tensor(0.0))).item())
                        if "ampa_signal" in glu_result else 0.0,
                    "nmda_signal": float(torch.mean(glu_result.get("nmda_signal", torch.tensor(0.0))).item())
                        if "nmda_signal" in glu_result else 0.0,
                }
            except Exception as e:
                _logger.debug("谷氨酸系统 tick 失败: %s", e)
        
        # --- 3. 乙酰胆碱 ---
        if nt.get("acetylcholine") is not None:
            try:
                ach_result = nt["acetylcholine"].forward(
                    signal=sensory_tensor,
                    task_relevance=torch.tensor([[stimulus_intensity]], dtype=torch.float32),
                )
                results["acetylcholine"] = {
                    "ach_level": float(ach_result.get("ach_level", 0.3)),
                    "snr_gain": float(ach_result.get("snr", 1.0)),
                    "theta_phase": float(ach_result.get("theta_phase", 0.0)),
                }
            except Exception as e:
                _logger.debug("乙酰胆碱系统 tick 失败: %s", e)
        
        # --- 4. 去甲肾上腺素 ---
        if nt.get("noradrenaline") is not None:
            try:
                ne_result = nt["noradrenaline"].forward(
                    signal=sensory_tensor,
                    urgency=stimulus_intensity,
                    stress=0.0,
                )
                results["noradrenaline"] = {
                    "ne_level": float(ne_result.get("ne_level", 0.2)),
                    "alertness": float(ne_result.get("alertness", 0.0)),
                    "gain": float(ne_result.get("gain", 1.0)),
                    "phasic_burst": float(ne_result.get("phasic_burst", 0.0)),
                }
            except Exception as e:
                _logger.debug("去甲肾上腺素系统 tick 失败: %s", e)
        
        return results
    
    def apply_modulation(
        self,
        nt_results: Dict[str, Any],
        dyn_params: Dict[str, float],
    ) -> Dict[str, float]:
        """神经递质 → 动态激活参数调制"""
        mod = dict(dyn_params)  # 复制当前参数
        
        # 乙酰胆碱：注意力增益
        ach = nt_results.get("acetylcholine", {})
        if ach:
            ach_level = float(ach.get("ach_level", 0.3))
            snr_gain = float(ach.get("snr_gain", 1.0))
            mod["dyn_act_gain"] = mod.get("dyn_act_gain", 0.6) * (1.0 + ach_level * 0.4)
            mod["dyn_act_propagation"] = mod.get("dyn_act_propagation", 0.6) * snr_gain
        
        # 去甲肾上腺素：警觉
        ne = nt_results.get("noradrenaline", {})
        if ne:
            ne_level = float(ne.get("ne_level", 0.2))
            alertness = float(ne.get("alertness", 0.0))
            mod["dyn_act_threshold"] = mod.get("dyn_act_threshold", 0.15) * (1.0 + ne_level * 0.3)
            mod["dyn_act_decay"] = mod.get("dyn_act_decay", 0.3) * (1.0 + alertness * 0.2)
        
        # 血清素：情绪稳定 → 降低侧抑制
        sero = nt_results.get("serotonin", {})
        if sero:
            sero_level = float(sero.get("serotonin_level", 0.4))
            inhibition_reduction = sero_level * 0.4
            mod["dyn_act_inhibition"] = max(0.1, mod.get("dyn_act_inhibition", 0.5) - inhibition_reduction)
        
        # 谷氨酸：兴奋性 + LTP
        glu = nt_results.get("glutamate", {})
        if glu:
            glu_level = float(glu.get("glutamate_level", 0.5))
            plasticity = float(glu.get("plasticity", 0.0))
            mod["dyn_act_gain"] = mod.get("dyn_act_gain", 0.6) * (1.0 + glu_level * 0.25)
            mod["dyn_act_propagation"] = mod.get("dyn_act_propagation", 0.6) * (1.0 + plasticity * 0.3)
        
        return mod
