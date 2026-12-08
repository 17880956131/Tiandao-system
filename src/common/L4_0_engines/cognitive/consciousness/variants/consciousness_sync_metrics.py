# -*- coding: utf-8 -*-
"""
ConsciousnessSyncEngine 意识指标计算 Mixin
从 consciousness_sync_engine.py 中提取 compute_consciousness_metrics 方法以控制文件行数
"""
import logging
from typing import Any, Dict, Optional

import numpy as np
import torch
_logger = logging.getLogger(__name__)

try:
    import importlib
    _metrics_mod = importlib.import_module("common.L4_0_engines.cognitive.consciousness.variants.metrics")
    ConsciousnessMetrics = getattr(_metrics_mod, "ConsciousnessMetrics", None)
except Exception as e:
    _logger.warning("consciousness_sync_metrics 执行失败: %s", e)
    ConsciousnessMetrics = None



class ConsciousnessSyncMetricsMixin:
    """(P37 审计：从ConsciousnessSyncEngine中提取的意识指标计算Mixin，包含compute_consciousness_metrics方法，用于控制文件行数。)"""

    # ------------------------------------------------------------------
    # 核心方法 1: 意识指标计算
    # ------------------------------------------------------------------
    def compute_consciousness_metrics(self, state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """P2-9: 计算意识指标并返回结果字典。

        从皮层行波适配器、动态激活、希尔伯特状态中提取参数，
        调用 ConsciousnessMetrics.compute_all() 计算。

        Phase 8 改进：band_power 不再仅由 activation_ratio 决定，
        而是结合组件参数的激活度（范数均值），使 ECI 能反映训练效果。
        """
        if self._consciousness_metrics is None:
            return None

        import numpy as np

        active_regions = self._count_active()
        total_regions = len(self._regions)
        activation_ratio = active_regions / max(1, total_regions)

        # Phase 8: 计算组件参数激活度，使 band_power 能反映训练效果
        param_activation = 0.0
        param_count = 0
        try:
            auto_trainables = self._auto_trainables
            for name, entry in auto_trainables.items():
                inst = entry.get("instance")
                if inst is None or not hasattr(inst, "parameters"):
                    continue
                for p in inst.parameters():
                    if p.requires_grad and p.dim() >= 2:
                        param_activation += float(p.norm(2).item() / max(1, p.numel() ** 0.5))
                        param_count += 1
                        break  # 每个组件只取一层
            if param_count > 0:
                param_activation = param_activation / param_count
        except Exception as e:
            _logger.warning("compute_consciousness_metrics 执行失败: %s", e)

        # band_power = 基线（activation_ratio） + 训练扰动（param_activation + gwt_perturb）
        gwt_perturb = 0.0
        try:
            gwt_gate = getattr(self, '_gwt_gate', None)
            if gwt_gate is not None:
                gate_std = float(gwt_gate.std().item())
                gwt_perturb = min(0.3, gate_std * 0.8)
        except Exception as e:
            _logger.warning("compute_consciousness_metrics 执行失败: %s", e)

        param_perturb = min(0.5, param_activation * 0.5 + gwt_perturb)

        # P34-1: 语言权重扩散——从参数训练状态读取
        language_activation = 0.0
        language_count = 0
        for lkey in ("reg_hermes_transformer", "reg_language_understanding_hub"):
            entry = auto_trainables.get(lkey) if isinstance(auto_trainables, dict) else None
            if entry is None:
                continue
            inst = entry.get("instance")
            if inst is None or not hasattr(inst, "parameters"):
                continue
            try:
                total_param_norm = 0.0
                total_grad_norm = 0.0
                param_n = 0
                for p in inst.parameters():
                    if p.requires_grad:
                        total_param_norm += float(p.norm(2).item())
                        if p.grad is not None:
                            total_grad_norm += float(p.grad.norm(2).item())
                        param_n += 1
                if param_n > 0:
                    avg_param_norm = total_param_norm / param_n
                    avg_grad_norm = total_grad_norm / max(1, param_n)
                    if avg_param_norm > 0:
                        la = min(1.0, (avg_grad_norm / (avg_param_norm + 1e-8)) * 10000.0)
                        language_activation += la
                        language_count += 1
            except Exception as e:
                _logger.warning("compute_consciousness_metrics 执行失败: %s", e)
        if language_count > 0:
            language_activation = language_activation / language_count
            _logger.debug("语言扩散(参数): %.4f (%d模块)", language_activation, language_count)

        param_perturb = min(0.6, param_perturb + language_activation * 0.25)

        # P34-1: 将语言扩散信号写入 state
        state["language_diffusion"] = {
            "activation": language_activation,
            "module_count": language_count,
            "param_perturb_delta": language_activation * 0.25,
        }

        # P32-2 L3-1: 从代谢结果读取 eci_cap
        eci_cap = 1.0
        metabolism = state.get("metabolism")
        if isinstance(metabolism, dict):
            eci_cap = float(metabolism.get("eci_cap", 1.0))
        energy_constrained = eci_cap < 0.99

        # P32-1: stimulus_response 分量
        stimulus_intensity = float(state.get("stimulus_intensity", 0.0))
        modality_intensities = state.get("modality_intensities", {})
        if isinstance(modality_intensities, dict) and len(modality_intensities) > 0:
            intensities = list(modality_intensities.values())
            activation_diversity = float(np.std(intensities)) if len(intensities) > 1 else 0.0
        else:
            activation_diversity = 0.0
        stimulus_response = stimulus_intensity * (0.5 + activation_diversity)
        stimulus_response = min(0.15, stimulus_response * 0.15)

        gamma_power = 0.2 + 0.5 * activation_ratio + param_perturb + stimulus_response
        beta_power = 0.15 + 0.4 * activation_ratio + param_perturb * 0.5 + stimulus_response * 0.7
        delta_power = 0.5 - 0.3 * activation_ratio + param_perturb * 0.3 - stimulus_response * 0.3
        gamma_coherence = 0.1 + 0.6 * activation_ratio + param_perturb * 0.4 + stimulus_response * 0.5

        alpha_power = 0.3 + 0.2 * (1.0 - activation_ratio) - stimulus_response * 0.4
        theta_power = 0.25 + 0.15 * (1.0 - activation_ratio) - stimulus_response * 0.3
        alpha_power = max(0.05, alpha_power)
        theta_power = max(0.05, theta_power)

        # P32-2 L3-2: 计算 Φ 整合信息
        phi_val = 0.0
        phi_vals = {"phi_mixture": 0.0, "phi_geometric": 0.0,
                    "phi_stochastic": 0.0, "phi_gaussian": 0.0}
        try:
            phi_vals = self._compute_phi_from_regions(activation_ratio)
            phi_val = phi_vals.get("phi_mixture", 0.0)
        except Exception as e:
            _logger.warning("compute_consciousness_metrics 执行失败: %s", e)

        quantum_coherence = 0.0
        quantum_purity = 0.0
        quantum_entropy = 0.0
        gwt_ignition = activation_ratio

        # 从 GWT 工作空间读取真实点火强度
        gwt_info = state.get("gwt")
        if isinstance(gwt_info, dict):
            gwt_ignition = float(gwt_info.get("gwt_ignition", gwt_ignition))

        try:
            if self._hilbert_state is not None and hasattr(self._hilbert_state, 'coherence'):
                phi_val = float(self._hilbert_state.coherence()) * 0.7
                quantum_coherence = float(self._hilbert_state.coherence())
                quantum_purity = float(self._hilbert_state.purity()) if hasattr(self._hilbert_state, 'purity') else 0.0
                quantum_entropy = float(self._hilbert_state.entropy()) if hasattr(self._hilbert_state, 'entropy') else 0.0
        except Exception as e:
            _logger.warning("compute_consciousness_metrics 执行失败: %s", e)

        try:
            if self._cortical_wave_adapter is not None:
                wave = self._cortical_wave_adapter
                if hasattr(wave, 'get_band_power'):
                    bp = wave.get_band_power()
                    if isinstance(bp, dict):
                        gamma_power = bp.get('gamma', gamma_power)
                        beta_power = bp.get('beta', beta_power)
                        alpha_power = bp.get('alpha', alpha_power)
                        theta_power = bp.get('theta', theta_power)
                        delta_power = bp.get('delta', delta_power)
        except Exception as e:
            _logger.warning("compute_consciousness_metrics 执行失败: %s", e)

        # P32-2 L3-1: 能量不足时压制 gamma/beta/gamma_coherence
        if energy_constrained:
            cap_factor = max(0.1, eci_cap)
            gamma_power *= cap_factor
            beta_power *= cap_factor
            gamma_coherence *= cap_factor
            delta_power += (1.0 - eci_cap) * 0.3

        try:
            band_power = {
                "gamma": gamma_power,
                "beta": beta_power,
                "alpha": alpha_power,
                "theta": theta_power,
                "delta": delta_power,
            }
            result = self._consciousness_metrics.compute_all(
                band_power=band_power,
                gamma_coherence=gamma_coherence,
                quantum_coherence=quantum_coherence,
                quantum_purity=quantum_purity,
                quantum_entropy=quantum_entropy,
                gwt_ignition=gwt_ignition,
                active_regions_count=active_regions,
                total_regions_count=total_regions,
            )
            # P32-2 L3-2: 注入 Φ 值
            if phi_vals and phi_vals.get("phi_mixture", 0) > 0:
                for k, v in phi_vals.items():
                    result[k] = float(v)
                result["phi"] = float(phi_vals.get("phi_mixture", 0.0))
                phi_main = phi_vals.get("phi_mixture", 0.0)
                old_eci = result.get("eci", 0.0)
                result["eci"] = max(0.0, min(1.0, old_eci * 0.8 + phi_main * 0.2 + 0.1))
                composite = (
                    0.30 * result["eci"]
                    + 0.25 * phi_main
                    + 0.15 * result.get("quantum_coherence", 0.0)
                    + 0.15 * result.get("gwt_ignition", 0.0)
                    + 0.15 * result.get("activation_ratio", 0.0)
                )
                result["composite_consciousness_score"] = float(max(0.0, min(1.0, composite)))
            # P32-2 L3-1: 保存 eci_cap 和约束状态
            result["eci_cap"] = float(eci_cap)
            result["energy_constrained"] = bool(energy_constrained)

            # 更新运行时状态
            self._last_eci = float(result.get("eci", 0.0))
            self._last_gwt_ignition = float(result.get("gwt_ignition", 0.0))

            return result
        except Exception as e:
            _logger.debug("意识指标计算失败: %s", e)
            return None
